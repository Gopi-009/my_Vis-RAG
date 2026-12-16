"""Launch OpenBMB's VisRAG-Ret training driver on the in-domain dataset."""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DEFAULT_DATASET = "openbmb/VisRAG-Ret-Train-In-domain-data"
DEFAULT_MODEL = "openbmb/MiniCPM-V-2"


def build_command(source_dir: Path, dataset: str, local_dataset: bool, env: dict[str, str]) -> list[str]:
    """Build the upstream torchrun command; kept independent for safe inspection."""
    gpus = env.get("VISRAG_GPUS", "1")
    batch = env.get("VISRAG_BATCH_SIZE", "1")
    epochs = env.get("VISRAG_EPOCHS", "1")
    learning_rate = env.get("VISRAG_LEARNING_RATE", "1e-5")
    deepspeed = env.get("VISRAG_DEEPSPEED_CONFIG", "config/deepspeed.json")
    max_length = env.get("VISRAG_MAX_LENGTH", "2048")
    model = env.get("VISRAG_BASE_MODEL", DEFAULT_MODEL)
    for name, value in (("VISRAG_GPUS", gpus), ("VISRAG_BATCH_SIZE", batch),
                        ("VISRAG_EPOCHS", epochs), ("VISRAG_MAX_LENGTH", max_length)):
        if not re.fullmatch(r"[1-9][0-9]*", value):
            raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?", learning_rate, re.IGNORECASE):
        raise ValueError(f"VISRAG_LEARNING_RATE must be a positive numeric value; got {learning_rate!r}.")
    port = env.get("VISRAG_MASTER_PORT", "23456")
    if not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
        raise ValueError("VISRAG_MASTER_PORT must be between 1 and 65535.")

    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run_name = f"train-{stamp}-in-domain-lr-{learning_rate}-bsz{batch}-gpus{gpus}-epochs{epochs}"
    command = [
        sys.executable, "-m", "torch.distributed.run",
        "--nnodes=1", "--node_rank=0", f"--nproc_per_node={gpus}",
        "--master_addr=localhost", f"--master_port={port}",
        "src/openmatch/driver/train.py",
        "--overwrite_output_dir", "--output_dir", f"./checkpoints/{run_name}",
        "--model_name_or_path", model, "--do_train", "--save_steps", "500",
        "--train_dir", dataset, "--per_device_train_batch_size", batch,
        "--train_n_passages", "1", "--learning_rate", learning_rate,
        "--q_max_len", max_length, "--p_max_len", max_length,
        "--num_train_epochs", epochs, "--logging_dir", f"./tensorboard/{run_name}",
        "--negatives_x_device", "--softmax_temperature", "0.02", "--logging_steps", "1",
        "--inbatch_loss", "true", "--lora", "false", "--lora_r", "32",
        "--gradient_checkpointing", "true", "--dataloader_num_workers", "1",
        "--save_safetensors", "true", "--query_instruction", "true",
        "--corpus_instruction", "false", "--use_mapping_dataset", "false",
        "--normalize", "true", "--pooling", "wmean", "--attention", "causal",
        "--grad_cache_enable", "true", "--grad_cache_micro_batch_size", "2",
        "--passage_stop_grad", "false", "--dataloader_drop_last", "true",
        "--attn_implementation", "sdpa", "--dtype", env.get("VISRAG_DTYPE", "bfloat16"),
    ]
    if not local_dataset:
        command.append("--from_hf_repo")
    if deepspeed.lower() != "false":
        if not (source_dir / deepspeed).is_file():
            raise FileNotFoundError(f"DeepSpeed config not found: {source_dir / deepspeed}; set VISRAG_DEEPSPEED_CONFIG=false to disable.")
        command.extend(["--deepspeed", deepspeed])
    return command


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    source_dir = Path(os.environ.get("VISRAG_SOURCE_DIR", script_dir.parent / "VisRAG")).expanduser().resolve()
    driver = source_dir / "src" / "openmatch" / "driver" / "train.py"
    if not driver.is_file():
        raise SystemExit(f"Set VISRAG_SOURCE_DIR to an OpenBMB/VisRAG checkout (missing {driver}).")

    dataset = os.environ.get("VISRAG_DATASET", DEFAULT_DATASET)
    local_path = Path(dataset).expanduser()
    local_dataset = local_path.exists()
    if local_dataset:
        dataset_path = local_path.resolve()
        shards = glob.glob(str(dataset_path / "*.parquet"))
        if not shards:
            raise SystemExit(f"Local dataset has no top-level .parquet shards: {dataset_path}")
        if not (dataset_path / "metadata.json").is_file():
            raise SystemExit(f"Local streaming data requires metadata.json with a length field: {dataset_path}")
        dataset = str(dataset_path)
    elif "/" not in dataset or dataset.startswith((".", "~")):
        raise SystemExit(f"VISRAG_DATASET is neither a local directory nor a Hugging Face repo ID: {dataset}")

    env = os.environ.copy()
    try:
        command = build_command(source_dir, dataset, local_dataset, env)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Training source: {dataset}", flush=True)
    print(f"Dataset mode: {'local Parquet streaming' if local_dataset else 'Hugging Face streaming'}", flush=True)
    subprocess.run(command, cwd=source_dir, env=env, check=True)


if __name__ == "__main__":
    main()
