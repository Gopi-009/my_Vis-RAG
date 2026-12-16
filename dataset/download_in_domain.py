"""Download the VisRAG in-domain Parquet shards for offline training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATASET_ID = "openbmb/VisRAG-Ret-Train-In-domain-data"
DATASET_ROWS = 122_752


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parent / "cache" / "in-domain",
        help="Directory for the downloaded Parquet shards (default: dataset/cache/in-domain).",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install the downloader first: python -m pip install huggingface_hub") from exc

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        local_dir=str(output_dir),
        allow_patterns=["data/*.parquet"],
    )
    shard_dir = output_dir / "data"
    shards = sorted(shard_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"No Parquet shards found under {shard_dir}; check the dataset repo layout.")
    metadata_path = shard_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps({"length": DATASET_ROWS}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Downloaded {len(shards)} Parquet shards to: {shard_dir}")
    print(f"Wrote upstream streaming metadata: {metadata_path} ({DATASET_ROWS:,} rows)")
    print("Train with: VISRAG_DATASET='" + str(shard_dir) + "' bash dataset/train_in_domain.sh")


if __name__ == "__main__":
    main()
