# VisRAG In-domain Training Dataset

## Dataset selected for this project

- Hugging Face ID: [`openbmb/VisRAG-Ret-Train-In-domain-data`](https://huggingface.co/datasets/openbmb/VisRAG-Ret-Train-In-domain-data)
- Format: Parquet shards; each example contains `query`, `image`, and `source`.
- Size shown on the Hugging Face dataset card: **12.2 GB**.
- Rows: **122,752 query/page pairs**.
- Sources: ArXivQA (25,856), ChartQA (4,224), MP-DocVQA (10,624), InfoVQA (17,664), PlotQA (56,192), SlideVQA (8,192).

This is the smaller in-domain training set selected for this application. The separate synthetic training dataset is around 160 GB and is not required here. The full paper combines both sets; this project intentionally trains on the requested in-domain set only.

## How the dataset is used

The dataset fine-tunes **the VisRAG-Ret retriever**. Each training example pairs a natural-language query with a relevant complete document page image. Contrastive training teaches the retriever to place the query and relevant page close in its embedding space. At application time, the fine-tuned retriever embeds the user's uploaded pages and searches them in FAISS.

The dataset does **not** contain the user's own documents and is not inserted into the chat knowledge base. The generator is not fine-tuned by this step: Qwen2-VL receives the relevant user-uploaded page images and the user's question to produce a cited answer.

## Option A: Inspect a few examples without downloading everything

From the project root, install the dataset package, then run:

```powershell
python -m pip install datasets
python .\dataset\inspect_in_domain.py
```

The inspector streams a few rows and prints the query, source dataset, and page image dimensions. It does not save the 12.2 GB dataset to this project.

The inspector was exercised against the live Hugging Face dataset and returned query, source, and image dimensions for three InfoVQA examples. Unauthenticated streaming worked, though Hugging Face warned that anonymous requests have lower rate limits. For repeated inspection or downloads, authenticate with `hf auth login` (or set `HF_TOKEN` in the shell) before running the commands.

## Option B: Download the full data files

Install Hugging Face Hub's Python client and download the Parquet shards into the ignored cache folder:

```powershell
python -m pip install -U huggingface_hub
python .\dataset\download_in_domain.py
```

The downloader saves the 37 Parquet shards under `dataset/cache/in-domain/data/` and writes the `metadata.json` length file required by the official streaming loader. Allow at least 15 GB for the dataset download, plus temporary/cache space. The cache folder is excluded from Git and from the application ZIP.

## Fine-tune VisRAG-Ret

The checked-in launcher invokes the official OpenBMB training driver and defaults to the selected in-domain Hugging Face dataset. It sets `use_mapping_dataset=false`, so the official driver selects `StreamMMDRTrainDataset`, whose loader calls Hugging Face `load_dataset(..., streaming=True)` and processes examples as an iterable. You do not need to download the full 12.2 GB dataset before training when you have network access.

Streaming is not the same as zero storage: Hugging Face may keep downloaded files or cache data in its configured cache directory. Set `HF_HOME` or `HF_DATASETS_CACHE` to a suitable location before training if needed. The dataset is kept separate from the app collection (`data/`) and is excluded from the application ZIP. The local-download path is supported too: its downloaded directory contains the Parquet files plus the row-count metadata required by upstream code, and the project launcher selects the upstream local-Parquet streaming mode for it.

The official VisRAG training stack targets Linux and CUDA. The paper's training configuration used eight NVIDIA A100 80 GB GPUs, batch size 16 per GPU, one epoch, temperature 0.02, and learning rate `1e-5`. Training the approximately 3B-parameter retriever is not practical on the user's 4 GB Windows GPU. Run fine-tuning on a suitable Linux/CUDA machine or research cloud GPU.

On the Linux/CUDA machine, clone the official source and run:

```bash
git clone https://github.com/OpenBMB/VisRAG.git
cd VisRAG
git checkout master
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install -e ./timm_modified
bash /path/to/vision-rag-starter/dataset/train_in_domain.sh
```

Use this official training environment separately from the app's optional Qwen2-VL model environment; their Transformers pins differ.

The launcher defaults to one GPU and per-GPU batch size 1. Configure `VISRAG_GPUS`, `VISRAG_BATCH_SIZE`, `VISRAG_EPOCHS`, `VISRAG_LEARNING_RATE`, `VISRAG_MAX_LENGTH`, `VISRAG_DTYPE`, `VISRAG_DEEPSPEED_CONFIG`, and optionally `VISRAG_DATASET` before running it. These settings do not make the 3B-class model trainable on a 4 GB GPU. Hugging Face IDs are passed with `--from_hf_repo`; local directories are loaded as streaming Parquet files and must contain the `metadata.json` row count. The launcher resolves local paths before changing the working directory and reports missing shards/metadata before starting. Checkpoints are written under the official repository's `checkpoints/train-*` directory; use the latest saved `checkpoint-*` subdirectory as `VISRAG_RETRIEVER_ID`.

Example using the local data downloaded in Option B:

```bash
export VISRAG_DATASET=/absolute/path/to/vision-rag-starter/dataset/cache/in-domain/data
export VISRAG_SOURCE_DIR=/absolute/path/to/VisRAG
bash /absolute/path/to/vision-rag-starter/dataset/train_in_domain.sh
```

The script defaults `VISRAG_SOURCE_DIR` to a sibling `VisRAG` checkout. Otherwise set it before invocation:

```bash
export VISRAG_SOURCE_DIR=/path/to/VisRAG
bash /path/to/vision-rag-starter/dataset/train_in_domain.sh
```

Training outputs are written into the official repository's `checkpoints/` directory. Set `VISRAG_RETRIEVER_ID` in the app environment to the resulting compatible checkpoint path before starting the API. Validate that checkpoint with the project model-loading endpoint before using it on a real collection.

## Reproducibility and licensing

Record the model checkpoint, dataset revision, training command, GPU count, and software versions for a project report. The [VisRAG-Ret model card](https://huggingface.co/openbmb/VisRAG-Ret) distinguishes the Apache-2.0 code from its weights, which follow the [MiniCPM model license](https://github.com/OpenBMB/MiniCPM/blob/main/MiniCPM%20Model%20License.md); it states academic research use is free and commercial use requires completing its registration questionnaire. The [Qwen2-VL-7B-Instruct model card](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) lists Apache-2.0. Follow the individual source dataset licenses and check current upstream terms before redistributing examples, trained checkpoints, or model weights.

## References

- [VisRAG paper](https://arxiv.org/abs/2410.10594)
- [Official VisRAG code and training instructions](https://github.com/OpenBMB/VisRAG)
- [Official retriever training launcher](https://github.com/OpenBMB/VisRAG/blob/master/visrag_scripts/train_retriever/train.sh)
- [Official dataset streaming implementation](https://github.com/OpenBMB/VisRAG/blob/master/src/openmatch/dataset/train_dataset.py)
- [Official training driver](https://github.com/OpenBMB/VisRAG/blob/master/src/openmatch/driver/train.py)
- [In-domain dataset card](https://huggingface.co/datasets/openbmb/VisRAG-Ret-Train-In-domain-data)
