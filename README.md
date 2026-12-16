# Smart Vis-RAG

A chat-first visual RAG application for PDF, PPTX, DOCX, and image files. It renders documents to page images, retrieves relevant pages with CLIP and FAISS, answers directly from the page images, and shows the retrieved pages as evidence. Document content is not extracted with OCR or converted into text.

## Features

- ChatGPT-style conversation view, recent chats saved in browser storage, and a document sidebar.
- Assistant answers render Markdown tables, lists, links, and code blocks safely in the chat.
- Conversation view follows the latest user and assistant message automatically.
- Whole-page image retrieval, preserving charts, layout, tables, and visual content.
- In-document citations and openable page evidence cards.
- Local FastAPI backend, persistent FAISS index, async file rendering and indexing.
- Demo mode for checking the interface without downloading model weights. Demo ranking uses file/query words only and does not inspect page images.
- Local vision-answer mode using CLIP page-image retrieval and 4-bit `Qwen/Qwen2-VL-2B-Instruct` generation from the retrieved page images.
- In-domain retriever training notes and launcher under [`dataset/`](dataset/README.md).

## Run in VS Code on Windows

For the **evidence-only demo**, use Python 3.14 (clean install and HTTP image/PDF upload, indexing, query, evidence image, and deletion flows verified in this workspace). Open the project folder in VS Code, then create the environment from the integrated terminal:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If your computer does not have Python 3.14, use an installed Python 3.10+ version by replacing `py -3.14` with its launcher selector (check installed versions with `py -0p`). These lightweight requirements do not download or enable the large Hugging Face models.

Start the API in terminal 1:

```powershell
python -m uvicorn api:app --reload
```

Start the frontend in terminal 2:

```powershell
cd frontend
npm ci
npm run dev
```

If a Vite server is already running from this folder, stop it with `Ctrl+C` before running `npm ci`. On Windows the live server can hold `esbuild.exe` open and block dependency replacement.

Open the Vite address (usually <http://localhost:5173>). Upload files using the sidebar or paperclip, then ask a question. Keep both terminals open.

After installing dependencies once, VS Code can start both servers for you: open **Terminal → Run Task… → Smart Vis-RAG: Start API + UI**. This task runs the API from the project root using `.venv` and Vite from `frontend/`. Stop each server from its VS Code terminal with `Ctrl+C`.

If the UI shows zero documents even though `data/` contains an existing collection, stop the old API process and start `python -m uvicorn api:app --reload` from this project's root folder. The API stores data beside the `api.py` it imported, so a server launched from another copy can show a different collection.

On API startup, the displayed page count is reconciled from the saved FAISS page metadata. This corrects page counts inflated by older versions of the starter after repeated restarts.

The frontend defaults to the local API address. If you host the API elsewhere, copy [`frontend/.env.example`](frontend/.env.example) to `frontend/.env`, edit `VITE_API_URL`, and restart Vite.

## Run as a containerized demo

With Docker Desktop installed and running, open a PowerShell terminal in the project root:

```powershell
docker compose up --build
```

Open <http://localhost:8080>. This container setup runs the evidence-only demo mode and persists uploads/index files in `data/`. Its port is bound to loopback, so it is reachable only from the local machine by default. Stop it with `Ctrl+C`, then run `docker compose down`. The container does not include the Hugging Face model weights or CUDA/PyTorch model environment. For a public internet deployment, put the app behind HTTPS and add authentication before allowing users to access it.

See [deployment status and rollback steps](docs/DEPLOYMENT_STATUS.md) for the checks still required in this environment.

### File conversion

PDFs and images work directly. PPTX and DOCX require [LibreOffice](https://www.libreoffice.org/) installed and `soffice` on `PATH`. Each accepted upload is limited to 30 MB in this starter.

## Local vision-answer mode

The interface starts in evidence-only demo mode, which cannot read page pixels or generate document answers. On a supported CUDA host, click **Enable models** to load the CLIP page retriever; the first question then loads `Qwen/Qwen2-VL-2B-Instruct` in 4-bit NF4 mode. CLIP runs on CPU to leave GPU memory for the answer model. Both model checkpoints download from Hugging Face on first use.

Use Python 3.10 in a separate environment. On Windows with an NVIDIA GPU and a compatible driver, install CUDA-enabled PyTorch before the project model requirements:

```powershell
py -3.10 -m venv .venv-models
.\.venv-models\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-models.txt
```

For model mode, start the API from this environment (the default VS Code API task uses `.venv` for demo mode):

```powershell
python -m uvicorn api:app --reload
```

The app validates the pinned PyTorch, Transformers, and bitsandbytes versions before loading models. The retriever matches question text directly against page-image embeddings; the answer model receives up to three retrieved page images and answers from their visible content without OCR or text extraction. The 4-bit generator is intended for CUDA GPUs with limited memory, but available memory, image resolution, and other running applications affect whether it fits. If model loading or generation fails, the API reports the error and does not present demo retrieval as a generated answer. On a CPU-only host, use evidence-only mode or run model mode on a CUDA host.

To select alternative compatible checkpoints, set `VISRAG_RETRIEVER_ID` (defaults to `openai/clip-vit-base-patch16`) or `VISRAG_GENERATOR_ID` (defaults to `Qwen/Qwen2-VL-2B-Instruct`) before starting the API.

The serving path uses CLIP and Qwen2-VL's built-in Transformers implementation without `trust_remote_code=True`. Review the [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch16), [Qwen2-VL-2B model card](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct), and their licenses before distributing a deployment. Retriever training under [`dataset/`](dataset/README.md) remains a separate workflow and is not required for serving.

## Fine-tune the retriever with the selected dataset

The project uses [`openbmb/VisRAG-Ret-Train-In-domain-data`](https://huggingface.co/datasets/openbmb/VisRAG-Ret-Train-In-domain-data), 122,752 query/page pairs and about 12.2 GB. The synthetic dataset (about 160 GB) is not used. The in-domain data fine-tunes the **retriever only**; it does not train Qwen2-VL or add benchmark images to the user's own workspace. Details and commands are in [dataset/README.md](dataset/README.md).

The paper's training configuration used eight A100 80 GB GPUs. The training launcher is for a suitable Linux/CUDA host with the official OpenBMB source checkout; a 4 GB Windows GPU cannot run this full retriever training setup.

## Project data and privacy

Uploaded source files, rendered page images, page metadata, and FAISS index are stored beneath `data/`. The `dataset/cache/` directory is reserved for an optional local copy of training data; it is git-ignored and is not included in the ZIP. Recent chat content is stored in the browser's local storage. Use **Clear all documents** in the sidebar to remove uploaded files and the local index, or delete individual documents. The clear action asks for confirmation.

## Publish this project to GitHub

See the [GitHub upload guide](docs/GITHUB_UPLOAD.md) before publishing. The repository `.gitignore` excludes local uploads, FAISS indexes, virtual environments, dependency folders, and build output. [`.gitignore.example`](.gitignore.example) documents the ignore patterns; never commit real `.env` files or private documents.

## Checks

```powershell
python -m compileall -q api.py vision_rag dataset
cd frontend
npm run build
```

The UI/demo mode can be validated on Windows. Model mode additionally requires a supported Python 3.10 CUDA environment, network access to Hugging Face, and sufficient GPU memory.
