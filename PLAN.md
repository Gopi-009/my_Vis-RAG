# Smart Vis-RAG: Project Plan

This file records the agreed target, what is currently present, and the work still required before calling the application complete. The plan follows the conversation: build a practical visual RAG application with a ChatGPT-style interface, use Hugging Face models, and document the smaller approximately 12.2 GB VisRAG training dataset.

## Project goal

Create an application where a user can upload PDFs, PowerPoint presentations, Word documents, and images; ask questions in a familiar chat interface; and receive answers grounded in retrieved page images with document and page citations.

The project has two distinct modes:

- **Demo mode:** lets the user explore uploads, rendering, chat layout, and evidence handling without large model downloads. Its lexical fallback is not visual retrieval and must be labeled honestly.
- **Model mode:** embeds complete page images with VisRAG-Ret, retrieves them from a local FAISS index, and passes the retrieved pages and question to Qwen2-VL for a grounded answer.

## Agreed model and storage choices

| Purpose | Choice | Role |
| --- | --- | --- |
| Visual retriever | `openbmb/VisRAG-Ret` | Creates query/page embeddings and ranks page images. |
| Vision encoder in retriever | MiniCPM-V 2.0 with SigLIP vision encoder | Encodes visual document pages as part of VisRAG-Ret. |
| Answer generator | `Qwen/Qwen2-VL-7B-Instruct` | Reads retrieved page images and generates cited answers. |
| Vector database | Local FAISS index | Stores normalized page embeddings with document and page metadata. |

The Hugging Face model IDs, model code, package versions, licenses, and hardware needs must be checked on the target machine. Listing model IDs in configuration is not proof that model mode works.

## Dataset choice and purpose

Use the smaller in-domain dataset `openbmb/VisRAG-Ret-Train-In-domain-data` from Hugging Face, listed as about **12.2 GB** with **122,752 query/page pairs**. Do not download the roughly 160 GB synthetic set for this project.

The dataset is for fine-tuning the **retriever only**. Training pairs teach VisRAG-Ret to rank relevant page images for a query. The dataset is not the end user's document collection, should not be loaded into their chat index, and does not fine-tune Qwen2-VL. Users' files are separately rendered and indexed under `data/`.

Dataset descriptions, source breakdown, licensing reminders, streaming inspection, optional full download, and the official training launcher are kept in [`dataset/README.md`](dataset/README.md) and `dataset/`.

## Product behavior

1. Accept PDF, PPTX, DOCX, PNG, JPG/JPEG, and WEBP uploads.
2. Render each PDF or Office document page to an image; treat an image upload as one page.
3. Keep source filename, page number, rendered image, and indexing status together.
4. Embed pages with VisRAG-Ret and persist vectors plus metadata in FAISS when model mode is enabled.
5. Retrieve relevant page images for each question and send those images with the question to Qwen2-VL.
6. Show the answer with source/page citations and inspectable visual evidence cards.
7. Clearly report unavailable models, indexing failures, and demo-mode limitations; never represent demo ranking as pixel understanding.

## User interface

Build a responsive, chat-first workspace similar in interaction to ChatGPT:

- Left sidebar for new chats, recent conversations, document upload, indexed files, and collection actions.
- Main conversation area with user/assistant turns, welcome prompts, and answer evidence.
- Persistent message composer with file attachment and keyboard-friendly controls.
- Page preview/evidence cards that open the retrieved full page.
- Visible indexing progress, model mode/status, and useful errors.
- Browser-local chat history where practical; project files, page images, metadata, and FAISS data persist under `data/`.

## Work plan and current state

### 1. Stabilize the starter and project structure

- [x] Preserve the existing React/Vite UI and FastAPI backend in the project copy.
- [x] Provide a lightweight demo dependency set separate from optional model dependencies.
- [x] Clean-install the demo requirements in Python 3.14 and run a live HTTP upload → index → query → evidence image → delete flow; document this tested path separately from model mode.
- [x] Constrain PyMuPDF to `<2.0` to avoid an unneeded major-version dependency expansion; verify PDF rendering with PyMuPDF 1.28.2 in the isolated environment.
- [x] Document Windows/VS Code startup and the LibreOffice requirement for PPTX/DOCX rendering.
- [x] Add a VS Code task that starts the API from the project root and the Vite UI from `frontend/` together.
- [x] Place the Vite API URL example in `frontend/`, where Vite actually loads its environment files.
- [x] Use `npm ci` in the Windows setup instructions so frontend installs follow the committed lockfile.
- [x] Upgrade the vulnerable Vite toolchain to Vite 6.4.6 with React plugin 4.7.0; the npm audit is now clean and the production build passes.
- [x] Audit the folder under Downloads, confirm it was the older starter, and sync the current implementation there while preserving its `.venv`, uploaded data, Git metadata, tests, and extra files; back up the 19 overwritten files in `outputs/vision-rag-starter-downloads-backup-before-sync.zip`.

### 2. Implement document ingestion and evidence UI

- [x] Upload files, render pages, persist document metadata, and maintain a local FAISS-backed index structure.
- [x] Add async indexing status and page-thumbnail/evidence APIs.
- [x] Build chat, document controls, evidence cards, page preview, and recent-chat behavior.
- [x] Render assistant Markdown (including tables and lists) safely in the chat UI.
- [x] Keep persisted chat evidence from appearing as broken links after its source document is removed; unavailable cards now state that the source is no longer in the collection.
- [x] Fix startup reconciliation so saved page counts are set from indexed records rather than added again at every restart; verify a stale count of 134 reconciles to 67 and a second reconciliation makes no further change.
- [x] Add a confirmed “Clear all documents” sidebar action wired to the collection-delete API.
- [x] Clearly identify lexical demo retrieval as non-semantic.
- [ ] Verify all supported file types, especially Office conversion through LibreOffice, on the user's target machine.

### 3. Implement real visual retrieval and generation

- [x] Add optional model-loading and inference code paths for VisRAG-Ret and Qwen2-VL.
- [x] Check the pinned PyTorch/Transformers runtime before loading models so incompatible environments stop before downloading weights; validate compatible and mismatched version cases with the preflight helper.
- [x] Cross-check the VisRAG-Ret call shape, query instruction prefix, weighted mean pooling, and L2 normalization against OpenBMB's published example; its published config reports a 2,304-dimensional hidden size matching the app index.
- [x] Recheck the live Hugging Face checkpoint config: `AutoModel` maps to `modeling_visrag_ret.VisRAG_Ret`, and `hidden_size=2304` matches the app FAISS dimension; confirm the model card's encode inputs agree with `_embed`.
- [x] Pass retrieved page images and recent conversation context into the answer path; expose model status/errors.
- [ ] Resolve and pin a compatible runtime for both model code paths. VisRAG-Ret publishes Transformers 4.40.2 requirements, while this app's Qwen2-VL setup uses Transformers 4.45.2; compatibility has not been demonstrated.
- [ ] Confirm the preflight error is shown correctly from the live UI/API in the target Downloads environment.
- [ ] Run a real model load, page embedding/search, and grounded answer with citations on a compatible Linux/CUDA host.
- [ ] Confirm memory requirements and document tested model quantization/serving options if needed for the target deployment.

### 4. Document the selected dataset and training path

- [x] Record the exact Hugging Face dataset ID, approximate size, row count, constituent sources, and intended use in `dataset/README.md`.
- [x] Provide an inspector, optional dataset download instructions, and a configurable launcher that calls the official OpenBMB training implementation.
- [x] Make the training launcher distinguish HF repo streaming from local Parquet streaming, and add a downloader that creates the required local row-count metadata; validate both launch argument sets without starting a GPU job.
- [x] Verify the upstream driver/loader's streaming behavior, then implement project launch arguments for both remote Hugging Face streaming and local Parquet streaming (`use_mapping_dataset=false`); document Hugging Face cache storage caveats.
- [ ] Execute the full training workflow on a supported Linux/CUDA machine and validate a resulting checkpoint with the app.

### 5. Verify local development and deployment

- [x] Python syntax/API import checks and frontend production build have passed in the workspace.
- [x] Build the frontend successfully in the synced Downloads project and reload its live VS Code preview; the ChatGPT-style start screen renders without the missing-Markdown-module error.
- [ ] Re-run a clean `npm ci` in the Downloads project after stopping its currently running Vite server; the first attempt hit a locked `esbuild.exe` and the interrupted install required restoring missing package files from the workspace's installed dependencies.
- [x] Sync the corrected API into Downloads and verify live reload: saved metadata, FAISS, the source PDF, and the browser sidebar now all report 67 pages; the prior 134 count came from startup adding the same 67 indexed pages again.
- [x] Verify the Downloads FAISS retriever read-only: 67 indexed pages return three ranked demo evidence records, and every returned page image exists.
- [x] Sync the API's no-op metadata-write optimization to Downloads and verify its query route against the persisted collection: HTTP 200, evidence-only mode, and source pages 1–3 from the 67-page index.
- [x] Sync the model runtime preflight to Downloads and call model loading from its existing Python environment; Torch 2.14.1 / Transformers 5.18.0 are rejected before any model weights are downloaded.
- [x] Verify the public `/api/models/enable` route returns a structured 503 with the installed version mismatch before downloading weights; the UI reads and displays that API error.
- [x] Exercise the Downloads API source end-to-end against a temporary collection: synthetic image upload, asynchronous indexing, query, evidence thumbnail, and delete all passed; the real Downloads collection metadata hash remained unchanged.
- [x] In-process API smoke check has exercised image upload, background indexing, demo retrieval, thumbnail delivery, and document deletion.
- [x] Add Docker Compose demo deployment configuration and validate its configuration.
- [ ] Start the API and frontend together in the user's VS Code environment and confirm upload → indexing → query → evidence display from the browser.
- [ ] Install/start a container engine, then build and launch the Docker images. This workspace currently has the Docker CLI only.
- [ ] Exercise deployment persistence and external access only after adding the required deployment security controls.

### 6. Package and hand off

- [x] Include application source, setup guidance, dataset instructions, deployment files, and this plan in the project package.
- [x] Create a ZIP that excludes local uploads, downloaded datasets, model caches, dependencies, and generated build output.
- [ ] Rebuild and inspect the ZIP whenever project files change; give the user the exact project and archive paths.

## Verification gates for completion

The project is complete only after all relevant gates pass:

1. The documented VS Code commands start the API and UI together on a clean environment.
2. PDF, PPTX, DOCX, and image upload flows render pages and display indexing results; Office formats are verified where LibreOffice is installed.
3. Model mode uses real VisRAG-Ret visual embeddings and FAISS nearest-neighbor retrieval, not lexical demo matching.
4. Qwen2-VL generates an answer from retrieved page images and citations map to the correct original document and page.
5. The in-domain dataset workflow is runnable on suitable hardware and a produced retriever checkpoint can be loaded by the app.
6. The Docker deployment builds and starts, with persisted data behaving as documented.
7. The final ZIP contains the current source and documentation without user data, dependency trees, or model/dataset caches.

## Known environment constraints

- The user's earlier Windows environment reported Python `pip.exe` blocked by Application Control and later a PyTorch DLL load restriction. Demo/UI work may run while model inference remains unavailable.
- A 4 GB GPU is not a practical target for full VisRAG-Ret training or comfortable inference with the 3B-class retriever and 7B Qwen model.
- The paper's training setup used eight A100 80 GB GPUs. The launcher exposes smaller settings but that does not make the full training job suitable for a 4 GB GPU.
- Training should use the official OpenBMB Linux/CUDA environment. Model inference package compatibility must be tested separately from the training environment.
- Docker image build/runtime and real Hugging Face model inference have not yet been verified in this workspace. The Docker CLI is present, but Docker Desktop and alternative container engines are not installed/available here.
- PPTX/DOCX visual conversion requires LibreOffice (`soffice`) installed and available on `PATH`.

## Scope boundaries

- Do not automatically download the 12.2 GB dataset, model weights, or the larger synthetic dataset into the application ZIP.
- Do not describe evidence-only demo output as semantic, visual, or model-generated.
- Do not claim model training, model inference, Office conversion, or container deployment works until that path has been exercised on its required environment.
