"""FastAPI contract for the local Smart Vis-RAG workspace."""
from __future__ import annotations

from io import BytesIO
import json
import platform
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from vision_rag.engine import ALLOWED_EXTENSIONS, VisionRAG

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
UPLOAD_DIR, PAGE_DIR, META_DIR = DATA_DIR / "uploads", DATA_DIR / "pages", DATA_DIR / "meta"
INDEX_PATH, DOCUMENTS_FILE = DATA_DIR / "index", META_DIR / "documents.json"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    rerank: bool = True
    generator_mode: str = "evidence_only"
    history: list["HistoryMessage"] = Field(default_factory=list, max_length=12)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


QueryRequest.model_rebuild()


class JobRegistry:
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, object]] = {}
        self.lock = threading.Lock()

    def create(self, document_id: str) -> str:
        job_id = uuid4().hex
        with self.lock:
            self.jobs[job_id] = {"job_id": job_id, "document_id": document_id, "status": "queued", "stage": "queued", "percent": 0, "pages_completed": 0, "pages_total": 0, "error": None}
        return job_id

    def update(self, job_id: str, **changes: object) -> None:
        with self.lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(changes)

    def get(self, job_id: str) -> dict[str, object] | None:
        with self.lock:
            return dict(self.jobs[job_id]) if job_id in self.jobs else None


def error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": {"code": code, "message": message}})


def load_documents() -> dict[str, dict[str, object]]:
    if not DOCUMENTS_FILE.exists():
        return {}
    return json.loads(DOCUMENTS_FILE.read_text(encoding="utf-8"))


def save_documents() -> None:
    temporary = DOCUMENTS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(documents, indent=2), encoding="utf-8")
    temporary.replace(DOCUMENTS_FILE)


def reconcile_page_counts(records: dict[str, dict[str, object]], pages: list[dict[str, object]]) -> bool:
    """Set saved page counts from the actual index instead of accumulating on each restart."""
    indexed_counts: dict[str, int] = {}
    for page in pages:
        document_id = str(page["document_id"])
        if document_id not in records:
            records[document_id] = {
                "id": document_id,
                "name": page["document_name"],
                "source": "",
                "status": "ready",
                "page_count": 0,
                "created_at": 0,
                "error": None,
            }
        indexed_counts[document_id] = indexed_counts.get(document_id, 0) + 1

    changed = False
    for document_id, record in records.items():
        actual_count = indexed_counts.get(document_id, 0)
        if int(record.get("page_count") or 0) != actual_count:
            record["page_count"] = actual_count
            changed = True
    return changed


for directory in (UPLOAD_DIR, PAGE_DIR, META_DIR, INDEX_PATH):
    directory.mkdir(parents=True, exist_ok=True)
rag = VisionRAG(INDEX_PATH)
documents = load_documents()
counts_changed = reconcile_page_counts(documents, rag.pages)
if counts_changed:
    save_documents()
jobs = JobRegistry()
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-rag-ingest")
collection_lock = threading.Lock()

app = FastAPI(title="Smart Vis-RAG API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


def public_document(record: dict[str, object]) -> dict[str, object]:
    return {key: record.get(key) for key in ("id", "name", "status", "page_count", "created_at", "error")}


def ingest_job(job_id: str, document_id: str, source: Path) -> None:
    def progress(current: int, total: int) -> None:
        jobs.update(job_id, status="processing", stage="rendering", percent=max(5, int(current / max(total, 1) * 85)), pages_completed=current, pages_total=total)

    try:
        jobs.update(job_id, status="processing", stage="rendering", percent=5)
        with collection_lock:
            record = documents[document_id]
            count = rag.add_document(document_id, str(record["name"]), source, PAGE_DIR, progress)
            record.update(status="ready", page_count=count, error=None)
            save_documents()
        jobs.update(job_id, status="completed", stage="indexed", percent=100, pages_completed=count, pages_total=count)
    except Exception as exc:  # Surface a safe error to the client; keep worker alive.
        with collection_lock:
            if document_id in documents:
                documents[document_id].update(status="failed", error=str(exc))
                save_documents()
        jobs.update(job_id, status="failed", stage="failed", percent=100, error=str(exc))


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "indexed_pages": rag.count, **rag.model_status()}


@app.get("/api/system")
def system() -> dict[str, object]:
    return {**rag.model_status(), "indexed_pages": rag.count, "libreoffice_available": bool(shutil.which("soffice") or shutil.which("libreoffice")), "supported_file_types": sorted(ALLOWED_EXTENSIONS), "max_upload_bytes": MAX_UPLOAD_BYTES, "platform": platform.platform()}


@app.post("/api/models/enable")
def enable_models() -> dict[str, object]:
    try:
        with collection_lock:
            rag.load_models()
    except RuntimeError as exc:
        raise error(503, "model_load_failed", str(exc)) from exc
    return rag.model_status()


@app.post("/api/documents", status_code=202)
async def upload_documents(files: list[UploadFile] = File(...)) -> list[dict[str, str]]:
    if not files:
        raise error(400, "no_files", "Select at least one file.")
    submitted: list[dict[str, str]] = []
    for upload in files:
        original_name = Path(upload.filename or "untitled").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise error(415, "unsupported_type", f"{original_name} is not a supported file type.")
        content = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise error(413, "file_too_large", f"{original_name} exceeds the 30 MB upload limit.")
        document_id = uuid4().hex
        destination = UPLOAD_DIR / f"{document_id}{suffix}"
        destination.write_bytes(content)
        documents[document_id] = {"id": document_id, "name": original_name, "source": str(destination), "status": "queued", "page_count": 0, "created_at": int(time.time()), "error": None}
        save_documents()
        job_id = jobs.create(document_id)
        executor.submit(ingest_job, job_id, document_id, destination)
        submitted.append({"document_id": document_id, "job_id": job_id})
    return submitted


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = jobs.get(job_id)
    if not job:
        raise error(404, "job_not_found", "The requested job no longer exists.")
    return job


@app.get("/api/documents")
def list_documents() -> list[dict[str, object]]:
    return [public_document(record) for record in sorted(documents.values(), key=lambda item: int(item["created_at"]), reverse=True)]


@app.get("/api/documents/{document_id}")
def get_document(document_id: str) -> dict[str, object]:
    record = documents.get(document_id)
    if not record:
        raise error(404, "document_not_found", "The requested document does not exist.")
    return public_document(record)


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, object]:
    with collection_lock:
        record = documents.pop(document_id, None)
        if not record:
            raise error(404, "document_not_found", "The requested document does not exist.")
        rag.delete_document(document_id)
        if record.get("source"):
            Path(str(record["source"])).unlink(missing_ok=True)
        for page in PAGE_DIR.glob(f"{document_id}_p*.png"):
            page.unlink(missing_ok=True)
        # Office uploads are converted to a temporary PDF in PAGE_DIR before
        # rendering. Remove that derived copy with the source and page images.
        (PAGE_DIR / f"{document_id}.pdf").unlink(missing_ok=True)
        save_documents()
    return {"deleted": document_id}


@app.get("/api/documents/{document_id}/pages/{page_number}/image")
def page_image(document_id: str, page_number: int, thumb: bool = Query(default=False)):
    path = PAGE_DIR / f"{document_id}_p{page_number}.png"
    if not path.exists():
        legacy = next((page for page in rag.pages if page["document_id"] == document_id and page["page_number"] == page_number), None)
        if legacy:
            path = Path(str(legacy["image_path"]))
    if not path.exists():
        raise error(404, "page_not_found", "The requested page image does not exist.")
    if thumb:
        from PIL import Image
        image = Image.open(path).convert("RGB")
        image.thumbnail((560, 560))
        output = BytesIO()
        image.save(output, format="JPEG", quality=78, optimize=True)
        from fastapi.responses import Response
        return Response(output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/query")
def query(request: QueryRequest) -> dict[str, object]:
    if not rag.count:
        raise error(409, "empty_collection", "Upload and index a document before asking a question.")
    started = time.perf_counter()
    selected = set(request.document_ids or [])
    history = request.history[-8:]
    history_context = "\n".join(f"{turn.role}: {turn.content}" for turn in history)
    retrieval_question = f"{history_context}\nCurrent question: {request.question}" if history_context else request.question
    # FAISS and its backing metadata are updated by the ingestion worker. Keep
    # search and generation on a stable snapshot while documents change.
    with collection_lock:
        results = rag.search(retrieval_question, request.top_k, selected)
        if results and rag.models_available and request.generator_mode == "qwen2_vl":
            try:
                answer = rag.generate(request.question, results, history)
            except RuntimeError as exc:
                raise error(503, "generation_failed", str(exc)) from exc
        else:
            answer = None
    if not results:
        raise error(404, "no_matching_documents", "None of the selected documents are indexed.")
    high = max(float(page["similarity"]) for page in results)
    pages = []
    for rank, page in enumerate(results, start=1):
        score = float(page["similarity"])
        pages.append({"rank": rank, "document_id": page["document_id"], "document_name": page["document_name"], "page_number": page["page_number"], "similarity": round(score, 3), "image_url": f"/api/documents/{page['document_id']}/pages/{page['page_number']}/image", "thumb_url": f"/api/documents/{page['document_id']}/pages/{page['page_number']}/image?thumb=1"})
    model_status = rag.model_status()
    if model_status["models_enabled"] and not rag.models_available:
        raise error(503, "model_not_loaded", "The visual retriever has not loaded. Click Enable models and inspect the setup message.")
    if answer is not None:
        answer_mode = "clip + qwen2_vl_2b_4bit"
        warnings = []
    else:
        names = ", ".join(f"{page['document_name']} (page {page['page_number']})" for page in pages)
        if rag.models_available:
            answer = f"CLIP retrieved {names}. The answer generator is off; open the cited pages to inspect their contents."
            answer_mode = "clip_evidence_only"
            warnings = ["Pages were ranked with the visual retriever. No language model generated an answer."]
        else:
            answer = f"Evidence-only mode retrieved {names}. This demo cannot read page pixels; open the cited pages to verify the answer. Enable the local vision models for page-grounded answers."
            answer_mode = "evidence_only"
            warnings = ["Demo retrieval uses document names and query words. It does not inspect page pixels or generate document answers."]
    return {"query_id": uuid4().hex, "answer": answer, "answer_mode": answer_mode, "retrieval_score": round(high, 3), "pages": pages, "timings_ms": {"total": round((time.perf_counter() - started) * 1000, 1)}, "warnings": warnings}


@app.post("/api/documents/{document_id}/summary")
def summary(document_id: str) -> dict[str, object]:
    if document_id not in documents:
        raise error(404, "document_not_found", "The requested document does not exist.")
    if not rag.models_available:
        raise error(409, "generator_disabled", "Enable the local vision models before requesting a summary.")
    pages = [page for page in rag.pages if page["document_id"] == document_id]
    with collection_lock:
        answer = rag.generate("Summarize this document's main points, important numbers, and visual findings.", pages[:8])
    return {"document_id": document_id, "summary": answer}


@app.delete("/api/collection")
def clear_collection() -> dict[str, int]:
    with collection_lock:
        rag.clear()
        documents.clear()
        save_documents()
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
        shutil.rmtree(PAGE_DIR, ignore_errors=True)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        PAGE_DIR.mkdir(parents=True, exist_ok=True)
    return {"indexed_pages": 0}
