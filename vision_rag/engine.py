"""Render document pages and retrieve them directly from their images."""
from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
import json
import os
import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import faiss
import numpy as np
import pymupdf
from PIL import Image, ImageOps

DEMO_DIM = 512
CLIP_DIM = 512
CLIP_MODEL_ID = "openai/clip-vit-base-patch16"
GENERATOR_MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MIN_IMAGE_PIXELS = 256 * 28 * 28
MAX_IMAGE_PIXELS = 1280 * 28 * 28
ALLOWED_EXTENSIONS = {".pdf", ".pptx", ".docx", ".png", ".jpg", ".jpeg", ".webp"}
TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)
MODEL_RUNTIME_PINS = {"torch": "2.4.1", "transformers": "4.45.2", "bitsandbytes": "0.45.0"}


@dataclass(frozen=True)
class Page:
    document_id: str
    document_name: str
    page_number: int
    image_path: str


def model_runtime_version_error(installed: dict[str, str | None]) -> str | None:
    mismatches = []
    for package, expected in MODEL_RUNTIME_PINS.items():
        actual = installed.get(package)
        normalized = actual.split("+", 1)[0] if actual else None
        if normalized != expected:
            mismatches.append(f"{package} {actual or 'not installed'} (expected {expected})")
    if not mismatches:
        return None
    return (
        "Model loading stopped before downloading weights because the installed runtime "
        "does not match this project's pinned model environment: " + ", ".join(mismatches) +
        ". Create the model environment described in README.md and try again. "
        "The pinned versions are a starting point; CLIP and Qwen2-VL compatibility "
        "still needs validation on the target hardware."
    )


def stable_vectors(items: Iterable[str]) -> np.ndarray:
    """Non-semantic lexical fallback, clearly identified as demo mode."""
    values = list(items)
    vectors = np.zeros((len(values), DEMO_DIM), dtype=np.float32)
    for row, value in enumerate(values):
        for token in TOKEN_RE.findall(value.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vectors[row, int.from_bytes(digest, "little") % DEMO_DIM] += 1.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-12)
    return vectors


class VisionRAG:
    """Persistent page index with optional CLIP retrieval and Qwen vision answers."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_file = self.index_dir / "pages.faiss"
        self.meta_file = self.index_dir / "pages.json"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.pages: list[dict[str, object]] = []
        self.index = faiss.IndexFlatIP(DEMO_DIM)
        self._model_lock = threading.RLock()
        self._retriever = None
        self._retriever_processor = None
        self._generator = None
        self._device = None
        self._index_backend = "demo"
        self.model_error: str | None = None
        self._load()

    @property
    def count(self) -> int:
        return len(self.pages)

    @property
    def models_available(self) -> bool:
        return self._retriever is not None

    def model_status(self) -> dict[str, object]:
        return {
            "models_enabled": self.models_available or self._generator is not None or os.getenv("VISRAG_MODE", "demo").lower() == "models",
            "models_available": self.models_available,
            "device": str(self._device or "not loaded"),
            "retriever_backend": "clip" if self.models_available else "demo_lexical",
            "generator_available": self._generator is not None,
            "generator_mode": "qwen2_vl_2b_4bit" if self._generator else "evidence_only",
            "model_error": self.model_error,
        }

    def load_models(self) -> None:
        """Load the compact CLIP retriever and rebuild the page index."""
        with self._model_lock:
            if self._retriever is not None:
                return
            installed: dict[str, str | None] = {}
            for package in MODEL_RUNTIME_PINS:
                try:
                    installed[package] = package_version(package)
                except PackageNotFoundError:
                    installed[package] = None
            runtime_error = model_runtime_version_error(installed)
            if runtime_error:
                self.model_error = runtime_error
                raise RuntimeError(runtime_error)
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor

                if not torch.cuda.is_available():
                    raise RuntimeError("Quantized local answers require an NVIDIA GPU with CUDA enabled.")
                model_id = os.getenv("VISRAG_RETRIEVER_ID", CLIP_MODEL_ID)
                self._retriever_processor = CLIPProcessor.from_pretrained(model_id)
                self._retriever = CLIPModel.from_pretrained(
                    model_id, low_cpu_mem_usage=True,
                ).to("cpu").eval()
                self._device = torch.device("cuda")
                self._rebuild_clip_index()
                self.model_error = None
            except Exception as exc:
                self._retriever = self._retriever_processor = None
                self._device = None
                self._rebuild_demo_index()
                self.model_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(
                    "The CLIP visual retriever could not load. Check the Python 3.10 "
                    "model environment, install requirements-models.txt, and verify the NVIDIA driver. "
                    f"Details: {self.model_error}"
                ) from exc

    def _embed(self, values: list[str] | list[Image.Image], images: bool) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if self._retriever is None or self._retriever_processor is None:
            raise RuntimeError("The CLIP visual retriever has not been loaded.")
        batches = []
        for start in range(0, len(values), 8):
            batch = values[start:start + 8]
            inputs = (
                self._retriever_processor(images=batch, return_tensors="pt")
                if images else
                self._retriever_processor(text=batch, padding=True, truncation=True, return_tensors="pt")
            )
            with torch.inference_mode():
                features = (
                    self._retriever.get_image_features(**inputs)
                    if images else
                    self._retriever.get_text_features(**inputs)
                )
                batches.append(F.normalize(features.float(), p=2, dim=1).cpu().numpy())
        return np.concatenate(batches, axis=0) if batches else np.empty((0, CLIP_DIM), dtype=np.float32)

    def _load(self) -> None:
        metadata_changed = False
        if self.meta_file.exists():
            self.pages = json.loads(self.meta_file.read_text(encoding="utf-8"))
            for page in self.pages:
                page.setdefault("embedding_backend", "demo")
                if "ocr_text" in page:
                    del page["ocr_text"]
                    metadata_changed = True
                if "document_name" not in page:
                    page["document_name"] = page.pop("file_name", "Imported document")
                if "document_id" not in page:
                    key = f"{page['document_name']}:{page.get('image_path', '')}"
                    page["document_id"] = f"legacy-{hashlib.sha1(key.encode()).hexdigest()[:16]}"
        backends = {str(page.get("embedding_backend", "demo")) for page in self.pages}
        self._index_backend = backends.pop() if len(backends) == 1 else "demo"
        if self.index_file.exists():
            loaded = faiss.read_index(str(self.index_file))
            if loaded.ntotal == len(self.pages) and loaded.d == DEMO_DIM and self._index_backend == "demo":
                self.index = loaded
            else:
                self._rebuild_demo_index()
        elif self.pages:
            self._rebuild_demo_index()
        if metadata_changed:
            self._save()

    def _save(self) -> None:
        faiss.write_index(self.index, str(self.index_file))
        temporary = self.meta_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.pages, indent=2), encoding="utf-8")
        temporary.replace(self.meta_file)

    @staticmethod
    def _label(page: dict[str, object]) -> str:
        return f"{page['document_name']} page {page['page_number']}"

    def _rebuild_demo_index(self) -> None:
        self.index = faiss.IndexFlatIP(DEMO_DIM)
        self._index_backend = "demo"
        for page in self.pages:
            page["embedding_backend"] = "demo"
        if self.pages:
            self.index.add(stable_vectors([self._label(page) for page in self.pages]))
        self._save()

    def _embed_page_images(self, pages: list[dict[str, object]]) -> np.ndarray:
        embeddings = []
        for start in range(0, len(pages), 8):
            images = []
            try:
                for page in pages[start:start + 8]:
                    with Image.open(str(page["image_path"])) as image:
                        images.append(image.convert("RGB"))
                embeddings.append(self._embed(images, images=True))
            finally:
                for image in images:
                    image.close()
        return np.concatenate(embeddings, axis=0) if embeddings else np.empty((0, CLIP_DIM), dtype=np.float32)

    def _rebuild_clip_index(self) -> None:
        self.index = faiss.IndexFlatIP(CLIP_DIM)
        self._index_backend = "clip"
        if not self.pages:
            self._save()
            return
        vectors = self._embed_page_images(self.pages)
        for page in self.pages:
            page["embedding_backend"] = "clip"
        self.index.add(vectors)
        self._save()

    def add_document(self, document_id: str, document_name: str, source_path: Path, pages_dir: Path,
                     progress: Callable[[int, int], None] | None = None) -> int:
        rendered = render_to_pages(source_path, pages_dir, document_id, document_name, progress)
        backend = "clip" if self.models_available else "demo"
        records = [{**page.__dict__, "embedding_backend": backend} for page in rendered]
        if self.models_available:
            self.pages.extend(records)
            if self._index_backend != "clip" or self.index.d != CLIP_DIM:
                self._rebuild_clip_index()
            else:
                vectors = self._embed_page_images(records)
                self.index.add(vectors)
                self._save()
        else:
            self.pages.extend(records)
            self._rebuild_demo_index()
        return len(rendered)

    def search(self, question: str, top_k: int, document_ids: set[str] | None = None) -> list[dict[str, object]]:
        candidate_indices = [i for i, page in enumerate(self.pages)
                             if not document_ids or page["document_id"] in document_ids]
        if not candidate_indices:
            return []
        if self.models_available:
            query = self._embed([question], images=False)[0]
            all_vectors = np.asarray(self.index.reconstruct_n(0, self.index.ntotal), dtype=np.float32)
            scores = all_vectors[candidate_indices] @ query
        else:
            scores = stable_vectors([self._label(self.pages[i]) for i in candidate_indices]) @ stable_vectors([question])[0]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.pages[candidate_indices[int(i)]], "similarity": float(scores[int(i)])} for i in order]

    def generate(self, question: str, pages: list[dict[str, object]], history: list[object] | None = None) -> str:
        """Answer directly from retrieved page images with 4-bit Qwen2-VL-2B."""
        images: list[Image.Image] = []
        try:
            import torch
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
            with self._model_lock:
                if self._generator is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError("The 4-bit Qwen2-VL answer model requires an NVIDIA CUDA GPU.")
                    free_memory, _ = torch.cuda.mem_get_info()
                    if free_memory < 2.5 * 1024**3:
                        free_gib = free_memory / 1024**3
                        raise RuntimeError(
                            "Qwen2-VL 2B needs about 2.5 GiB of free GPU memory for this configuration; "
                            f"only {free_gib:.1f} GiB is available. Close GPU-heavy applications and retry."
                        )
                    model_id = os.getenv("VISRAG_GENERATOR_ID", GENERATOR_MODEL_ID)
                    processor = AutoProcessor.from_pretrained(
                        model_id,
                        min_pixels=MIN_IMAGE_PIXELS,
                        max_pixels=MAX_IMAGE_PIXELS,
                    )
                    quantization = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                    model = Qwen2VLForConditionalGeneration.from_pretrained(
                        model_id, torch_dtype=torch.float16,
                        quantization_config=quantization,
                        device_map="auto",
                        max_memory={0: "3GiB", "cpu": "8GiB"},
                        low_cpu_mem_usage=True,
                    )
                    model.eval()
                    self._generator = (model, processor)
                model, processor = self._generator
                answer_pages = pages[:3]
                for page in answer_pages:
                    with Image.open(str(page["image_path"])) as image:
                        images.append(image.convert("RGB"))
                instruction = (
                    "Answer the user's question directly using only evidence from the retrieved document "
                    "page images. Inspect the visible text, charts, tables, figures, and layout in those "
                    "images. For questions about the document's topic, summarize its specific subject and "
                    "content, not just its title or series label. If the visual evidence is insufficient, "
                    "say what cannot be determined. Do not guess or output only a page label or citation."
                )
                if history:
                    prior = "\n".join(f"{turn.role}: {turn.content}" for turn in history[-8:])
                    instruction += "\nConversation context:\n" + prior
                content = [{"type": "text", "text": f"{instruction}\nQuestion: {question}"}]
                content.extend({"type": "image", "image": image} for image in images)
                messages = [
                    {
                        "role": "system",
                        "content": "You are a careful document assistant. Give a clear, useful answer in plain language.",
                    },
                    {"role": "user", "content": content},
                ]
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[prompt], images=images, padding=True, return_tensors="pt")
                device = next(model.parameters()).device
                inputs = inputs.to(device)
                generated = model.generate(**inputs, max_new_tokens=256, do_sample=False)
                completion = generated[:, inputs.input_ids.shape[1]:]
                answer = processor.batch_decode(completion, skip_special_tokens=True)[0].strip()
                if not answer:
                    raise RuntimeError("Qwen2-VL returned an empty answer.")
                citations = " ".join(
                    f"[{page['document_name']}, page {page['page_number']}]"
                    for page in answer_pages
                )
                answer = f"{answer} {citations}"
                for image in images:
                    image.close()
                images.clear()
                self.model_error = None
                return answer
        except Exception as exc:
            for image in images:
                image.close()
            self._generator = None
            if "model" in locals():
                del model
            if "torch" in locals() and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.model_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(f"The quantized Qwen2-VL answer model failed: {self.model_error}") from exc

    def delete_document(self, document_id: str) -> int:
        before = len(self.pages)
        self.pages = [page for page in self.pages if page["document_id"] != document_id]
        if self.models_available:
            self._rebuild_clip_index()
        else:
            self._rebuild_demo_index()
        return before - len(self.pages)

    def clear(self) -> None:
        self.pages = []
        self.index = faiss.IndexFlatIP(CLIP_DIM if self.models_available else DEMO_DIM)
        self._index_backend = "clip" if self.models_available else "demo"
        self.index_file.unlink(missing_ok=True)
        self.meta_file.unlink(missing_ok=True)


def render_to_pages(file_path: Path, pages_dir: Path, document_id: str, document_name: str,
                    progress: Callable[[int, int], None] | None = None) -> list[Page]:
    pages_dir.mkdir(parents=True, exist_ok=True)
    suffix = file_path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        output = pages_dir / f"{document_id}_p1.png"
        with Image.open(file_path) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(output, "PNG")
        if progress:
            progress(1, 1)
        return [Page(document_id, document_name, 1, str(output))]
    pdf_path = office_to_pdf(file_path, pages_dir) if suffix in {".pptx", ".docx"} else file_path
    document = pymupdf.open(pdf_path)
    try:
        total = len(document)
        if not total:
            raise ValueError("The PDF contains no pages.")
        rendered = []
        for number, pdf_page in enumerate(document, start=1):
            output = pages_dir / f"{document_id}_p{number}.png"
            pdf_page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False).save(output)
            rendered.append(Page(document_id, document_name, number, str(output)))
            if progress:
                progress(number, total)
        return rendered
    finally:
        document.close()


def office_to_pdf(file_path: Path, output_dir: Path) -> Path:
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if not office:
        raise RuntimeError("LibreOffice is required for Word and PowerPoint files. Install it and add soffice to PATH.")
    subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(output_dir), str(file_path)],
                   check=True, capture_output=True, text=True, timeout=120)
    converted = output_dir / f"{file_path.stem}.pdf"
    if not converted.exists():
        raise RuntimeError(f"LibreOffice could not convert {file_path.name} to PDF.")
    return converted
