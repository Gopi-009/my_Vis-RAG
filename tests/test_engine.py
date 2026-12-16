import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import faiss
import numpy as np
from PIL import Image

from vision_rag.engine import CLIP_DIM, DEMO_DIM, VisionRAG, stable_vectors


class StableVectorsTests(unittest.TestCase):
    def test_vectors_are_repeatable_and_normalised(self) -> None:
        first = stable_vectors(["financial report page 1", "sales chart"])
        second = stable_vectors(["financial report page 1", "sales chart"])
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(np.linalg.norm(first, axis=1), [1.0, 1.0])

    def test_related_terms_score_higher(self) -> None:
        documents = stable_vectors(["financial report revenue", "holiday photograph"])
        query = stable_vectors(["revenue report"])[0]
        self.assertGreater(float(documents[0] @ query), float(documents[1] @ query))


class IndexPersistenceTests(unittest.TestCase):
    def test_clip_index_falls_back_to_demo_until_retriever_is_loaded(self) -> None:
        with TemporaryDirectory() as directory:
            rag = VisionRAG(Path(directory))
            rag.pages = [{
                "document_id": "doc",
                "document_name": "report.pdf",
                "page_number": 1,
                "image_path": "unused.png",
                "embedding_backend": "clip",
            }]
            rag._index_backend = "clip"
            rag.index = faiss.IndexFlatIP(CLIP_DIM)
            rag.index.add(np.ones((1, CLIP_DIM), dtype=np.float32))
            rag._save()

            restarted = VisionRAG(Path(directory))

            self.assertEqual(restarted._index_backend, "demo")
            self.assertEqual(restarted.pages[0]["embedding_backend"], "demo")
            self.assertEqual(restarted.index.d, DEMO_DIM)
            self.assertEqual(restarted.index.ntotal, 1)


class ImageOnlyRetrievalTests(unittest.TestCase):
    def test_visual_similarity_is_not_overridden_by_legacy_ocr_text(self) -> None:
        with TemporaryDirectory() as directory:
            rag = VisionRAG(Path(directory))
            rag.pages = [
                {"document_id": "doc", "document_name": "report.pdf", "page_number": 1,
                 "image_path": "unused-1.png", "ocr_text": "technical depth"},
                {"document_id": "doc", "document_name": "report.pdf", "page_number": 2,
                 "image_path": "unused-2.png"},
            ]
            rag._retriever = object()
            rag._retriever_processor = object()
            query = np.zeros((1, CLIP_DIM), dtype=np.float32)
            query[0, 1] = 1.0
            rag._embed = Mock(return_value=query)
            rag.index = faiss.IndexFlatIP(CLIP_DIM)
            vectors = np.zeros((2, CLIP_DIM), dtype=np.float32)
            vectors[1, 1] = 1.0
            rag.index.add(vectors)

            results = rag.search("technical depth", 1)

            self.assertEqual(results[0]["page_number"], 2)

    def test_legacy_ocr_text_is_removed_from_persisted_metadata(self) -> None:
        with TemporaryDirectory() as directory:
            rag = VisionRAG(Path(directory))
            rag.pages = [{
                "document_id": "doc",
                "document_name": "report.pdf",
                "page_number": 1,
                "image_path": "unused.png",
                "embedding_backend": "demo",
                "ocr_text": "legacy extracted text",
            }]
            rag._rebuild_demo_index()

            restarted = VisionRAG(Path(directory))

            self.assertNotIn("ocr_text", restarted.pages[0])
            self.assertNotIn("ocr_text", restarted.meta_file.read_text(encoding="utf-8"))

    def test_generator_receives_multiple_page_images_without_ocr_text(self) -> None:
        class FakeInputs(dict):
            def __init__(self):
                super().__init__(input_ids=np.zeros((1, 1), dtype=np.int64))

            @property
            def input_ids(self):
                return self["input_ids"]

            def to(self, _device: str):
                self.device = _device
                return self

        class FakeModel:
            def parameters(self):
                return iter([SimpleNamespace(device="cpu")])

            def generate(self, **kwargs):
                self.generation_options = kwargs
                return np.zeros((1, 1), dtype=np.int64)

        class FakeProcessor:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                self.template_options = kwargs
                return "prompt"

            def __call__(self, *, images, **kwargs):
                self.image_count = len(images)
                self.call_options = kwargs
                return FakeInputs()

            def batch_decode(self, completion, **kwargs):
                self.completion = completion
                self.decode_options = kwargs
                return ["Visual answer"]

        with TemporaryDirectory() as directory:
            rag = VisionRAG(Path(directory))
            processor = FakeProcessor()
            rag._generator = (FakeModel(), processor)
            pages = []
            for number in range(1, 4):
                image_path = Path(directory) / f"page-{number}.png"
                Image.new("RGB", (4, 4)).save(image_path)
                pages.append({
                    "document_name": "report.pdf",
                    "page_number": number,
                    "image_path": str(image_path),
                    "ocr_text": "must not appear in the answer prompt",
                })
            torch_module = ModuleType("torch")
            transformers_module = ModuleType("transformers")
            transformers_module.AutoProcessor = object
            transformers_module.BitsAndBytesConfig = object
            transformers_module.Qwen2VLForConditionalGeneration = object

            with patch.dict("sys.modules", {
                "torch": torch_module,
                "transformers": transformers_module,
            }):
                answer = rag.generate("What are the findings?", pages)

            self.assertEqual(processor.image_count, 3)
            prompt_text = processor.messages[1]["content"][0]["text"]
            self.assertNotIn("must not appear", prompt_text)
            self.assertIn("Visual answer", answer)


if __name__ == "__main__":
    unittest.main()
