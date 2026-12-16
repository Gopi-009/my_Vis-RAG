# Smart Vis-RAG audit

| Area | Status before build | Current action |
| --- | --- | --- |
| Ingestion | Partial synchronous API | Asynchronous jobs and persisted documents implemented |
| Retrieval | Broken demo vectors based on salted hashes | Stable deterministic FAISS demo retrieval implemented |
| Ranking/confidence | Missing | Ranked evidence and explicit confidence implemented |
| Generation/summaries | Unsafe for the available 4 GB GPU | Evidence-only mode is the safe default |
| API | Partial | Document, job, system, query and page-image contract implemented |
| Frontend | Single demo view | Responsive workspace and evidence viewer implemented |
| Tests/tooling | Missing | Engine regression tests added; full CI remains future work |

The previous fallback did not interpret pages and could return arbitrary sources because it embedded filenames and queries in unrelated, process-random vector spaces. It has been replaced with a stable, explicitly limited evidence-only mode.
