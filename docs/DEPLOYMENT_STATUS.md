# Smart Vis-RAG deployment status

**Checked:** 2026-12-14
**Target checked:** Windows development workspace; Docker CLI 29.8.0 is present, but Docker Desktop is not installed/registered and its Linux engine is unavailable.

## Readiness checklist

- [x] Docker Compose configuration parses with `docker compose config`.
- [x] Frontend production build passes with `npm --prefix frontend run build`.
- [x] API upload, asynchronous image indexing, evidence query, thumbnail, and delete flow passed in a temporary collection in the Downloads project.
- [ ] Build and launch both containers. `docker info` cannot reach `dockerDesktopLinuxEngine`, and `docker desktop start` fails because the Docker Desktop registry key is absent.
- [ ] Verify containerized PDF and image upload/query flows with `data/` persistence.
- [ ] Verify PPTX and DOCX conversion. LibreOffice (`soffice`) is not installed in this Windows workspace; the API container installs LibreOffice, but that image has not been built or exercised.
- [ ] Verify real VisRAG-Ret retrieval and Qwen2-VL answers on a compatible host. The current Downloads environment has Torch 2.14.1 and Transformers 5.18.0; the model preflight correctly refuses to download weights with this runtime.
- [ ] Before public exposure, add HTTPS termination, authentication, and request/rate controls. The current Compose file is a local demo deployment.

The published port is bound to `127.0.0.1` in Compose so this demo is local-only by default.

## Deployment smoke flow

Once Docker Desktop is running, from the project root:

```powershell
docker compose up --build
```

Open `http://localhost:8080` and check: API health, upload a small PDF and image, wait for indexing, ask a question, open a cited evidence page, restart the stack, and confirm the documents remain in `data/`. Test PPTX/DOCX only after confirming the API container is healthy and LibreOffice is available inside it.

## Rollback

Stop the stack with `Ctrl+C`, then run `docker compose down`. The Compose setup bind-mounts project `data/`, so `docker compose down` leaves uploaded files and the local index in place. Back up `data/` before upgrades and restore that backup if the new version cannot read the collection. Do not remove the bind-mounted data directory during rollback.

Rollback if the API health check fails repeatedly, uploads/indexing fail, evidence images cannot be opened, persisted documents disappear after restart, or generated responses cannot be grounded in the displayed evidence.
