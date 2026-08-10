# PDF RAG Assistant

A single-node conversational RAG service for PDF collections. It uses Docling
for extraction, Jina Embeddings v3 and Chroma for dense retrieval, BM25 for
keyword retrieval, Reciprocal Rank Fusion plus Qwen3 reranking, and Gemini for
answer generation.

## Architecture

```text
PDF -> parse/OCR -> chunk -> embed -> docstore + Chroma + BM25
Browser -> FastAPI/SSE -> classify/rewrite -> hybrid retrieval -> rerank -> Gemini
```

Chat sessions are stored transactionally in SQLite. Existing JSON sessions are
imported automatically the first time the application starts and are retained as
backups.

## Requirements

- Python 3.11 or 3.12
- A Google Gemini API key
- A CUDA-capable GPU is strongly recommended for the local embedding/reranking
  models. `CUDA_DEVICE=auto` falls back to CPU when CUDA is unavailable.

## Installation on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. When exposing the server beyond localhost, also
set a strong `APP_API_KEY` and explicitly configure `CORS_ORIGINS`.

## Ingest documents

Put PDFs in `content/`, then run:

```powershell
python ingest.py
```

Reingest a changed document without deleting the active version first:

```powershell
python ingest.py --pdf content\document.pdf --force-reingest
```

The replacement is committed only after every page parses and all chunks embed.
Corpus status is written to `docstore/corpus_manifest.json`.

Existing indexes created before version 3 continue to work, but must be force
reingested once to apply row-group table splitting and the new chunking version.

## Run the service

```powershell
python app.py
```

Open <http://127.0.0.1:8000>. The frontend uses same-origin `/api` requests.
If `APP_API_KEY` is configured, the browser asks for it once and stores it only
for the current tab session.

Endpoints:

- `GET /health` — process liveness
- `GET /ready` — corpus/store readiness
- `GET/POST /api/sessions` — session management
- `POST /api/chat` — conversational SSE stream
- `POST /api/search` — retrieval-only API

### Docker

After configuring `.env`, the same single-node service can be started with:

```powershell
docker compose up --build
```

The Compose port is bound to localhost by default. GPU container support depends
on the host's NVIDIA Container Toolkit and should be configured explicitly for
the target deployment environment.

## Delete an indexed document

Deletion now requires an explicit document stem and confirmation:

```powershell
python delete_pdf.py HZL_Annual_Report
```

Use `--yes` only in controlled automation.

## Tests

The lightweight standard-library suite can run before the ML stack is installed:

```powershell
python -m unittest discover -s tests -v
```

Full integration and RAG-quality evaluation require the dependencies and model
weights. See [ARCHITECTURE_REVIEW.md](ARCHITECTURE_REVIEW.md) for the evaluation
plan and remaining scaling considerations.

## Security and data handling

- Model output is escaped before Markdown formatting and browser insertion.
- Session IDs are validated UUIDs and never used as filesystem paths.
- CORS defaults to local origins.
- Request and response security limits are enabled.
- Queries, retrieved passages, and relevant history are sent to Gemini. Review
  provider retention and compliance settings before using sensitive documents.
- `.env`, source PDFs, databases, sessions, and logs are ignored by Git.

This remains a single-node design. Use an external database, distributed model
service, and job queue before horizontally scaling the API.
