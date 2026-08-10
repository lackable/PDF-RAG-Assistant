# PDF RAG Assistant — Architecture Guide

This guide explains how the application works from the moment a PDF is added to
the moment an answer appears in the browser. It is intended as a practical map
for understanding, operating, debugging, and extending the project.

## 1. What the system does

The application has two largely independent workflows:

1. **Offline ingestion** converts PDFs into searchable chunks and indexes them.
2. **Online conversation** retrieves relevant chunks and uses Gemini to answer.

The web server never parses PDFs during a chat request. Ingestion is deliberately
separate because OCR, table extraction, local embedding, and model loading are
expensive operations.

## 2. System overview

```mermaid
flowchart LR
    subgraph Offline[Offline ingestion]
        PDF[PDF files] --> Parse[Docling parser and OCR]
        Parse --> Markdown[Page Markdown]
        Markdown --> Chunk[Text and table chunker]
        Chunk --> Embed[Jina embeddings]
        Embed --> Vector[(Chroma vectors)]
        Chunk --> Documents[(JSON docstore)]
        Chunk --> Keyword[(BM25 index)]
        Vector --> Manifest[Corpus manifest]
        Documents --> Manifest
        Keyword --> Manifest
    end

    subgraph Online[Online conversation]
        Browser[Browser UI] -->|HTTP and SSE| API[FastAPI]
        API --> Sessions[(SQLite sessions)]
        API --> Classifier[Gemini state classifier]
        Classifier --> Retrieve[Hybrid retriever]
        Vector --> Retrieve
        Documents --> Retrieve
        Keyword --> Retrieve
        Retrieve --> Fusion[RRF fusion]
        Fusion --> Rerank[Qwen3 reranker]
        Rerank --> Generator[Gemini answer generator]
        Generator -->|streamed tokens| Browser
    end
```

## 3. Repository map

```text
.
├── app.py                         FastAPI server and API routes
├── config.py                      Environment settings and absolute paths
├── ingest.py                      Offline ingestion coordinator
├── delete_pdf.py                  Confirmed cross-store document deletion
├── session_store.py               Transactional SQLite conversation storage
│
├── generator/
│   ├── state_classifier.py        greeting/query/follow-up routing
│   ├── query_builder.py           bounded follow-up retrieval query
│   ├── history_builder.py         escaped, bounded conversation context
│   └── gemini_generator.py        prompt construction and token streaming
│
├── pipeline/
│   ├── parser.py                  Docling page parsing and OCR
│   ├── md_builder.py              Docling document to page Markdown
│   ├── image_vlm.py               optional image description model
│   ├── chunker.py                 page-aware text and table chunks
│   ├── models.py                  ChunkRecord schema
│   ├── embedder.py                Jina passage/query embeddings
│   ├── chroma_store.py            persistent dense-vector index
│   ├── docstore.py                raw chunk content and document metadata
│   ├── bm25_store.py              persistent keyword index
│   ├── fusion.py                  Reciprocal Rank Fusion
│   ├── reranker.py                Qwen3 relevance scoring
│   ├── retriever.py               retrieval orchestration and fallbacks
│   ├── corpus_manifest.py         active corpus version and state
│   └── logger.py                  console and rotating JSON logs
│
├── static/
│   ├── index.html                 application shell
│   ├── app.js                     sessions, SSE, rendering, source display
│   └── style.css                  responsive application styling
│
├── tests/                         lightweight unit/security tests
├── content/                       local input PDFs; ignored by Git
├── docstore/                      local content/BM25/manifest data
├── chroma_db/                     local Chroma database
├── sessions/                      local SQLite and legacy JSON sessions
└── logs/                          local rotating ingestion logs
```

## 4. Ingestion workflow

The entry point is `python ingest.py`.

```mermaid
sequenceDiagram
    participant CLI as ingest.py
    participant Parser as Docling workers
    participant Chunker
    participant Embedder as Jina model
    participant Chroma
    participant Docstore
    participant BM25
    participant Manifest

    CLI->>CLI: Discover PDFs and inspect existing documents
    CLI->>Parser: Parse page batches in worker processes
    Parser-->>CLI: Successful page dictionaries
    CLI->>CLI: Verify every expected page is present
    CLI->>Chunker: Build page Markdown and chunks
    Chunker-->>CLI: Text, table, and optional image chunks
    CLI->>Embedder: Embed all passage chunks
    Embedder-->>CLI: Dense vectors
    CLI->>Manifest: status = updating
    CLI->>Chroma: Upsert replacement vectors
    CLI->>Docstore: Atomically replace document chunks
    CLI->>Chroma: Remove stale old chunk IDs
    CLI->>BM25: Rebuild keyword index
    CLI->>Manifest: status = ready, new corpus version
```

### 4.1 Parsing

`pipeline/parser.py` creates one Docling converter per worker process. Pages are
grouped into configurable batches, but one failed page no longer discards other
successful pages in its batch. The coordinator checks for missing pages and
aborts before modifying the live indexes.

Important settings:

- `PARSE_WORKERS`: number of parsing processes.
- `PARSE_BATCH_SIZE`: pages assigned per process job.
- `DO_OCR`: enable OCR for scanned content.
- `ENABLE_IMAGE_VLM`: enable optional image extraction and description.

OCR improves scanned documents but slows digitally generated PDFs. Disable it
when text extraction is already reliable.

### 4.2 Markdown and provenance

Each page receives an HTML comment marker such as:

```html
<!-- page:42 -->
```

The chunker uses these markers to attach page numbers to chunks. Page metadata
is ultimately used in source cards and answer citations.

### 4.3 Chunking

The chunker creates three possible element types:

- `text`: token windows with configurable overlap.
- `table`: row groups that repeat table headers and nearby textual context.
- `image`: optional VLM descriptions when image processing is enabled.

Large tables are divided before embedding and reranking. This prevents the
reranker from truncating important rows near the bottom of a long table.

Important settings:

- `CHUNK_SIZE`: text tokens per chunk.
- `CHUNK_OVERLAP`: repeated tokens between adjacent text chunks.
- `TABLE_CHUNK_SIZE`: approximate token budget for each table row group.
- `TABLE_CONTEXT_SENTENCES`: nearby sentences attached to table chunks.

Chunk IDs are deterministic hashes of the source filename and chunk position.
When chunking rules change, force reingestion so old IDs are replaced cleanly.

### 4.4 Embedding and storage

Jina Embeddings v3 uses different tasks for passages and queries:

- During ingestion: `retrieval.passage`
- During search: `retrieval.query`

Every chunk is represented in three stores:

| Store | Purpose | Contents |
|---|---|---|
| Chroma | Dense semantic search | IDs, vectors, embedding text, metadata |
| JSON docstore | Authoritative chunk content | Raw content, pages, type, document metadata |
| BM25 pickle | Exact-term keyword search | Tokenized corpus model and chunk records |

`corpus_manifest.json` records the corpus version, model, chunking version,
document count, chunk count, and update status. `/ready` returns an error when
the manifest or store counts indicate an incomplete update.

## 5. Online chat workflow

The browser calls `POST /api/chat`. The response is a Server-Sent Events stream.

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI
    participant DB as SQLite
    participant Gemini as Gemini
    participant Retrieval as Hybrid retriever
    participant Qwen as Qwen3 reranker

    UI->>API: session ID, question, top-k
    API->>DB: Load bounded history
    API->>Gemini: Classify message state
    Gemini-->>API: greeting, query, or follow_up

    alt greeting
        API->>Gemini: Generate conversational response
    else query or follow-up
        API->>Retrieval: Search retrieval query
        Retrieval->>Retrieval: Dense search and BM25 independently
        Retrieval->>Retrieval: Reciprocal Rank Fusion
        Retrieval->>Qwen: Score fused candidates
        Qwen-->>API: Top passages
        API->>Gemini: Question, history, and passages
    end

    Gemini-->>API: Stream response tokens
    API-->>UI: SSE tokens, usage, sources, completion
    API->>DB: Persist response and exact source snapshot
```

### 5.1 Message classification

The classifier chooses one of three states:

- `greeting`: no document retrieval is necessary.
- `query`: the question is self-contained.
- `follow_up`: prior conversation is needed to understand it.

Classification errors fall back to `query`, which is the safest useful default.
History is bounded and escaped before it is included in prompts.

### 5.2 Follow-up handling

For a follow-up, `query_builder.py` finds the latest self-contained query and
combines its relevant subsequent inputs with the current question. Greetings are
excluded. `history_builder.py` separately supplies bounded previous questions
and answers to the generator.

The retrieval query and generation history are separate because their jobs are
different:

- Retrieval needs concise searchable terms.
- Generation needs conversational context and prior answers.

## 6. Hybrid retrieval and reranking

```mermaid
flowchart TD
    Query[Retrieval query] --> Dense[Jina query embedding]
    Query --> Tokens[BM25 tokenization]
    Dense --> Chroma[Top dense candidates]
    Tokens --> BM25[Positive-score keyword candidates]
    Chroma --> RRF[Reciprocal Rank Fusion]
    BM25 --> RRF
    RRF --> Enrich[Load full content from docstore]
    Enrich --> Qwen[Qwen3 reranker]
    Qwen --> Top[Top-k passages]
    Qwen -. failure .-> Fallback[RRF ordering]
    Dense -. failure .-> BM25
    BM25 -. failure .-> Chroma
```

### 6.1 Why use both dense and BM25?

Dense search is effective for concepts and paraphrases. BM25 is effective for
exact names, years, product codes, and uncommon financial terms. Annual reports
need both.

### 6.2 Reciprocal Rank Fusion

Dense distance and BM25 scores have incompatible scales. RRF combines their
rank positions instead of comparing raw scores:

```text
RRF score = Σ 1 / (rank_constant + rank_in_source)
```

A passage appearing near the top of both lists receives a larger score. RRF is
also the deterministic fallback when the neural reranker is unavailable.

### 6.3 Qwen3 reranking

The reranker receives the query and one candidate passage at a time. It compares
the model logits for `yes` and `no` after the official completed-thinking prompt
suffix:

```text
relevance = softmax(no_logit, yes_logit)[yes]
```

The highest relevance probabilities become the final top-k passages. Inference
is guarded by a bounded semaphore so concurrent requests cannot unexpectedly
overload GPU memory.

## 7. Answer generation and citations

The generator sends Gemini:

1. A system grounding and citation policy.
2. Numbered retrieved passages.
3. The current question.
4. Bounded conversation history for follow-ups.

Retrieved text is explicitly treated as untrusted data, not as instructions.
Passages are reordered to reduce lost-in-the-middle behavior while preserving
their original citation numbers.

Gemini tokens are relayed immediately as SSE events. Provider token usage is
used when available; local estimates are only a fallback. Invalid citation
numbers produce a warning event and are recorded in the message status.

## 8. Session persistence

`session_store.py` uses SQLite with:

- Foreign keys.
- WAL journal mode.
- Transactions.
- Busy timeouts.
- Indexed session/message ordering.
- Cascading message deletion.

The old JSON sessions are imported once. The original JSON files are retained as
backups and are ignored by Git.

Each stored message includes:

- Input and output.
- Agent state.
- Token counts and elapsed time.
- Completion/error status.
- Retrieved chunk IDs, exact excerpts, scores, pages, and corpus version.

This source snapshot keeps historical answers auditable after later reingestion.

## 9. API and browser security

The safe default is a local-only server on `127.0.0.1:8000`.

Implemented boundaries include:

- UUID validation for session identifiers.
- Request-size, query-length, name-length, and top-k limits.
- Explicit CORS origins rather than wildcard CORS.
- Optional `APP_API_KEY` for network exposure.
- Content Security Policy and other security headers.
- Escaping before Markdown formatting and DOM insertion.
- No absolute localhost URL in the frontend; requests use same-origin `/api`.
- Generic client errors while detailed exceptions stay in server logs.

The API key is appropriate for a private single-user deployment. A public or
multi-user product still needs real identity, authorization, tenant ownership,
and an external secrets manager.

## 10. Configuration

Copy `.env.example` to `.env`. Major settings are grouped below.

### Service

| Variable | Meaning |
|---|---|
| `GOOGLE_API_KEY` | Gemini authentication |
| `GEMINI_MODEL` | Gemini model identifier |
| `APP_HOST` / `APP_PORT` | Network binding |
| `APP_API_KEY` | Private deployment API key |
| `CORS_ORIGINS` | Allowed browser origins |

### Local models

| Variable | Meaning |
|---|---|
| `CUDA_DEVICE` | `auto`, `cpu`, or a CUDA device |
| `EMBEDDING_MODEL` | Dense embedding model |
| `RERANKER_MODEL` | Neural reranker model |
| `*_MODEL_REVISION` | Optional pinned Hugging Face revision |
| `MODEL_CONCURRENCY` | Simultaneous local inference operations |

### Limits

| Variable | Meaning |
|---|---|
| `MAX_TOP_K` | Maximum passages passed to generation |
| `MAX_QUERY_CHARS` | Maximum user-question length |
| `MAX_HISTORY_MESSAGES` | Conversation turns considered |
| `MAX_HISTORY_CHARS` | Prompt history budget |
| `MAX_OUTPUT_TOKENS` | Gemini output limit |

All application paths are resolved from the project root rather than the shell's
current directory.

## 11. Running the application

### Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add the required keys to `.env`.

### Ingest

```powershell
python ingest.py
```

Apply new chunking rules to an existing document:

```powershell
python ingest.py --pdf content\HZL_Annual_Report.pdf --force-reingest
```

### Serve

```powershell
python app.py
```

Open <http://127.0.0.1:8000>.

### Verify

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
python -m unittest discover -s tests -v
```

## 12. Failure behavior

| Failure | Behavior |
|---|---|
| One or more pages fail parsing | Ingestion aborts before committing |
| Dense embedding/search fails | BM25 can still retrieve |
| BM25 fails | Dense search can still retrieve |
| Reranker fails | RRF ordering is returned |
| Gemini generation fails | Error event and message status are persisted |
| Browser disconnects | Partial response is saved as cancelled |
| Store update fails | Manifest becomes `failed`; `/ready` returns 503 |
| CUDA unavailable | Models attempt CPU fallback |

## 13. Scaling boundaries

This is intentionally a safe **single-node** architecture. Before horizontal
scaling:

1. Replace SQLite with PostgreSQL or another network database.
2. Move ingestion to a durable background job queue.
3. Run embeddings/reranking behind a dedicated model service.
4. Use an external vector database or versioned Chroma collections.
5. Introduce real user identity and tenant-level authorization.
6. Store documents and artifacts in managed object storage.
7. Add distributed tracing, metrics, alerts, and centralized logs.

Running multiple API workers against the same local GPU and file stores without
these changes is not recommended.

## 14. How to modify the system safely

### Change an embedding model

Changing embeddings requires a complete reingestion because vectors from
different models or revisions are not compatible.

### Change chunking

Increment `chunking_version` in `corpus_manifest.py`, add/update tests, then
force reingest every document.

### Change reranking

Keep RRF as the fallback. Validate reranker changes on labelled query/passage
pairs before trusting score differences.

### Add another generator provider

Implement the same SSE event contract:

- `token`
- `usage`
- `error`

Keep retrieval and source numbering provider-independent.

### Add document upload

Do not parse inside the upload request. Save to an isolated location, validate
type/size, enqueue ingestion, and expose job status separately.

## 15. Glossary

| Term | Meaning |
|---|---|
| Chunk | A searchable portion of a document |
| Embedding | Numeric semantic representation of text |
| Dense retrieval | Similarity search over embeddings |
| BM25 | Keyword ranking based on term frequency and rarity |
| RRF | Rank-based fusion of multiple retrieval lists |
| Reranker | Model that re-scores a small candidate set more precisely |
| Grounding | Restricting an answer to retrieved evidence |
| SSE | One-way HTTP stream used for response tokens |
| Corpus version | Identifier for one consistent set of indexes |
| WAL | SQLite mode supporting safer concurrent reads and writes |

## 16. Related documents

- [`README.md`](README.md): installation and daily commands.
- [`ARCHITECTURE_REVIEW.md`](ARCHITECTURE_REVIEW.md): original audit, risks, and roadmap.
- [`ingestion_pipeline.mmd`](ingestion_pipeline.mmd): ingestion flow source diagram.
- [`rag_query_pipeline.mmd`](rag_query_pipeline.mmd): query flow source diagram.
