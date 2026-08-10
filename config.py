"""Central, environment-aware configuration for the PDF RAG service."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Allows lightweight tooling before optional dependencies install.
    def load_dotenv(*_args, **_kwargs):
        return False


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _path(name: str, default: str) -> Path:
    value = Path(os.getenv(name, default))
    return value if value.is_absolute() else BASE_DIR / value


# Prevent optional torch compilation paths from requiring Triton on Windows.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

# Credentials and service configuration
HF_TOKEN = os.getenv("HUGGING_FACE_HUB_TOKEN", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
APP_API_KEY = os.getenv("APP_API_KEY", "")

# Web/API settings. The secure default is local-only.
APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = _env_int("APP_PORT", 8000)
APP_RELOAD = _env_bool("APP_RELOAD", False)
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",")
    if origin.strip()
]
MAX_QUERY_CHARS = _env_int("MAX_QUERY_CHARS", 8_000)
MAX_SESSION_NAME_CHARS = _env_int("MAX_SESSION_NAME_CHARS", 80)
MAX_TOP_K = _env_int("MAX_TOP_K", 10)
MAX_REQUEST_BYTES = _env_int("MAX_REQUEST_BYTES", 64 * 1024)
MAX_HISTORY_MESSAGES = _env_int("MAX_HISTORY_MESSAGES", 12)
MAX_HISTORY_CHARS = _env_int("MAX_HISTORY_CHARS", 24_000)
MAX_OUTPUT_TOKENS = _env_int("MAX_OUTPUT_TOKENS", 2_048)
LOG_MAX_BYTES = _env_int("LOG_MAX_BYTES", 10 * 1024 * 1024)
LOG_BACKUP_COUNT = _env_int("LOG_BACKUP_COUNT", 5)

# Models
IMAGE_VLM_MODEL = os.getenv("IMAGE_VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "jinaai/jina-embeddings-v3")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "Qwen/Qwen3-Reranker-0.6B")
EMBEDDING_MODEL_REVISION = os.getenv("EMBEDDING_MODEL_REVISION") or None
RERANKER_MODEL_REVISION = os.getenv("RERANKER_MODEL_REVISION") or None
IMAGE_VLM_MODEL_REVISION = os.getenv("IMAGE_VLM_MODEL_REVISION") or None
LOAD_VLM_4BIT = _env_bool("LOAD_VLM_4BIT", True)

# Device. "auto" resolves to CUDA when available and CPU otherwise.
CUDA_DEVICE = os.getenv("CUDA_DEVICE", "auto")
EMBEDDING_BATCH = _env_int("EMBEDDING_BATCH", 16)
RERANK_BATCH = _env_int("RERANK_BATCH", 4)
MODEL_CONCURRENCY = _env_int("MODEL_CONCURRENCY", 1)

# Chunking/retrieval
CHUNK_SIZE = _env_int("CHUNK_SIZE", 512)
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 64, minimum=0)
TABLE_CHUNK_SIZE = _env_int("TABLE_CHUNK_SIZE", 700)
TABLE_CONTEXT_SENTENCES = _env_int("TABLE_CONTEXT_SENTENCES", 2)
VECTOR_CANDIDATES = _env_int("VECTOR_CANDIDATES", 20)
BM25_CANDIDATES = _env_int("BM25_CANDIDATES", 20)
MIN_BM25_SCORE = float(os.getenv("MIN_BM25_SCORE", "0.0"))

# Ingestion
PARSE_WORKERS = _env_int("PARSE_WORKERS", 2)
PARSE_BATCH_SIZE = _env_int("PARSE_BATCH_SIZE", 5)
DO_OCR = _env_bool("DO_OCR", True)
ENABLE_IMAGE_VLM = _env_bool("ENABLE_IMAGE_VLM", False)

# Paths
CONTENT_DIR = _path("CONTENT_DIR", "content")
DOCSTORE_DIR = _path("DOCSTORE_DIR", "docstore")
DOCSTORE_FILE = _path("DOCSTORE_FILE", "docstore/docstore.json")
BM25_STORE_PATH = _path("BM25_STORE_PATH", "docstore/bm25_store.pkl")
CORPUS_MANIFEST_FILE = _path("CORPUS_MANIFEST_FILE", "docstore/corpus_manifest.json")
CHROMA_DB_PATH = _path("CHROMA_DB_PATH", "chroma_db")
LOG_DIR = _path("LOG_DIR", "logs")
LOG_FILE = _path("LOG_FILE", "logs/ingest.log")
SESSIONS_DIR = _path("SESSIONS_DIR", "sessions")
SESSIONS_DB_FILE = _path("SESSIONS_DB_FILE", "sessions/sessions.db")
STATIC_DIR = _path("STATIC_DIR", "static")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "pdf_chunks")

for directory in (
    CONTENT_DIR,
    DOCSTORE_DIR,
    CHROMA_DB_PATH,
    LOG_DIR,
    SESSIONS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
