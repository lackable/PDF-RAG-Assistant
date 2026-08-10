import os
import json
import logging
import tempfile
import threading
from typing import List, Dict, Any
from datetime import datetime

import config
from .models import ChunkRecord

logger = logging.getLogger(__name__)

# In-memory cache — avoids re-reading the entire JSON on every chunk lookup
_store_cache: Dict[str, Any] = None
_store_cache_mtime_ns: int | None = None
_store_lock = threading.RLock()

def _invalidate_cache():
    global _store_cache, _store_cache_mtime_ns
    _store_cache = None
    _store_cache_mtime_ns = None

def _load_store() -> Dict[str, Any]:
    global _store_cache, _store_cache_mtime_ns
    current_mtime = (
        os.stat(config.DOCSTORE_FILE).st_mtime_ns
        if os.path.exists(config.DOCSTORE_FILE)
        else None
    )
    if _store_cache is not None and current_mtime == _store_cache_mtime_ns:
        return _store_cache

    if not os.path.exists(config.DOCSTORE_FILE):
        _store_cache = {"pdfs": {}, "chunk_index": {}, "chunks": []}
        _store_cache_mtime_ns = None
        return _store_cache
        
    with open(config.DOCSTORE_FILE, "r", encoding="utf-8") as f:
        try:
            _store_cache = json.load(f)
            _store_cache_mtime_ns = current_mtime
            return _store_cache
        except Exception as e:
            logger.error(f"Failed to parse docstore JSON: {e}")
            _store_cache = {"pdfs": {}, "chunk_index": {}, "chunks": []}
            return _store_cache

def _save_store(store: Dict[str, Any]):
    os.makedirs(config.DOCSTORE_DIR, exist_ok=True)
    fd, tmp_file = tempfile.mkstemp(
        dir=config.DOCSTORE_DIR, suffix=".json.tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, config.DOCSTORE_FILE)
        _invalidate_cache()
    except Exception:
        try:
            os.remove(tmp_file)
        except OSError:
            pass
        raise

def pdf_exists(pdf_stem: str) -> bool:
    store = _load_store()
    return pdf_stem in store.get("pdfs", {})

def list_pdfs() -> Dict[str, Any]:
    store = _load_store()
    return store.get("pdfs", {})

def append_pdf(pdf_stem: str, source_file: str, total_pages: int, chunks: List[ChunkRecord]):
    replace_pdf(pdf_stem, source_file, total_pages, chunks)


def replace_pdf(pdf_stem: str, source_file: str, total_pages: int, chunks: List[ChunkRecord]):
    """Atomically replace one PDF and rebuild the chunk lookup index."""
    with _store_lock:
        store = _load_store()
        store["chunks"] = [
            c for c in store.get("chunks", []) if c.get("pdf_stem") != pdf_stem
        ]

        timestamp = (
            chunks[0].ingested_at
            if chunks and chunks[0].ingested_at
            else datetime.utcnow().isoformat()
        )
        store.setdefault("pdfs", {})[pdf_stem] = {
            "source_file": source_file,
            "total_pages": total_pages,
            "chunk_count": len(chunks),
            "ingested_at": timestamp,
        }

        for chunk in chunks:
            chunk.ingested_at = timestamp
            store["chunks"].append(chunk.model_dump(exclude={"embedding"}))

        store["chunk_index"] = {
            chunk["chunk_id"]: index for index, chunk in enumerate(store["chunks"])
        }
        _save_store(store)
        logger.info(f"Replaced {pdf_stem} with {len(chunks)} chunks in docstore.")

def delete_pdf(pdf_stem: str):
    with _store_lock:
        store = _load_store()
        if pdf_stem not in store.get("pdfs", {}):
            return

        del store["pdfs"][pdf_stem]
        store["chunks"] = [
            chunk
            for chunk in store.get("chunks", [])
            if chunk.get("pdf_stem") != pdf_stem
        ]
        store["chunk_index"] = {
            chunk["chunk_id"]: index
            for index, chunk in enumerate(store["chunks"])
        }
        _save_store(store)
        logger.info(f"Deleted {pdf_stem} from docstore.")

def get_chunk(chunk_id: str) -> Dict[str, Any]:
    store = _load_store()
    idx = store.get("chunk_index", {}).get(chunk_id)
    if idx is not None and idx < len(store.get("chunks", [])):
        return store["chunks"][idx]
    return None
