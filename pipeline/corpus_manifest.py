"""Atomic corpus-state manifest used to detect incomplete index updates."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import config


MANIFEST_PATH = Path(config.CORPUS_MANIFEST_FILE)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def read() -> dict[str, Any]:
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "unknown"}


def write(status: str, **values: Any) -> dict[str, Any]:
    manifest = read()
    chunking_version = values.pop("chunking_version", 2)
    manifest.update(values)
    manifest.update(
        {
            "status": status,
            "updated_at": _now(),
            "embedding_model": config.EMBEDDING_MODEL,
            "embedding_model_revision": config.EMBEDDING_MODEL_REVISION,
            "chunking_version": chunking_version,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "table_chunk_size": config.TABLE_CHUNK_SIZE,
        }
    )
    if status == "updating":
        manifest["pending_version"] = str(uuid.uuid4())
    elif status == "ready":
        manifest["corpus_version"] = manifest.pop(
            "pending_version", str(uuid.uuid4())
        )
        manifest.pop("error", None)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=MANIFEST_PATH.parent, suffix=".manifest.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, MANIFEST_PATH)
    except Exception:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise
    return manifest
