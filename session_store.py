"""Transactional SQLite-backed conversational session storage.

Existing JSON sessions are imported once and retained as read-only backups.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import config


logger = logging.getLogger(__name__)
DB_FILE = Path(config.SESSIONS_DB_FILE)
LEGACY_INDEX_FILE = Path(config.SESSIONS_DIR) / "index.json"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


@contextmanager
def _connect():
    connection = sqlite3.connect(DB_FILE, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA busy_timeout = 30000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                agent_state TEXT NOT NULL,
                input_text TEXT NOT NULL,
                output_text TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                time_taken_s REAL,
                sources_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'complete',
                created_at TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_updated
                ON sessions(updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, id);

            CREATE TABLE IF NOT EXISTS migrations (
                name TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            """
        )
    _migrate_legacy_json()


def _migrate_legacy_json() -> None:
    migration_name = "legacy_json_sessions_v1"
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM migrations WHERE name = ?", (migration_name,)
        ).fetchone():
            return

        imported = 0
        if LEGACY_INDEX_FILE.exists():
            try:
                index = json.loads(LEGACY_INDEX_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                logger.exception("Could not read legacy session index")
                index = []

            for item in index:
                session_id = str(item.get("id", ""))
                try:
                    uuid.UUID(session_id)
                except ValueError:
                    logger.warning("Skipping invalid legacy session id: %r", session_id)
                    continue

                session_file = Path(config.SESSIONS_DIR) / f"{session_id}.json"
                try:
                    data = json.loads(session_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    data = {"messages": []}

                created_at = str(
                    item.get("created_at") or data.get("created_at") or _utc_now()
                )
                updated_at = str(item.get("updated_at") or created_at)
                name = str(item.get("name") or data.get("name") or "New Chat")[
                    : config.MAX_SESSION_NAME_CHARS
                ]
                connection.execute(
                    """
                    INSERT OR IGNORE INTO sessions(id, name, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (session_id, name, created_at, updated_at),
                )

                existing = connection.execute(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
                ).fetchone()[0]
                if existing:
                    continue

                for message in data.get("messages", []):
                    connection.execute(
                        """
                        INSERT INTO messages(
                            session_id, agent_state, input_text, output_text,
                            input_tokens, output_tokens, time_taken_s,
                            sources_json, status, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            str(message.get("agent_state") or "query"),
                            str(message.get("input") or ""),
                            str(message.get("output") or ""),
                            message.get("input_tokens"),
                            message.get("output_tokens"),
                            message.get("time_taken_s"),
                            json.dumps(message.get("sources") or [], ensure_ascii=False),
                            str(message.get("status") or "complete"),
                            created_at,
                        ),
                    )
                imported += 1

        connection.execute(
            "INSERT OR IGNORE INTO migrations(name, applied_at) VALUES (?, ?)",
            (migration_name, _utc_now()),
        )
        if imported:
            logger.info("Imported %s legacy JSON sessions into SQLite", imported)


def _normalize_session_id(session_id: str | uuid.UUID) -> str:
    return str(uuid.UUID(str(session_id)))


def create_session(name: str | None = None) -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    now = _utc_now()
    session_name = (name or "New Chat").strip()[: config.MAX_SESSION_NAME_CHARS]
    session_name = session_name or "New Chat"
    with _connect() as connection:
        connection.execute(
            "INSERT INTO sessions(id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, session_name, now, now),
        )
    return {
        "id": session_id,
        "name": session_name,
        "created_at": now,
        "updated_at": now,
    }


def list_sessions() -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, name, created_at, updated_at FROM sessions ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def get_session(session_id: str | uuid.UUID) -> dict[str, Any] | None:
    normalized = _normalize_session_id(session_id)
    with _connect() as connection:
        session = connection.execute(
            "SELECT id, name, created_at, updated_at FROM sessions WHERE id = ?",
            (normalized,),
        ).fetchone()
        if not session:
            return None
        messages = _get_messages(connection, normalized)
    result = dict(session)
    result["messages"] = messages
    return result


def _get_messages(
    connection: sqlite3.Connection, session_id: str
) -> list[dict[str, Any]]:
    rows = connection.execute(
        """
        SELECT agent_state, input_text, output_text, input_tokens,
               output_tokens, time_taken_s, sources_json, status, created_at
        FROM messages WHERE session_id = ? ORDER BY id
        """,
        (session_id,),
    ).fetchall()
    messages = []
    for row in rows:
        messages.append(
            {
                "agent_state": row["agent_state"],
                "input": row["input_text"],
                "output": row["output_text"],
                "input_tokens": row["input_tokens"],
                "output_tokens": row["output_tokens"],
                "time_taken_s": row["time_taken_s"],
                "sources": json.loads(row["sources_json"] or "[]"),
                "status": row["status"],
                "created_at": row["created_at"],
            }
        )
    return messages


def get_history(session_id: str | uuid.UUID) -> list[dict[str, Any]] | None:
    normalized = _normalize_session_id(session_id)
    with _connect() as connection:
        exists = connection.execute(
            "SELECT 1 FROM sessions WHERE id = ?", (normalized,)
        ).fetchone()
        if not exists:
            return None
        return _get_messages(connection, normalized)


def append_message(
    session_id: str | uuid.UUID,
    agent_state: str,
    input_text: str,
    output_text: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    time_taken_s: float | None = None,
    sources: list[dict] | None = None,
    status: str = "complete",
) -> None:
    normalized = _normalize_session_id(session_id)
    now = _utc_now()
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO messages(
                session_id, agent_state, input_text, output_text,
                input_tokens, output_tokens, time_taken_s,
                sources_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                normalized,
                agent_state,
                input_text,
                output_text,
                input_tokens,
                output_tokens,
                time_taken_s,
                json.dumps(sources or [], ensure_ascii=False),
                status,
                now,
            ),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"Session not found: {normalized}")
        connection.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, normalized)
        )


def rename_session(session_id: str | uuid.UUID, new_name: str) -> bool:
    normalized = _normalize_session_id(session_id)
    clean_name = new_name.strip()[: config.MAX_SESSION_NAME_CHARS]
    if not clean_name:
        raise ValueError("Session name must not be empty")
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE sessions SET name = ?, updated_at = ? WHERE id = ?",
            (clean_name, _utc_now(), normalized),
        )
        updated = cursor.rowcount == 1
    return updated


def delete_session(session_id: str | uuid.UUID) -> bool:
    normalized = _normalize_session_id(session_id)
    with _connect() as connection:
        cursor = connection.execute("DELETE FROM sessions WHERE id = ?", (normalized,))
        deleted = cursor.rowcount == 1
    return deleted


def auto_name_from_message(input_text: str) -> str:
    cleaned = " ".join(input_text.split())
    limit = min(40, config.MAX_SESSION_NAME_CHARS)
    if len(cleaned) > limit:
        return cleaned[: max(1, limit - 3)] + "..."
    return cleaned or "New Chat"


_initialize()
