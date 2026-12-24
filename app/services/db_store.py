"""
app/services/db_store.py — Shared SQLite connection and idempotent schema helper.

Ensures the Owen taxonomy, annotation, verification audit, and label-based RAG
tables exist in APP_DB_PATH without disturbing existing Go tables (users,
sessions, submissions).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app import config as app_config

_SCHEMA_LOCK = threading.Lock()
_ENSURED_SCHEMA_PATHS: set[str] = set()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS taxonomy_versions (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL DEFAULT 'system',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS error_labels (
    label_id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_vi TEXT NOT NULL,
    group_name TEXT NOT NULL,
    description TEXT NOT NULL,
    detection_criteria TEXT NOT NULL,
    bad_example TEXT NOT NULL,
    good_example TEXT NOT NULL,
    common_causes TEXT NOT NULL,
    fix_guide TEXT NOT NULL,
    rag_topics TEXT NOT NULL DEFAULT '[]',
    is_active INTEGER NOT NULL DEFAULT 1,
    taxonomy_version TEXT NOT NULL DEFAULT 'v1.0.0',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS owen_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id TEXT NOT NULL UNIQUE,
    problem_id TEXT NOT NULL DEFAULT '',
    original_verdict TEXT NOT NULL DEFAULT '',
    source_code TEXT NOT NULL,
    compiler_diagnostics TEXT NOT NULL DEFAULT '',
    classification_status TEXT NOT NULL,
    raw_owen_json TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    insufficient_evidence INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
    verified_labels_json TEXT NOT NULL DEFAULT '[]',
    verified_by TEXT DEFAULT NULL,
    verified_at DATETIME DEFAULT NULL,
    review_notes TEXT NOT NULL DEFAULT '',
    taxonomy_version TEXT NOT NULL DEFAULT 'v1.0.0',
    model_name TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_owen_annotations_status ON owen_annotations(verification_status);
CREATE INDEX IF NOT EXISTS idx_owen_annotations_problem ON owen_annotations(problem_id);

CREATE TABLE IF NOT EXISTS annotation_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    previous_status TEXT NOT NULL DEFAULT '',
    new_status TEXT NOT NULL DEFAULT '',
    previous_labels_json TEXT NOT NULL DEFAULT '[]',
    new_labels_json TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_audit_submission ON annotation_audit_logs(submission_id);

CREATE TABLE IF NOT EXISTS rag_documents (
    document_id TEXT PRIMARY KEY,
    label_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    uploaded_by TEXT NOT NULL,
    uploaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    document_version INTEGER NOT NULL DEFAULT 1,
    indexing_status TEXT NOT NULL DEFAULT 'indexed',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (label_id) REFERENCES error_labels(label_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rag_docs_label ON rag_documents(label_id);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    label_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (document_id) REFERENCES rag_documents(document_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_label ON rag_chunks(label_id);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(document_id);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or app_config.APP_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def ensure_schema(db_path: Path | None = None) -> None:
    """Create Owen/RAG tables idempotently and ensure users.role exists if users table exists."""
    resolved = str((db_path or app_config.APP_DB_PATH).resolve())
    with _SCHEMA_LOCK:
        if resolved in _ENSURED_SCHEMA_PATHS:
            return
        with db_session(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            # Ensure users.role column exists if the Go users table is already initialized
            has_users = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
            ).fetchone()
            if has_users:
                cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(users)").fetchall()
                }
                if "role" not in cols:
                    conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
        _ENSURED_SCHEMA_PATHS.add(resolved)


def resolve_user_from_session_token(
    raw_token: str,
    db_path: Path | None = None,
) -> dict[str, object] | None:
    """
    Validate a Go-issued session cookie token against the SQLite sessions/users tables.
    Returns {id, username, role} or None if invalid/expired.
    """
    if not raw_token or not raw_token.strip():
        return None
    raw_clean = raw_token.strip()
    pepper = os.getenv("SESSION_TOKEN_PEPPER", "").strip()
    if pepper:
        token_hash = hmac.new(
            pepper.encode("utf-8"),
            raw_clean.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
    else:
        token_hash = hashlib.sha256(raw_clean.encode("utf-8")).hexdigest()
    with db_session(db_path) as conn:
        has_sessions = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions'"
        ).fetchone()
        if not has_sessions:
            return None
        row = conn.execute(
            """
            SELECT u.id, u.username, COALESCE(u.role, 'user') AS role, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if not row:
            return None
        expires_raw = str(row["expires_at"])
        try:
            expires_dt = datetime.fromisoformat(expires_raw.replace("Z", "+00:00"))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
            if expires_dt <= datetime.now(timezone.utc):
                return None
        except ValueError:
            pass
        return {
            "id": row["id"],
            "username": row["username"],
            "role": str(row["role"] or "user").lower(),
        }
