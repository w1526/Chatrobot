"""Persistent conversation records for chat history queries."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONVERSATION_DB_PATH = PROJECT_ROOT / "runtime" / "conversations.db"
FALLBACK_CONVERSATION_DB_PATH = Path("/tmp/chatrobot/conversations.db")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_text(payload: Any) -> str:
    if payload is None:
        return ""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _parse_json_text(value: Any) -> Any:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def normalize_history_time_bound(value: Any, *, end_of_day: bool = False) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        suffix = "23:59:59" if end_of_day else "00:00:00"
        raw = f"{raw}T{suffix}Z"
    normalized = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        raise ValueError("invalid_time")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


class ConversationStore:
    def __init__(self, db_path: str | os.PathLike[str] | None = None) -> None:
        configured = str(db_path or os.getenv("CHATROBOT_CONVERSATION_DB_PATH", "")).strip()
        self.db_path = Path(configured) if configured else DEFAULT_CONVERSATION_DB_PATH
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        last_error: Exception | None = None
        for candidate in (self.db_path, FALLBACK_CONVERSATION_DB_PATH):
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(candidate), timeout=30, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA foreign_keys=ON")
                self.db_path = candidate
                return conn
            except Exception as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise RuntimeError("unable_to_open_conversation_store")

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversation_records (
                    record_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    role_id TEXT NOT NULL DEFAULT '',
                    persona_id TEXT NOT NULL DEFAULT '',
                    user_text TEXT NOT NULL DEFAULT '',
                    assistant_text TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversation_person_created
                    ON conversation_records(person_id, created_at);
                """
            )
            conn.commit()

    def create_record(
        self,
        *,
        person_id: str,
        user_text: str,
        assistant_text: str,
        source: str = "",
        role_id: str = "",
        persona_id: str = "",
        metadata: Any = None,
        created_at: str = "",
        record_id: str = "",
    ) -> dict[str, Any]:
        now = normalize_history_time_bound(created_at) if created_at else _utc_now_iso()
        rid = str(record_id or f"conv_{uuid4().hex}").strip()
        record = {
            "record_id": rid,
            "person_id": str(person_id or "").strip(),
            "source": str(source or "").strip(),
            "role_id": str(role_id or "").strip(),
            "persona_id": str(persona_id or "").strip(),
            "user_text": str(user_text or ""),
            "assistant_text": str(assistant_text or ""),
            "metadata_json": _json_text(metadata),
            "created_at": now,
        }
        if not record["person_id"]:
            raise ValueError("person_id_required")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_records (
                    record_id, person_id, source, role_id, persona_id,
                    user_text, assistant_text, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["record_id"],
                    record["person_id"],
                    record["source"],
                    record["role_id"],
                    record["persona_id"],
                    record["user_text"],
                    record["assistant_text"],
                    record["metadata_json"],
                    record["created_at"],
                ),
            )
            conn.commit()
        return self.get_record(rid) or {}

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversation_records WHERE record_id = ?",
                (str(record_id or "").strip(),),
            ).fetchone()
        data = _row_to_dict(row)
        if not data:
            return None
        data["metadata"] = _parse_json_text(data.get("metadata_json")) or {}
        data.pop("metadata_json", None)
        return data

    def list_records(
        self,
        *,
        person_id: str,
        start_time: str = "",
        end_time: str = "",
        limit: int = 100,
        offset: int = 0,
        order: str = "desc",
    ) -> list[dict[str, Any]]:
        owner = str(person_id or "").strip()
        if not owner:
            raise ValueError("person_id_required")
        capped_limit = min(max(int(limit or 100), 1), 500)
        safe_offset = max(int(offset or 0), 0)
        sort = "ASC" if str(order or "").lower() == "asc" else "DESC"
        clauses = ["person_id = ?"]
        params: list[Any] = [owner]
        if start_time:
            clauses.append("created_at >= ?")
            params.append(normalize_history_time_bound(start_time))
        if end_time:
            clauses.append("created_at <= ?")
            params.append(normalize_history_time_bound(end_time, end_of_day=True))
        params.extend([capped_limit, safe_offset])
        query = f"""
            SELECT * FROM conversation_records
            WHERE {' AND '.join(clauses)}
            ORDER BY created_at {sort}, record_id {sort}
            LIMIT ? OFFSET ?
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        records: list[dict[str, Any]] = []
        for row in rows:
            data = _row_to_dict(row) or {}
            data["metadata"] = _parse_json_text(data.get("metadata_json")) or {}
            data.pop("metadata_json", None)
            records.append(data)
        return records


_DEFAULT_STORE: Optional[ConversationStore] = None


def get_conversation_store() -> ConversationStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = ConversationStore()
    return _DEFAULT_STORE
