"""Persistent resource and task records for engineering hardening."""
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
DEFAULT_ENGINEERING_DB_PATH = PROJECT_ROOT / "runtime" / "engineering.db"
FALLBACK_ENGINEERING_DB_PATH = Path("/tmp/chatrobot/engineering.db")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_text(payload: Any) -> str:
    if payload is None:
        return ""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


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


class EngineeringStore:
    def __init__(self, db_path: str | os.PathLike[str] | None = None) -> None:
        configured = str(db_path or os.getenv("CHATROBOT_ENGINEERING_DB_PATH", "")).strip()
        self.db_path = Path(configured) if configured else DEFAULT_ENGINEERING_DB_PATH
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        last_error: Exception | None = None
        for candidate in (self.db_path, FALLBACK_ENGINEERING_DB_PATH):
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
        raise RuntimeError("unable_to_open_engineering_store")

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS resource_records (
                    resource_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT '',
                    storage_kind TEXT NOT NULL,
                    storage_value TEXT NOT NULL DEFAULT '',
                    payload_json TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS task_records (
                    task_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    error_message TEXT NOT NULL DEFAULT '',
                    output_resource_id TEXT NOT NULL DEFAULT '',
                    remote_task_id TEXT NOT NULL DEFAULT '',
                    remote_poll_url TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT ''
                );
                """
            )
            conn.commit()

    def create_resource(
        self,
        *,
        owner_user_id: str,
        session_id: str,
        resource_type: str,
        storage_kind: str,
        storage_value: str = "",
        content_type: str = "",
        payload: Any = None,
        metadata: Any = None,
        resource_id: str = "",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        rid = str(resource_id or f"res_{uuid4().hex}").strip()
        record = {
            "resource_id": rid,
            "owner_user_id": str(owner_user_id or "").strip(),
            "session_id": str(session_id or owner_user_id or "").strip(),
            "resource_type": str(resource_type or "").strip(),
            "content_type": str(content_type or "").strip(),
            "storage_kind": str(storage_kind or "").strip(),
            "storage_value": str(storage_value or "").strip(),
            "payload_json": _json_text(payload),
            "metadata_json": _json_text(metadata),
            "created_at": now,
            "updated_at": now,
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resource_records (
                    resource_id, owner_user_id, session_id, resource_type, content_type,
                    storage_kind, storage_value, payload_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["resource_id"],
                    record["owner_user_id"],
                    record["session_id"],
                    record["resource_type"],
                    record["content_type"],
                    record["storage_kind"],
                    record["storage_value"],
                    record["payload_json"],
                    record["metadata_json"],
                    record["created_at"],
                    record["updated_at"],
                ),
            )
            conn.commit()
        return self.get_resource(rid) or {}

    def update_resource(self, resource_id: str, **updates: Any) -> dict[str, Any] | None:
        clean_updates: dict[str, Any] = {}
        for key in ("content_type", "storage_kind", "storage_value"):
            if key in updates:
                clean_updates[key] = str(updates.get(key) or "")
        if "payload" in updates:
            clean_updates["payload_json"] = _json_text(updates.get("payload"))
        if "metadata" in updates:
            clean_updates["metadata_json"] = _json_text(updates.get("metadata"))
        if not clean_updates:
            return self.get_resource(resource_id)
        clean_updates["updated_at"] = _utc_now_iso()
        assignments = ", ".join(f"{key} = ?" for key in clean_updates)
        params = list(clean_updates.values()) + [str(resource_id or "").strip()]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE resource_records SET {assignments} WHERE resource_id = ?", params)
            conn.commit()
        return self.get_resource(resource_id)

    def get_resource(self, resource_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM resource_records WHERE resource_id = ?", (str(resource_id or "").strip(),)).fetchone()
        data = _row_to_dict(row)
        if not data:
            return None
        data["payload"] = _parse_json_text(data.get("payload_json"))
        data["metadata"] = _parse_json_text(data.get("metadata_json"))
        return data

    def create_task(
        self,
        *,
        user_id: str,
        session_id: str,
        task_type: str,
        status: str = "queued",
        error_message: str = "",
        output_resource_id: str = "",
        remote_task_id: str = "",
        remote_poll_url: str = "",
        metadata: Any = None,
        task_id: str = "",
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        tid = str(task_id or f"task_{uuid4().hex}").strip()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO task_records (
                    task_id, user_id, session_id, task_type, status, created_at, updated_at,
                    error_message, output_resource_id, remote_task_id, remote_poll_url, metadata_json
                ) VALUES (
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    COALESCE((SELECT created_at FROM task_records WHERE task_id = ?), ?),
                    ?,
                    ?,
                    ?,
                    ?,
                    ?,
                    ?
                )
                """,
                (
                    tid,
                    str(user_id or "").strip(),
                    str(session_id or user_id or "").strip(),
                    str(task_type or "").strip(),
                    str(status or "queued").strip(),
                    tid,
                    now,
                    now,
                    str(error_message or ""),
                    str(output_resource_id or ""),
                    str(remote_task_id or ""),
                    str(remote_poll_url or ""),
                    _json_text(metadata),
                ),
            )
            conn.commit()
        return self.get_task(tid) or {}

    def update_task(self, task_id: str, **updates: Any) -> dict[str, Any] | None:
        clean_updates: dict[str, Any] = {}
        for key in ("status", "error_message", "output_resource_id", "remote_task_id", "remote_poll_url"):
            if key in updates:
                clean_updates[key] = str(updates.get(key) or "")
        if "metadata" in updates:
            clean_updates["metadata_json"] = _json_text(updates.get("metadata"))
        if not clean_updates:
            return self.get_task(task_id)
        clean_updates["updated_at"] = _utc_now_iso()
        assignments = ", ".join(f"{key} = ?" for key in clean_updates)
        params = list(clean_updates.values()) + [str(task_id or "").strip()]
        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE task_records SET {assignments} WHERE task_id = ?", params)
            conn.commit()
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM task_records WHERE task_id = ?", (str(task_id or "").strip(),)).fetchone()
        data = _row_to_dict(row)
        if not data:
            return None
        data["metadata"] = _parse_json_text(data.get("metadata_json"))
        return data


_DEFAULT_STORE: Optional[EngineeringStore] = None


def get_engineering_store() -> EngineeringStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = EngineeringStore()
    return _DEFAULT_STORE
