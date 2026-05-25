"""SQLite persistence for the MCP Reminder Tool MVP.

This module is intentionally independent from the LangGraph/ReACT runtime.
It provides the stage-1 CRUD surface only: create, query, cancel, complete,
and get reminders with user_id isolation.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional
from uuid import uuid4

try:
    from .reminder_models import (
        Reminder,
        ensure_valid_priority,
        ensure_valid_status,
        normalize_datetime_value,
    )
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_models import (
        Reminder,
        ensure_valid_priority,
        ensure_valid_status,
        normalize_datetime_value,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REMINDER_DB_PATH = PROJECT_ROOT / "runtime" / "reminders.db"


def _default_db_path() -> Path:
    configured = os.getenv("CHATROBOT_REMINDER_DB_PATH", "").strip()
    return Path(configured) if configured else DEFAULT_REMINDER_DB_PATH


def _utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _row_to_reminder(row: sqlite3.Row | None) -> Optional[Reminder]:
    if row is None:
        return None
    return Reminder.from_row(row)


class ReminderStore:
    """Small SQLite-backed repository for reminder records."""

    def __init__(self, db_path: str | os.PathLike[str] | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else _default_db_path()
        self._lock = threading.RLock()
        self._initialize()

    def create_reminder(
        self,
        user_id: str,
        title: str,
        content: str,
        raw_user_input: str,
        remind_at: datetime | str,
        timezone: str = "Asia/Shanghai",
        priority: str = "normal",
        confirm_required: bool = False,
        source: str = "text",
    ) -> Reminder:
        resolved_user_id = self._require_text(user_id, "user_id")
        resolved_content = self._require_text(content, "content")
        resolved_title = str(title or "").strip() or resolved_content
        remind_at_text = normalize_datetime_value(remind_at)
        priority_text = ensure_valid_priority(priority or "normal")
        now = _utc_now_iso()
        reminder_id = f"reminder_{uuid4().hex}"

        with self._locked_connection() as conn:
            conn.execute(
                """
                INSERT INTO reminders (
                    id, user_id, title, content, raw_user_input, remind_at, timezone,
                    priority, status, created_at, updated_at, last_triggered_at,
                    completed_at, startup_notified_at, source, confirm_required
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, NULL, NULL, NULL, ?, ?)
                """,
                (
                    reminder_id,
                    resolved_user_id,
                    resolved_title,
                    resolved_content,
                    str(raw_user_input or ""),
                    remind_at_text,
                    str(timezone or "Asia/Shanghai"),
                    priority_text,
                    now,
                    now,
                    str(source or "text"),
                    1 if confirm_required else 0,
                ),
            )
            conn.commit()

        created = self.get_reminder(resolved_user_id, reminder_id)
        if created is None:  # pragma: no cover - defensive guard for unexpected SQLite failures
            raise RuntimeError("created reminder could not be read back")
        return created

    def query_reminders(
        self,
        user_id: str,
        status: str | Iterable[str] | None = None,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
    ) -> list[Reminder]:
        resolved_user_id = self._require_text(user_id, "user_id")
        clauses = ["user_id = ?"]
        params: list[object] = [resolved_user_id]

        if status is not None:
            statuses = [status] if isinstance(status, str) else list(status)
            statuses = [ensure_valid_status(str(item)) for item in statuses]
            if statuses:
                placeholders = ", ".join("?" for _ in statuses)
                clauses.append(f"status IN ({placeholders})")
                params.extend(statuses)

        if start_time is not None:
            clauses.append("remind_at >= ?")
            params.append(normalize_datetime_value(start_time))
        if end_time is not None:
            clauses.append("remind_at <= ?")
            params.append(normalize_datetime_value(end_time))

        sql = (
            "SELECT * FROM reminders WHERE "
            + " AND ".join(clauses)
            + " ORDER BY remind_at ASC, created_at ASC"
        )
        with self._locked_connection() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Reminder.from_row(row) for row in rows]

    def get_reminder(self, user_id: str, reminder_id: str) -> Optional[Reminder]:
        resolved_user_id = self._require_text(user_id, "user_id")
        resolved_id = self._require_text(reminder_id, "reminder_id")
        with self._locked_connection() as conn:
            row = conn.execute(
                "SELECT * FROM reminders WHERE user_id = ? AND id = ?",
                (resolved_user_id, resolved_id),
            ).fetchone()
        return _row_to_reminder(row)

    def cancel_reminder(self, user_id: str, reminder_id: str) -> Optional[Reminder]:
        return self._set_status(user_id, reminder_id, "cancelled", completed_at=None)

    def complete_reminder(self, user_id: str, reminder_id: str) -> Optional[Reminder]:
        return self._set_status(user_id, reminder_id, "done", completed_at=_utc_now_iso())

    def mark_reminder_triggered(
        self,
        user_id: str,
        reminder_id: str,
        triggered_at: datetime | str,
        *,
        startup_notified_at: datetime | str | None = None,
    ) -> Optional[Reminder]:
        updates = {
            "status": "triggered",
            "last_triggered_at": normalize_datetime_value(triggered_at),
        }
        if startup_notified_at is not None:
            updates["startup_notified_at"] = normalize_datetime_value(startup_notified_at)
        return self.update_reminder_fields(user_id, reminder_id, updates)

    def update_reminder_fields(
        self,
        user_id: str,
        reminder_id: str,
        updates: dict[str, object],
    ) -> Optional[Reminder]:
        resolved_user_id = self._require_text(user_id, "user_id")
        resolved_id = self._require_text(reminder_id, "reminder_id")
        allowed = {"status", "last_triggered_at", "completed_at", "startup_notified_at"}
        cleaned: dict[str, object] = {}
        for key, value in dict(updates or {}).items():
            if key not in allowed:
                raise ValueError(f"unsupported reminder update field: {key}")
            if key == "status":
                cleaned[key] = ensure_valid_status(str(value))
            elif value is None:
                cleaned[key] = None
            else:
                cleaned[key] = normalize_datetime_value(value) if isinstance(value, datetime) else str(value)
        if not cleaned:
            return self.get_reminder(resolved_user_id, resolved_id)

        cleaned["updated_at"] = _utc_now_iso()
        assignments = ", ".join(f"{key} = ?" for key in cleaned)
        params = list(cleaned.values()) + [resolved_user_id, resolved_id]
        with self._locked_connection() as conn:
            conn.execute(
                f"UPDATE reminders SET {assignments} WHERE user_id = ? AND id = ?",
                params,
            )
            conn.commit()
        return self.get_reminder(resolved_user_id, resolved_id)

    def _set_status(
        self,
        user_id: str,
        reminder_id: str,
        status: str,
        completed_at: Optional[str],
    ) -> Optional[Reminder]:
        resolved_user_id = self._require_text(user_id, "user_id")
        resolved_id = self._require_text(reminder_id, "reminder_id")
        status_text = ensure_valid_status(status)
        now = _utc_now_iso()
        with self._locked_connection() as conn:
            if completed_at is None:
                conn.execute(
                    "UPDATE reminders SET status = ?, updated_at = ? WHERE user_id = ? AND id = ?",
                    (status_text, now, resolved_user_id, resolved_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE reminders
                    SET status = ?, updated_at = ?, completed_at = ?
                    WHERE user_id = ? AND id = ?
                    """,
                    (status_text, now, completed_at, resolved_user_id, resolved_id),
                )
            conn.commit()
        return self.get_reminder(resolved_user_id, resolved_id)

    def _initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                self._create_schema(conn)
                conn.commit()
        except sqlite3.DatabaseError:
            self._quarantine_corrupt_db()
            with self._connect() as conn:
                self._create_schema(conn)
                conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _locked_connection(self):
        store = self

        class _ConnectionContext:
            def __enter__(self):
                store._lock.acquire()
                self.conn = store._connect()
                return self.conn

            def __exit__(self, exc_type, exc, tb):
                try:
                    self.conn.close()
                finally:
                    store._lock.release()
                return False

        return _ConnectionContext()

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                raw_user_input TEXT NOT NULL DEFAULT '',
                remind_at TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT 'Asia/Shanghai',
                priority TEXT NOT NULL DEFAULT 'normal',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_triggered_at TEXT,
                completed_at TEXT,
                startup_notified_at TEXT,
                source TEXT NOT NULL DEFAULT 'text',
                confirm_required INTEGER NOT NULL DEFAULT 0,
                CHECK (status IN ('pending', 'triggered', 'done', 'cancelled')),
                CHECK (priority IN ('low', 'normal', 'high'))
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reminders_user_status ON reminders(user_id, status)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reminders_user_time ON reminders(user_id, remind_at)")

    def _quarantine_corrupt_db(self) -> None:
        if not self.db_path.exists():
            return
        suffix = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        quarantine_path = self.db_path.with_suffix(self.db_path.suffix + f".corrupt.{suffix}")
        try:
            shutil.move(str(self.db_path), str(quarantine_path))
        except OSError:
            self.db_path.unlink(missing_ok=True)

    @staticmethod
    def _require_text(value: str, field_name: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"{field_name} is required")
        return text


_DEFAULT_STORE: Optional[ReminderStore] = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_default_store() -> ReminderStore:
    global _DEFAULT_STORE
    with _DEFAULT_STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = ReminderStore()
        return _DEFAULT_STORE


def create_reminder(
    user_id: str,
    title: str,
    content: str,
    raw_user_input: str,
    remind_at: datetime | str,
    timezone: str = "Asia/Shanghai",
    priority: str = "normal",
    confirm_required: bool = False,
    source: str = "text",
) -> Reminder:
    return get_default_store().create_reminder(
        user_id,
        title,
        content,
        raw_user_input,
        remind_at,
        timezone=timezone,
        priority=priority,
        confirm_required=confirm_required,
        source=source,
    )


def query_reminders(
    user_id: str,
    status: str | Iterable[str] | None = None,
    start_time: datetime | str | None = None,
    end_time: datetime | str | None = None,
) -> list[Reminder]:
    return get_default_store().query_reminders(user_id, status=status, start_time=start_time, end_time=end_time)


def cancel_reminder(user_id: str, reminder_id: str) -> Optional[Reminder]:
    return get_default_store().cancel_reminder(user_id, reminder_id)


def complete_reminder(user_id: str, reminder_id: str) -> Optional[Reminder]:
    return get_default_store().complete_reminder(user_id, reminder_id)


def get_reminder(user_id: str, reminder_id: str) -> Optional[Reminder]:
    return get_default_store().get_reminder(user_id, reminder_id)


def mark_reminder_triggered(
    user_id: str,
    reminder_id: str,
    triggered_at: datetime | str,
    *,
    startup_notified_at: datetime | str | None = None,
) -> Optional[Reminder]:
    return get_default_store().mark_reminder_triggered(
        user_id,
        reminder_id,
        triggered_at,
        startup_notified_at=startup_notified_at,
    )


def update_reminder_fields(
    user_id: str,
    reminder_id: str,
    updates: dict[str, object],
) -> Optional[Reminder]:
    return get_default_store().update_reminder_fields(user_id, reminder_id, updates)
