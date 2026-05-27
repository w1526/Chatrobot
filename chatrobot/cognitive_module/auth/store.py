"""SQLite-backed account and session storage."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class UserAlreadyExists(ValueError):
    pass


class AuthStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    username_normalized TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_login_at TEXT
                );

                CREATE TABLE IF NOT EXISTS auth_sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()

    def create_user(self, username: str, password_hash: str, display_name: str = "") -> dict[str, Any]:
        normalized = normalize_username(username)
        now = utc_now_iso()
        user_id = f"user_{uuid4().hex}"
        clean_display = str(display_name or username).strip() or username
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, username, username_normalized, password_hash, display_name,
                        status, created_at, updated_at, last_login_at
                    ) VALUES (?, ?, ?, ?, ?, 'active', ?, ?, NULL)
                    """,
                    (user_id, str(username).strip(), normalized, password_hash, clean_display, now, now),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise UserAlreadyExists("username_already_exists") from exc
        return self.get_user(user_id) or {}

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (str(user_id),)).fetchone()
        return row_to_dict(row)

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        normalized = normalize_username(username)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username_normalized = ?", (normalized,)).fetchone()
        return row_to_dict(row)

    def list_users(self, limit: int = 500) -> list[dict[str, Any]]:
        clean_limit = max(1, min(int(limit or 500), 1000))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM users
                ORDER BY
                    CASE WHEN last_login_at IS NULL THEN 1 ELSE 0 END,
                    last_login_at DESC,
                    created_at DESC
                LIMIT ?
                """,
                (clean_limit,),
            ).fetchall()
        return [row_to_dict(row) or {} for row in rows]

    def mark_login(self, user_id: str) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE users SET last_login_at = ?, updated_at = ? WHERE id = ?", (now, now, str(user_id)))
            conn.commit()

    def create_session(self, user_id: str, token_hash_value: str, expires_at: str) -> str:
        session_id = f"sess_{uuid4().hex}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO auth_sessions (id, user_id, token_hash, created_at, expires_at, revoked_at)
                VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (session_id, str(user_id), token_hash_value, utc_now_iso(), expires_at),
            )
            conn.commit()
        return session_id

    def get_active_session(self, token_hash_value: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, u.status AS user_status
                FROM auth_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.revoked_at IS NULL
                """,
                (token_hash_value,),
            ).fetchone()
        data = row_to_dict(row)
        if not data or data.get("user_status") != "active":
            return None
        return data

    def revoke_session(self, token_hash_value: str) -> bool:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE auth_sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                (now, token_hash_value),
            )
            conn.commit()
        return cur.rowcount > 0


def normalize_username(username: str) -> str:
    cleaned = str(username or "").strip()
    if not cleaned:
        raise ValueError("username_required")
    if len(cleaned) > 64:
        raise ValueError("username_too_long")
    return cleaned.casefold()


def row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}
