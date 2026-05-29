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

                CREATE TABLE IF NOT EXISTS access_grants (
                    id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL,
                    grantee_user_id TEXT NOT NULL,
                    resource_scope TEXT NOT NULL,
                    permission TEXT NOT NULL DEFAULT 'read',
                    status TEXT NOT NULL DEFAULT 'active',
                    note TEXT NOT NULL DEFAULT '',
                    expires_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(owner_user_id, grantee_user_id, resource_scope, permission),
                    FOREIGN KEY(owner_user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(grantee_user_id) REFERENCES users(id) ON DELETE CASCADE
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

    def list_users_by_ids(self, user_ids: list[str]) -> list[dict[str, Any]]:
        clean_ids = [str(item).strip() for item in user_ids if str(item).strip()]
        if not clean_ids:
            return []
        placeholders = ", ".join("?" for _ in clean_ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM users WHERE id IN ({placeholders}) ORDER BY created_at DESC",
                clean_ids,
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

    def upsert_access_grant(
        self,
        owner_user_id: str,
        grantee_user_id: str,
        resource_scope: str,
        permission: str = "read",
        *,
        status: str = "active",
        note: str = "",
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        owner_id = str(owner_user_id or "").strip()
        grantee_id = str(grantee_user_id or "").strip()
        scope = str(resource_scope or "").strip()
        permission_value = str(permission or "read").strip() or "read"
        status_value = str(status or "active").strip() or "active"
        if not owner_id:
            raise ValueError("owner_user_id_required")
        if not grantee_id:
            raise ValueError("grantee_user_id_required")
        if not scope:
            raise ValueError("resource_scope_required")
        grant_id = f"grant_{uuid4().hex}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id
                FROM access_grants
                WHERE owner_user_id = ? AND grantee_user_id = ? AND resource_scope = ? AND permission = ?
                """,
                (owner_id, grantee_id, scope, permission_value),
            ).fetchone()
            if existing:
                grant_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE access_grants
                    SET status = ?, note = ?, expires_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (status_value, str(note or ""), expires_at, now, grant_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO access_grants (
                        id, owner_user_id, grantee_user_id, resource_scope, permission,
                        status, note, expires_at, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        grant_id,
                        owner_id,
                        grantee_id,
                        scope,
                        permission_value,
                        status_value,
                        str(note or ""),
                        expires_at,
                        now,
                        now,
                    ),
                )
            conn.commit()
        return self.get_access_grant(grant_id) or {}

    def get_access_grant(self, grant_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM access_grants WHERE id = ?", (str(grant_id or "").strip(),)).fetchone()
        return row_to_dict(row)

    def list_access_grants_for_grantee(self, grantee_user_id: str, limit: int = 500) -> list[dict[str, Any]]:
        grantee_id = str(grantee_user_id or "").strip()
        clean_limit = max(1, min(int(limit or 500), 1000))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM access_grants
                WHERE grantee_user_id = ? AND status = 'active'
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (grantee_id, clean_limit),
            ).fetchall()
        return [row_to_dict(row) or {} for row in rows]

    def list_access_grants_for_owner(self, owner_user_id: str, limit: int = 500) -> list[dict[str, Any]]:
        owner_id = str(owner_user_id or "").strip()
        clean_limit = max(1, min(int(limit or 500), 1000))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM access_grants
                WHERE owner_user_id = ?
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (owner_id, clean_limit),
            ).fetchall()
        return [row_to_dict(row) or {} for row in rows]

    def has_access_grant(
        self,
        owner_user_id: str,
        grantee_user_id: str,
        resource_scope: str,
        permission: str = "read",
    ) -> bool:
        owner_id = str(owner_user_id or "").strip()
        grantee_id = str(grantee_user_id or "").strip()
        scope = str(resource_scope or "").strip()
        permission_value = str(permission or "read").strip() or "read"
        if not owner_id or not grantee_id or not scope:
            return False
        if owner_id == grantee_id:
            return True
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1
                FROM access_grants
                WHERE owner_user_id = ?
                  AND grantee_user_id = ?
                  AND permission = ?
                  AND status = 'active'
                  AND (resource_scope = ? OR resource_scope = '*')
                  AND (expires_at IS NULL OR expires_at = '' OR expires_at > ?)
                LIMIT 1
                """,
                (owner_id, grantee_id, permission_value, scope, utc_now_iso()),
            ).fetchone()
        return row is not None

    def accessible_owner_ids(self, grantee_user_id: str, resource_scope: str, permission: str = "read") -> list[str]:
        grantee_id = str(grantee_user_id or "").strip()
        scope = str(resource_scope or "").strip()
        permission_value = str(permission or "read").strip() or "read"
        if not grantee_id:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT owner_user_id
                FROM access_grants
                WHERE grantee_user_id = ?
                  AND permission = ?
                  AND status = 'active'
                  AND (resource_scope = ? OR resource_scope = '*')
                  AND (expires_at IS NULL OR expires_at = '' OR expires_at > ?)
                ORDER BY updated_at DESC, created_at DESC
                """,
                (grantee_id, permission_value, scope, utc_now_iso()),
            ).fetchall()
        owner_ids = [str(row["owner_user_id"]) for row in rows if str(row["owner_user_id"] or "").strip()]
        if grantee_id not in owner_ids:
            owner_ids.append(grantee_id)
        return owner_ids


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
