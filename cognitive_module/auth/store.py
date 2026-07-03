"""SQLite-backed account and session storage."""
from __future__ import annotations

import json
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

                CREATE TABLE IF NOT EXISTS device_bindings (
                    device_sn TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    elder_info_json TEXT NOT NULL DEFAULT '{}',
                    digital_human_transport TEXT NOT NULL DEFAULT 'legacy',
                    role_id TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    FOREIGN KEY(person_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS personas (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    gender TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL,
                    self_call TEXT NOT NULL,
                    user_call TEXT NOT NULL,
                    prompt_style TEXT NOT NULL DEFAULT '',
                    voice_id TEXT NOT NULL DEFAULT '',
                    voice_name TEXT NOT NULL DEFAULT '',
                    voice_provider TEXT NOT NULL DEFAULT 'default',
                    voice_config TEXT NOT NULL DEFAULT '{}',
                    avatar_id TEXT NOT NULL DEFAULT '',
                    avatar_name TEXT NOT NULL DEFAULT '',
                    avatar_provider TEXT NOT NULL DEFAULT 'default',
                    avatar_config TEXT NOT NULL DEFAULT '{}',
                    avatar_preview_url TEXT NOT NULL DEFAULT '',
                    is_default INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_personas_user_id ON personas(user_id);
                CREATE INDEX IF NOT EXISTS idx_personas_user_default ON personas(user_id, is_default, is_active);

                CREATE TABLE IF NOT EXISTS voice_assets (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    voice_name TEXT NOT NULL DEFAULT '',
                    voice_provider TEXT NOT NULL DEFAULT 'default',
                    source_audio_path TEXT NOT NULL,
                    source_filename TEXT NOT NULL DEFAULT '',
                    source_content_type TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    generated_voice_path TEXT NOT NULL DEFAULT '',
                    voice_config TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    error_message TEXT NOT NULL DEFAULT '',
                    consent_confirmed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(persona_id) REFERENCES personas(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_voice_assets_owner ON voice_assets(user_id, persona_id, status, updated_at);

                CREATE TABLE IF NOT EXISTS avatar_assets (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    avatar_name TEXT NOT NULL DEFAULT '',
                    avatar_provider TEXT NOT NULL DEFAULT 'default',
                    source_image_path TEXT NOT NULL,
                    source_filename TEXT NOT NULL DEFAULT '',
                    source_content_type TEXT NOT NULL DEFAULT '',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    generated_avatar_path TEXT NOT NULL DEFAULT '',
                    avatar_config TEXT NOT NULL DEFAULT '{}',
                    avatar_preview_url TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    error_message TEXT NOT NULL DEFAULT '',
                    consent_confirmed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY(persona_id) REFERENCES personas(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_avatar_assets_owner ON avatar_assets(user_id, persona_id, status, updated_at);
                """
            )
            self._ensure_persona_schema_locked(conn)
            conn.commit()

    def _ensure_persona_schema_locked(self, conn: sqlite3.Connection) -> None:
        rows = conn.execute("PRAGMA table_info(personas)").fetchall()
        column_names = {str(row["name"]) for row in rows}
        required_columns = {
            "voice_id": "ALTER TABLE personas ADD COLUMN voice_id TEXT NOT NULL DEFAULT ''",
            "gender": "ALTER TABLE personas ADD COLUMN gender TEXT NOT NULL DEFAULT ''",
            "voice_name": "ALTER TABLE personas ADD COLUMN voice_name TEXT NOT NULL DEFAULT ''",
            "voice_provider": "ALTER TABLE personas ADD COLUMN voice_provider TEXT NOT NULL DEFAULT 'default'",
            "voice_config": "ALTER TABLE personas ADD COLUMN voice_config TEXT NOT NULL DEFAULT '{}'",
            "avatar_id": "ALTER TABLE personas ADD COLUMN avatar_id TEXT NOT NULL DEFAULT ''",
            "avatar_name": "ALTER TABLE personas ADD COLUMN avatar_name TEXT NOT NULL DEFAULT ''",
            "avatar_provider": "ALTER TABLE personas ADD COLUMN avatar_provider TEXT NOT NULL DEFAULT 'default'",
            "avatar_config": "ALTER TABLE personas ADD COLUMN avatar_config TEXT NOT NULL DEFAULT '{}'",
            "avatar_preview_url": "ALTER TABLE personas ADD COLUMN avatar_preview_url TEXT NOT NULL DEFAULT ''",
        }
        for name, ddl in required_columns.items():
            if name not in column_names:
                conn.execute(ddl)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS voice_assets (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                voice_name TEXT NOT NULL DEFAULT '',
                voice_provider TEXT NOT NULL DEFAULT 'default',
                source_audio_path TEXT NOT NULL,
                source_filename TEXT NOT NULL DEFAULT '',
                source_content_type TEXT NOT NULL DEFAULT '',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                generated_voice_path TEXT NOT NULL DEFAULT '',
                voice_config TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                error_message TEXT NOT NULL DEFAULT '',
                consent_confirmed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(persona_id) REFERENCES personas(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS avatar_assets (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                persona_id TEXT NOT NULL,
                avatar_name TEXT NOT NULL DEFAULT '',
                avatar_provider TEXT NOT NULL DEFAULT 'default',
                source_image_path TEXT NOT NULL,
                source_filename TEXT NOT NULL DEFAULT '',
                source_content_type TEXT NOT NULL DEFAULT '',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                generated_avatar_path TEXT NOT NULL DEFAULT '',
                avatar_config TEXT NOT NULL DEFAULT '{}',
                avatar_preview_url TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                error_message TEXT NOT NULL DEFAULT '',
                consent_confirmed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY(persona_id) REFERENCES personas(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_voice_assets_owner ON voice_assets(user_id, persona_id, status, updated_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_avatar_assets_owner ON avatar_assets(user_id, persona_id, status, updated_at)")
        device_binding_rows = conn.execute("PRAGMA table_info(device_bindings)").fetchall()
        device_binding_columns = {str(row["name"]) for row in device_binding_rows}
        if "digital_human_transport" not in device_binding_columns:
            conn.execute("ALTER TABLE device_bindings ADD COLUMN digital_human_transport TEXT NOT NULL DEFAULT 'legacy'")
        if "role_id" not in device_binding_columns:
            conn.execute("ALTER TABLE device_bindings ADD COLUMN role_id TEXT NOT NULL DEFAULT ''")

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

    def upsert_service_session_user(self, session_id: str, display_name: str = "") -> dict[str, Any]:
        clean_session_id = str(session_id or "").strip()
        normalized = clean_session_id.casefold()
        now = utc_now_iso()
        clean_display = str(display_name or clean_session_id).strip() or clean_session_id
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        id, username, username_normalized, password_hash, display_name,
                        status, created_at, updated_at, last_login_at
                    ) VALUES (?, ?, ?, 'service_session', ?, 'active', ?, ?, NULL)
                    ON CONFLICT(id) DO UPDATE SET
                        username = excluded.username,
                        username_normalized = excluded.username_normalized,
                        display_name = excluded.display_name,
                        status = 'active',
                        updated_at = excluded.updated_at
                    """,
                    (clean_session_id, clean_session_id, normalized, clean_display, now, now),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise UserAlreadyExists("session_id_conflicts_with_existing_user") from exc
        return self.get_user(clean_session_id) or {}

    def get_device_binding(self, device_sn: str) -> dict[str, Any] | None:
        clean_device_sn = str(device_sn or "").strip()
        if not clean_device_sn:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM device_bindings WHERE device_sn = ?",
                (clean_device_sn,),
            ).fetchone()
        return row_to_dict(row)

    def upsert_device_binding(
        self,
        device_sn: str,
        person_id: str,
        elder_info: dict[str, Any] | None = None,
        *,
        status: str = "active",
        digital_human_transport: str = "legacy",
        role_id: str = "",
    ) -> dict[str, Any]:
        clean_device_sn = str(device_sn or "").strip()
        clean_person_id = str(person_id or "").strip()
        status_value = str(status or "active").strip() or "active"
        transport_value = str(digital_human_transport or "legacy").strip().lower() or "legacy"
        role_value = str(role_id or "").strip()
        if not clean_device_sn:
            raise ValueError("device_sn_required")
        if not clean_person_id:
            raise ValueError("person_id_required")
        now = utc_now_iso()
        elder_info_json = json.dumps(elder_info or {}, ensure_ascii=False, sort_keys=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO device_bindings (
                    device_sn, person_id, elder_info_json, digital_human_transport, role_id, status,
                    created_at, updated_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(device_sn) DO UPDATE SET
                    person_id = excluded.person_id,
                    elder_info_json = excluded.elder_info_json,
                    digital_human_transport = excluded.digital_human_transport,
                    role_id = excluded.role_id,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    last_seen_at = excluded.last_seen_at
                """,
                (clean_device_sn, clean_person_id, elder_info_json, transport_value, role_value, status_value, now, now, now),
            )
            conn.commit()
        return self.get_device_binding(clean_device_sn) or {}

    def mark_device_binding_seen(self, device_sn: str) -> dict[str, Any] | None:
        clean_device_sn = str(device_sn or "").strip()
        if not clean_device_sn:
            return None
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE device_bindings SET last_seen_at = ? WHERE device_sn = ?",
                (now, clean_device_sn),
            )
            conn.commit()
        return self.get_device_binding(clean_device_sn)

    def update_device_role(self, device_sn: str, person_id: str, role_id: str) -> dict[str, Any] | None:
        clean_device_sn = str(device_sn or "").strip()
        clean_person_id = str(person_id or "").strip()
        clean_role_id = str(role_id or "").strip()
        if not clean_device_sn or not clean_person_id:
            return None
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE device_bindings
                SET role_id = ?, updated_at = ?, last_seen_at = ?
                WHERE device_sn = ? AND person_id = ? AND status = 'active'
                """,
                (clean_role_id, now, now, clean_device_sn, clean_person_id),
            )
            conn.commit()
        return self.get_device_binding(clean_device_sn)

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

    def list_personas(self, user_id: str, *, include_inactive: bool = True, limit: int = 200) -> list[dict[str, Any]]:
        owner_id = str(user_id or "").strip()
        clean_limit = max(1, min(int(limit or 200), 1000))
        if not owner_id:
            return []
        sql = """
            SELECT *
            FROM personas
            WHERE user_id = ?
        """
        params: list[Any] = [owner_id]
        if not include_inactive:
            sql += " AND is_active = 1"
        sql += """
            ORDER BY is_default DESC, is_active DESC, updated_at DESC, created_at DESC
            LIMIT ?
        """
        params.append(clean_limit)
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [row_to_dict(row) or {} for row in rows]

    def get_persona(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        if not owner_id or not pid:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM personas WHERE user_id = ? AND id = ?",
                (owner_id, pid),
            ).fetchone()
        return row_to_dict(row)

    def create_persona(
        self,
        user_id: str,
        *,
        name: str,
        relation_type: str,
        display_name: str,
        self_call: str,
        user_call: str,
        prompt_style: str,
        gender: str = "",
        voice_id: str = "",
        voice_name: str = "",
        voice_provider: str = "default",
        voice_config: dict[str, Any] | None = None,
        avatar_id: str = "",
        avatar_name: str = "",
        avatar_provider: str = "default",
        avatar_config: dict[str, Any] | None = None,
        avatar_preview_url: str = "",
        is_default: bool = False,
        is_active: bool = True,
    ) -> dict[str, Any]:
        owner_id = str(user_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not self.get_user(owner_id):
            raise ValueError("user_not_found")
        now = utc_now_iso()
        persona_id = f"persona_{uuid4().hex}"
        default_value = 1 if is_default and is_active else 0
        active_value = 1 if is_active else 0
        with self._lock, self._connect() as conn:
            active_count = int(
                conn.execute(
                    "SELECT COUNT(1) AS count FROM personas WHERE user_id = ? AND is_active = 1",
                    (owner_id,),
                ).fetchone()["count"]
            )
            if active_count == 0 and active_value == 1:
                default_value = 1
            if default_value:
                conn.execute("UPDATE personas SET is_default = 0, updated_at = ? WHERE user_id = ?", (now, owner_id))
            conn.execute(
                """
                INSERT INTO personas (
                    id, user_id, name, relation_type, gender, display_name, self_call, user_call,
                    prompt_style, voice_id, voice_name, voice_provider, voice_config,
                    avatar_id, avatar_name, avatar_provider, avatar_config, avatar_preview_url,
                    is_default, is_active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    persona_id,
                    owner_id,
                    name,
                    relation_type,
                    str(gender or "").strip().lower(),
                    display_name,
                    self_call,
                    user_call,
                    prompt_style,
                    str(voice_id or "").strip(),
                    str(voice_name or "").strip(),
                    str(voice_provider or "default").strip() or "default",
                    json.dumps(voice_config or {}, ensure_ascii=False, sort_keys=True),
                    str(avatar_id or "").strip(),
                    str(avatar_name or "").strip(),
                    str(avatar_provider or "default").strip() or "default",
                    json.dumps(avatar_config or {}, ensure_ascii=False, sort_keys=True),
                    str(avatar_preview_url or "").strip(),
                    default_value,
                    active_value,
                    now,
                    now,
                ),
            )
            self._ensure_active_default_persona_locked(conn, owner_id, now)
            conn.commit()
        return self.get_persona(owner_id, persona_id) or {}

    def update_persona(self, user_id: str, persona_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not pid:
            raise ValueError("persona_id_required")
        allowed = {
            "name",
            "relation_type",
            "gender",
            "display_name",
            "self_call",
            "user_call",
            "prompt_style",
            "voice_id",
            "voice_name",
            "voice_provider",
            "voice_config",
            "avatar_id",
            "avatar_name",
            "avatar_provider",
            "avatar_config",
            "avatar_preview_url",
            "is_default",
            "is_active",
        }
        patch = {key: value for key, value in (updates or {}).items() if key in allowed}
        if not patch:
            return self.get_persona(owner_id, pid)
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM personas WHERE user_id = ? AND id = ?",
                (owner_id, pid),
            ).fetchone()
            if existing is None:
                return None
            current = row_to_dict(existing) or {}
            active_value = int(bool(patch.get("is_active", current.get("is_active", 1))))
            default_requested = bool(patch.get("is_default", current.get("is_default", 0)))
            if active_value == 0:
                default_requested = False
            if "voice_config" in patch and not isinstance(patch["voice_config"], str):
                patch["voice_config"] = json.dumps(patch.get("voice_config") or {}, ensure_ascii=False, sort_keys=True)
            if "avatar_config" in patch and not isinstance(patch["avatar_config"], str):
                patch["avatar_config"] = json.dumps(patch.get("avatar_config") or {}, ensure_ascii=False, sort_keys=True)
            patch["is_active"] = active_value
            patch["is_default"] = 1 if default_requested else 0
            if patch["is_default"]:
                conn.execute("UPDATE personas SET is_default = 0, updated_at = ? WHERE user_id = ?", (now, owner_id))
            assignments = ", ".join(f"{key} = ?" for key in patch.keys())
            params = list(patch.values()) + [now, owner_id, pid]
            conn.execute(
                f"UPDATE personas SET {assignments}, updated_at = ? WHERE user_id = ? AND id = ?",
                params,
            )
            self._ensure_active_default_persona_locked(conn, owner_id, now)
            conn.commit()
        return self.get_persona(owner_id, pid)

    def deactivate_persona(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not pid:
            raise ValueError("persona_id_required")
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            current = conn.execute(
                "SELECT id FROM personas WHERE user_id = ? AND id = ?",
                (owner_id, pid),
            ).fetchone()
            if current is None:
                return None
            conn.execute(
                """
                UPDATE personas
                SET is_active = 0, is_default = 0, updated_at = ?
                WHERE user_id = ? AND id = ?
                """,
                (now, owner_id, pid),
            )
            self._ensure_active_default_persona_locked(conn, owner_id, now)
            conn.commit()
        return self.get_persona(owner_id, pid)

    def set_default_persona(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not pid:
            raise ValueError("persona_id_required")
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            current = conn.execute(
                "SELECT id, is_active FROM personas WHERE user_id = ? AND id = ?",
                (owner_id, pid),
            ).fetchone()
            if current is None:
                return None
            if int(current["is_active"] or 0) != 1:
                raise ValueError("persona_inactive")
            conn.execute("UPDATE personas SET is_default = 0, updated_at = ? WHERE user_id = ?", (now, owner_id))
            conn.execute(
                "UPDATE personas SET is_default = 1, updated_at = ? WHERE user_id = ? AND id = ?",
                (now, owner_id, pid),
            )
            conn.commit()
        return self.get_persona(owner_id, pid)

    def _ensure_active_default_persona_locked(self, conn: sqlite3.Connection, user_id: str, now: str) -> None:
        owner_id = str(user_id or "").strip()
        if not owner_id:
            return
        active_default = conn.execute(
            """
            SELECT id
            FROM personas
            WHERE user_id = ? AND is_active = 1 AND is_default = 1
            ORDER BY updated_at DESC, created_at DESC
            LIMIT 1
            """,
            (owner_id,),
        ).fetchone()
        if active_default is not None:
            return
        candidate = conn.execute(
            """
            SELECT id
            FROM personas
            WHERE user_id = ? AND is_active = 1
            ORDER BY updated_at DESC, created_at DESC
            LIMIT 1
            """,
            (owner_id,),
        ).fetchone()
        if candidate is None:
            return
        conn.execute(
            "UPDATE personas SET is_default = 1, updated_at = ? WHERE user_id = ? AND id = ?",
            (now, owner_id, str(candidate["id"])),
        )

    def create_voice_asset(
        self,
        user_id: str,
        persona_id: str,
        *,
        voice_name: str,
        voice_provider: str,
        source_audio_path: str,
        source_filename: str = "",
        source_content_type: str = "",
        size_bytes: int = 0,
        generated_voice_path: str = "",
        voice_config: dict[str, Any] | None = None,
        status: str = "pending",
        error_message: str = "",
        consent_confirmed: bool = False,
    ) -> dict[str, Any]:
        return self._create_persona_asset(
            table="voice_assets",
            asset_id_prefix="voice",
            user_id=user_id,
            persona_id=persona_id,
            payload={
                "voice_name": voice_name,
                "voice_provider": voice_provider,
                "source_audio_path": source_audio_path,
                "source_filename": source_filename,
                "source_content_type": source_content_type,
                "size_bytes": int(size_bytes or 0),
                "generated_voice_path": generated_voice_path,
                "voice_config": voice_config or {},
                "status": status,
                "error_message": error_message,
                "consent_confirmed": 1 if consent_confirmed else 0,
            },
        )

    def update_voice_asset(self, user_id: str, persona_id: str, voice_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        return self._update_persona_asset("voice_assets", user_id, persona_id, voice_id, updates, config_columns={"voice_config"})

    def get_voice_asset(self, user_id: str, persona_id: str, voice_id: str) -> dict[str, Any] | None:
        return self._get_persona_asset("voice_assets", user_id, persona_id, voice_id)

    def list_voice_assets(self, user_id: str, persona_id: str, limit: int = 200) -> list[dict[str, Any]]:
        return self._list_persona_assets("voice_assets", user_id, persona_id, limit=limit)

    def create_avatar_asset(
        self,
        user_id: str,
        persona_id: str,
        *,
        avatar_name: str,
        avatar_provider: str,
        source_image_path: str,
        source_filename: str = "",
        source_content_type: str = "",
        size_bytes: int = 0,
        generated_avatar_path: str = "",
        avatar_config: dict[str, Any] | None = None,
        avatar_preview_url: str = "",
        status: str = "pending",
        error_message: str = "",
        consent_confirmed: bool = False,
    ) -> dict[str, Any]:
        return self._create_persona_asset(
            table="avatar_assets",
            asset_id_prefix="avatar",
            user_id=user_id,
            persona_id=persona_id,
            payload={
                "avatar_name": avatar_name,
                "avatar_provider": avatar_provider,
                "source_image_path": source_image_path,
                "source_filename": source_filename,
                "source_content_type": source_content_type,
                "size_bytes": int(size_bytes or 0),
                "generated_avatar_path": generated_avatar_path,
                "avatar_config": avatar_config or {},
                "avatar_preview_url": avatar_preview_url,
                "status": status,
                "error_message": error_message,
                "consent_confirmed": 1 if consent_confirmed else 0,
            },
        )

    def update_avatar_asset(self, user_id: str, persona_id: str, avatar_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        return self._update_persona_asset("avatar_assets", user_id, persona_id, avatar_id, updates, config_columns={"avatar_config"})

    def get_avatar_asset(self, user_id: str, persona_id: str, avatar_id: str) -> dict[str, Any] | None:
        return self._get_persona_asset("avatar_assets", user_id, persona_id, avatar_id)

    def list_avatar_assets(self, user_id: str, persona_id: str, limit: int = 200) -> list[dict[str, Any]]:
        return self._list_persona_assets("avatar_assets", user_id, persona_id, limit=limit)

    def _create_persona_asset(
        self,
        *,
        table: str,
        asset_id_prefix: str,
        user_id: str,
        persona_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not pid:
            raise ValueError("persona_id_required")
        if not self.get_user(owner_id):
            raise ValueError("user_not_found")
        if not self.get_persona(owner_id, pid):
            raise ValueError("persona_not_found")
        asset_id = f"{asset_id_prefix}_{uuid4().hex}"
        now = utc_now_iso()
        clean_payload = dict(payload or {})
        config_key = "voice_config" if table == "voice_assets" else "avatar_config"
        if config_key in clean_payload and not isinstance(clean_payload[config_key], str):
            clean_payload[config_key] = json.dumps(clean_payload.get(config_key) or {}, ensure_ascii=False, sort_keys=True)
        clean_payload.setdefault("status", "pending")
        clean_payload.setdefault("error_message", "")
        columns = ["id", "user_id", "persona_id", *clean_payload.keys(), "created_at", "updated_at"]
        values = [asset_id, owner_id, pid, *clean_payload.values(), now, now]
        placeholders = ", ".join("?" for _ in columns)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )
            conn.commit()
        return self._get_persona_asset(table, owner_id, pid, asset_id) or {}

    def _update_persona_asset(
        self,
        table: str,
        user_id: str,
        persona_id: str,
        asset_id: str,
        updates: dict[str, Any],
        *,
        config_columns: set[str] | None = None,
    ) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        rid = str(asset_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        if not pid:
            raise ValueError("persona_id_required")
        if not rid:
            raise ValueError("asset_id_required")
        patch = dict(updates or {})
        if not patch:
            return self._get_persona_asset(table, owner_id, pid, rid)
        for key in config_columns or set():
            if key in patch and not isinstance(patch[key], str):
                patch[key] = json.dumps(patch.get(key) or {}, ensure_ascii=False, sort_keys=True)
        now = utc_now_iso()
        assignments = ", ".join(f"{key} = ?" for key in patch.keys())
        params = [*patch.values(), now, owner_id, pid, rid]
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"SELECT id FROM {table} WHERE user_id = ? AND persona_id = ? AND id = ?",
                (owner_id, pid, rid),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                f"UPDATE {table} SET {assignments}, updated_at = ? WHERE user_id = ? AND persona_id = ? AND id = ?",
                params,
            )
            conn.commit()
        return self._get_persona_asset(table, owner_id, pid, rid)

    def _get_persona_asset(self, table: str, user_id: str, persona_id: str, asset_id: str) -> dict[str, Any] | None:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        rid = str(asset_id or "").strip()
        if not owner_id or not pid or not rid:
            return None
        with self._lock, self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE user_id = ? AND persona_id = ? AND id = ?",
                (owner_id, pid, rid),
            ).fetchone()
        return row_to_dict(row)

    def _list_persona_assets(self, table: str, user_id: str, persona_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
        owner_id = str(user_id or "").strip()
        pid = str(persona_id or "").strip()
        clean_limit = max(1, min(int(limit or 200), 1000))
        if not owner_id or not pid:
            return []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM {table}
                WHERE user_id = ? AND persona_id = ?
                ORDER BY updated_at DESC, created_at DESC
                LIMIT ?
                """,
                (owner_id, pid, clean_limit),
            ).fetchall()
        return [row_to_dict(row) or {} for row in rows]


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
