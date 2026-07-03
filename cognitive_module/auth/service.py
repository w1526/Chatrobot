"""Application-facing authentication service."""
from __future__ import annotations

import hmac
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .passwords import hash_password, validate_password, verify_password
from .store import AuthStore, UserAlreadyExists, normalize_username
from .tokens import create_token, parse_token, token_hash


DEFAULT_AUTH_DB_PATH = Path(__file__).resolve().parents[2] / "runtime" / "auth.db"
UNSAFE_TOKEN_SECRETS = {
    "chatrobot-dev-secret-change-me",
    "change-me-before-production",
}
PRODUCTION_ENV_VALUES = {"prod", "production", "release"}
SERVICE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9:_-]{1,128}$")


def bool_env(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def production_mode() -> bool:
    if bool_env("CHATROBOT_PRODUCTION", "0"):
        return True
    for name in ("CHATROBOT_ENV", "APP_ENV", "ENVIRONMENT", "NODE_ENV"):
        if os.getenv(name, "").strip().lower() in PRODUCTION_ENV_VALUES:
            return True
    return False


def assert_safe_startup_config() -> None:
    if not production_mode():
        return
    auth_enabled = bool_env("AUTH_ENABLED", "1")
    allow_anonymous = bool_env("AUTH_ALLOW_ANONYMOUS", "0")
    single_user = bool_env("SINGLE_USER_MODE", "0")
    token_secret = os.getenv("AUTH_TOKEN_SECRET", "").strip()
    violations: list[str] = []
    if not auth_enabled:
        violations.append("AUTH_ENABLED=0")
    if allow_anonymous:
        violations.append("AUTH_ALLOW_ANONYMOUS=1")
    if single_user:
        violations.append("SINGLE_USER_MODE=true")
    if not token_secret:
        violations.append("AUTH_TOKEN_SECRET is empty")
    elif token_secret in UNSAFE_TOKEN_SECRETS:
        violations.append("AUTH_TOKEN_SECRET uses a development default")
    if violations:
        raise RuntimeError("Unsafe production auth configuration: " + "; ".join(violations))


class AuthError(ValueError):
    def __init__(self, code: str, status_code: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code


class AuthService:
    def __init__(self) -> None:
        assert_safe_startup_config()
        self.enabled = bool_env("AUTH_ENABLED", "1")
        self.allow_anonymous = bool_env("AUTH_ALLOW_ANONYMOUS", "0")
        self.token_secret = os.getenv("AUTH_TOKEN_SECRET", "").strip()
        if self.enabled and not self.token_secret:
            raise RuntimeError("AUTH_TOKEN_SECRET is required when AUTH_ENABLED=1")
        if self.enabled and self.token_secret in UNSAFE_TOKEN_SECRETS:
            raise RuntimeError("AUTH_TOKEN_SECRET must be provided by environment and cannot use a development default")
        self.expire_minutes = max(5, int(os.getenv("AUTH_TOKEN_EXPIRE_MINUTES", "10080")))
        db_path = os.getenv("AUTH_DB_PATH", "").strip() or str(DEFAULT_AUTH_DB_PATH)
        self.store = AuthStore(db_path)

    def public_config(self) -> dict[str, Any]:
        return {
            "ok": True,
            "auth_enabled": self.enabled,
            "allow_anonymous": self.allow_anonymous,
            "password_min_length": 6,
            "person_id_login_enabled": self.person_id_login_enabled(),
        }

    def person_id_login_enabled(self) -> bool:
        default_value = "0" if production_mode() else "1"
        return bool_env("AUTH_PERSON_ID_LOGIN_ENABLED", default_value)

    def register(self, username: str, password: str, display_name: str = "") -> dict[str, Any]:
        try:
            normalized = normalize_username(username)
            validate_password(password)
            user = self.store.create_user(
                username=normalized,
                password_hash=hash_password(password),
                display_name=display_name or normalized,
            )
        except UserAlreadyExists as exc:
            raise AuthError(str(exc), status_code=409) from exc
        except ValueError as exc:
            raise AuthError(str(exc), status_code=400) from exc
        return self._issue_auth_result(user)

    def login(self, username: str, password: str) -> dict[str, Any]:
        try:
            normalized = normalize_username(username)
        except ValueError as exc:
            raise AuthError(str(exc), status_code=400) from exc
        user = self.store.get_user_by_username(normalized)
        if not user or not verify_password(password, str(user.get("password_hash") or "")):
            raise AuthError("invalid_credentials", status_code=401)
        if str(user.get("status") or "") != "active":
            raise AuthError("user_disabled", status_code=403)
        self.store.mark_login(str(user["id"]))
        return self._issue_auth_result(user)

    def issue_person_token(self, person_id: str, display_name: str = "", ttl_seconds: int | None = None) -> dict[str, Any]:
        clean_person_id = validate_service_person_id(person_id)
        user = self.store.upsert_service_session_user(clean_person_id, display_name=display_name or clean_person_id)
        return self._issue_auth_result(user, ttl_seconds=ttl_seconds)

    def init_device_session(
        self,
        device_sn: str,
        secret_key: str,
        person_id: str,
        elder_info: dict[str, Any] | None = None,
        role_id: str | None = None,
    ) -> dict[str, Any]:
        clean_device_sn = str(device_sn or "").strip()
        if not clean_device_sn:
            raise AuthError("device_sn_required", status_code=400)
        configured_secret = os.getenv("DEVICE_SECRET_KEY", "").strip()
        if not configured_secret:
            raise AuthError("device_secret_not_configured", status_code=500)
        supplied_secret = str(secret_key or "").strip()
        if not supplied_secret or not hmac.compare_digest(configured_secret, supplied_secret):
            raise AuthError("invalid_secret_key", status_code=401)
        clean_person_id = validate_service_person_id(person_id)
        info = elder_info if isinstance(elder_info, dict) else {}
        transport = str((info.get("digital_human_transport") or info.get("transport") or "")).strip().lower() or "legacy"
        if transport not in {"legacy", "ws_av_clocked"}:
            transport = "legacy"

        existing = self.store.get_device_binding(clean_device_sn)
        if existing:
            if str(existing.get("status") or "") != "active":
                raise AuthError("device_disabled", status_code=403)
        clean_role_id = str(role_id or "").strip() if role_id is not None else ""
        if role_id is None and existing and str(existing.get("person_id") or "") == clean_person_id:
            clean_role_id = str(existing.get("role_id") or "").strip()

        display_name = str(info.get("name") or info.get("display_name") or info.get("displayName") or clean_person_id).strip() or clean_person_id
        user = self.store.upsert_service_session_user(clean_person_id, display_name=display_name)
        binding = self.store.upsert_device_binding(
            clean_device_sn,
            clean_person_id,
            info,
            status="active",
            digital_human_transport=transport,
            role_id=clean_role_id,
        )
        bound_person_id = validate_service_person_id(str(binding.get("person_id") or clean_person_id))
        return {
            "ok": True,
            "success": True,
            "token_type": "bearer",
            "access_token": configured_secret,
            "expires_at": 0,
            "user": sanitize_user(user),
            "deviceSn": clean_device_sn,
            "person_id": bound_person_id,
            "session_id": bound_person_id,
            "digital_human_transport": str(binding.get("digital_human_transport") or transport or "legacy"),
            "active_role_id": str(binding.get("role_id") or ""),
        }

    def device_transport(self, device_sn: str) -> str:
        binding = self.store.get_device_binding(str(device_sn or "").strip())
        transport = str((binding or {}).get("digital_human_transport") or "").strip().lower()
        return transport if transport in {"legacy", "ws_av_clocked"} else "legacy"

    def device_role_id(self, device_sn: str, person_id: str = "") -> str:
        binding = self.store.get_device_binding(str(device_sn or "").strip())
        if not binding or str(binding.get("status") or "") != "active":
            return ""
        owner_id = str(person_id or "").strip()
        if owner_id and str(binding.get("person_id") or "") != owner_id:
            return ""
        return str(binding.get("role_id") or "").strip()

    def set_device_role_id(self, device_sn: str, person_id: str, role_id: str) -> dict[str, Any] | None:
        clean_device_sn = str(device_sn or "").strip()
        clean_person_id = validate_service_person_id(person_id)
        clean_role_id = str(role_id or "").strip()
        if not clean_device_sn:
            raise AuthError("device_sn_required", status_code=400)
        binding = self.store.get_device_binding(clean_device_sn)
        if not binding or str(binding.get("status") or "") != "active":
            raise AuthError("device_binding_not_found", status_code=404)
        if str(binding.get("person_id") or "") != clean_person_id:
            raise AuthError("device_person_mismatch", status_code=403)
        return self.store.update_device_role(clean_device_sn, clean_person_id, clean_role_id)

    def logout(self, token: str) -> dict[str, Any]:
        if not token:
            return {"ok": True}
        self.store.revoke_session(token_hash(token))
        return {"ok": True}

    def user_from_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        try:
            payload = parse_token(token, self.token_secret)
        except ValueError:
            return None
        session = self.store.get_active_session(token_hash(token))
        if not session or str(session.get("user_id")) != str(payload.get("sub")):
            return None
        expires_at = parse_iso_timestamp(str(session.get("expires_at") or ""))
        if expires_at and expires_at < time.time():
            return None
        user = self.store.get_user(str(payload.get("sub") or ""))
        if not user or str(user.get("status") or "") != "active":
            return None
        return sanitize_user(user)

    def list_users(self, limit: int = 500) -> list[dict[str, Any]]:
        return [sanitize_user(user) for user in self.store.list_users(limit=limit)]

    def list_accessible_users(self, user_id: str, resource_scope: str, limit: int = 500) -> list[dict[str, Any]]:
        owner_ids = self.store.accessible_owner_ids(user_id, resource_scope)
        if not owner_ids:
            return []
        users = self.store.list_users_by_ids(owner_ids)
        sanitized = [sanitize_user(user) for user in users]
        sanitized.sort(key=lambda item: (item.get("id") != str(user_id), item.get("display_name") or item.get("username") or item.get("id")))
        return sanitized[: max(1, min(int(limit or 500), 1000))]

    def grant_access(
        self,
        owner_user_id: str,
        grantee_user_id: str,
        resource_scope: str,
        permission: str = "read",
        *,
        note: str = "",
        expires_at: str = "",
    ) -> dict[str, Any]:
        owner = self.store.get_user(owner_user_id)
        grantee = self.store.get_user(grantee_user_id)
        if not owner:
            raise AuthError("owner_user_not_found", status_code=404)
        if not grantee:
            raise AuthError("grantee_user_not_found", status_code=404)
        try:
            return self.store.upsert_access_grant(
                owner_user_id=owner_user_id,
                grantee_user_id=grantee_user_id,
                resource_scope=resource_scope,
                permission=permission,
                note=note,
                expires_at=expires_at or None,
            )
        except ValueError as exc:
            raise AuthError(str(exc), status_code=400) from exc

    def has_resource_access(self, owner_user_id: str, viewer_user_id: str, resource_scope: str, permission: str = "read") -> bool:
        return self.store.has_access_grant(owner_user_id, viewer_user_id, resource_scope, permission)

    def assert_resource_access(self, owner_user_id: str, viewer_user_id: str, resource_scope: str, permission: str = "read") -> None:
        if self.has_resource_access(owner_user_id, viewer_user_id, resource_scope, permission):
            return
        raise AuthError("resource_access_denied", status_code=403)

    def list_grants_for_owner(self, owner_user_id: str, limit: int = 500) -> list[dict[str, Any]]:
        return self.store.list_access_grants_for_owner(owner_user_id, limit=limit)

    def list_grants_for_grantee(self, grantee_user_id: str, limit: int = 500) -> list[dict[str, Any]]:
        return self.store.list_access_grants_for_grantee(grantee_user_id, limit=limit)

    def _issue_auth_result(self, user: dict[str, Any], ttl_seconds: int | None = None) -> dict[str, Any]:
        now = int(time.time())
        if ttl_seconds is None:
            ttl = self.expire_minutes * 60
        else:
            ttl = max(300, min(int(ttl_seconds or 0), self.expire_minutes * 60))
        exp = now + ttl
        payload = {"sub": str(user["id"]), "iat": now, "exp": exp, "jti": uuid4().hex}
        token = create_token(payload, self.token_secret)
        self.store.create_session(str(user["id"]), token_hash(token), datetime.fromtimestamp(exp, timezone.utc).isoformat().replace("+00:00", "Z"))
        return {
            "ok": True,
            "token_type": "bearer",
            "access_token": token,
            "expires_at": exp,
            "user": sanitize_user(user),
        }


def sanitize_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(user.get("id") or ""),
        "username": str(user.get("username") or ""),
        "display_name": str(user.get("display_name") or user.get("username") or ""),
        "status": str(user.get("status") or ""),
        "created_at": str(user.get("created_at") or ""),
        "updated_at": str(user.get("updated_at") or ""),
        "last_login_at": str(user.get("last_login_at") or ""),
    }


def validate_service_person_id(person_id: str) -> str:
    cleaned = str(person_id or "").strip()
    if not cleaned:
        raise AuthError("person_id_required", status_code=400)
    if not SERVICE_SESSION_ID_RE.fullmatch(cleaned):
        raise AuthError("person_id_invalid", status_code=400)
    return cleaned


def parse_iso_timestamp(value: str) -> float | None:
    try:
        cleaned = value.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned).timestamp()
    except Exception:
        return None
