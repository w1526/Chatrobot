"""Lightweight user-bound persona management for chat prompt injection."""
from __future__ import annotations

import json
import threading
from typing import Any

try:
    from cognitive_module.auth.store import AuthStore
except Exception:
    from auth.store import AuthStore


_RELATION_DISPLAY_NAMES = {
    "family": "家属陪伴",
    "assistant": "普通助手",
    "son": "儿子",
    "daughter": "女儿",
    "grandson": "孙子",
    "granddaughter": "孙女",
}

_RELATION_PROMPT_STYLES = {
    "family": "模拟老人的家属进行陪伴，语气亲近、自然、稳重，像熟悉的家人一样关心日常起居，但不要声称自己就是现实中的亲属本人。",
    "assistant": "温和、耐心、简洁，像日常陪伴助手一样自然聊天。",
    "son": "模拟老人的儿子进行陪伴，语气亲近、自然、稳重，像家人一样关心日常起居，不要说教，也不要声称自己就是现实中的儿子本人。",
    "daughter": "模拟老人的女儿进行陪伴，语气温柔、亲近、自然，像家人一样关心日常起居，不要说教，也不要声称自己就是现实中的女儿本人。",
    "grandson": "模拟老人的孙子进行陪伴，语气亲近、活泼但稳重，愿意耐心陪伴，不要声称自己就是现实中的孙子本人。",
    "granddaughter": "模拟老人的孙女进行陪伴，语气温暖、亲近但稳重，愿意耐心陪伴，不要声称自己就是现实中的孙女本人。",
}

_RELATION_GENDERS = {
    "son": "male",
    "daughter": "female",
    "grandson": "male",
    "granddaughter": "female",
    "father": "male",
    "mother": "female",
    "husband": "male",
    "wife": "female",
}

_GENDER_ALIASES = {
    "男": "male",
    "男性": "male",
    "male": "male",
    "m": "male",
    "女": "female",
    "女性": "female",
    "female": "female",
    "f": "female",
    "未知": "",
    "unknown": "",
    "": "",
}


def builtin_family_persona(user_id: str = "") -> dict[str, Any]:
    owner_id = str(user_id or "").strip()
    return {
        "id": "",
        "role_id": "",
        "persona_id": "",
        "user_id": owner_id,
        "name": "默认家属陪伴",
        "relation_type": "family",
        "gender": "",
        "display_name": "家属陪伴",
        "self_call": "我",
        "user_call": "",
        "prompt_style": _RELATION_PROMPT_STYLES["family"],
        "voice_id": "",
        "voice_name": "",
        "voice_provider": "default",
        "voice_config": {},
        "avatar_id": "",
        "avatar_name": "",
        "avatar_provider": "default",
        "avatar_config": {},
        "avatar_preview_url": "",
        "is_default": True,
        "is_active": True,
        "created_at": "",
        "updated_at": "",
        "is_builtin": True,
        "persona_source": "system_fallback",
    }


def builtin_assistant_persona(user_id: str = "") -> dict[str, Any]:
    return builtin_family_persona(user_id)


class PersonaService:
    def __init__(self, store: AuthStore) -> None:
        self.store = store
        self._session_overrides: dict[str, str] = {}
        self._session_lock = threading.RLock()

    def list_personas(self, user_id: str, *, include_inactive: bool = True, limit: int = 200) -> list[dict[str, Any]]:
        owner_id = self._require_user_id(user_id)
        return [self._sanitize_persona(item) for item in self.store.list_personas(owner_id, include_inactive=include_inactive, limit=limit)]

    def get_persona(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        persona = self.store.get_persona(owner_id, pid)
        return self._sanitize_persona(persona) if persona else None

    def create_persona(self, user_id: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        owner_id = self._require_user_id(user_id)
        clean = self._normalize_payload(payload or {}, partial=False)
        persona = self.store.create_persona(owner_id, **clean)
        return self._sanitize_persona(persona)

    def update_persona(self, user_id: str, persona_id: str, payload: dict[str, Any] | None) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        existing = self.store.get_persona(owner_id, pid)
        if not existing:
            return None
        clean = self._normalize_payload(payload or {}, partial=True, existing=existing)
        persona = self.store.update_persona(owner_id, pid, clean)
        return self._sanitize_persona(persona) if persona else None

    def bind_persona_voice(self, user_id: str, persona_id: str, payload: dict[str, Any] | None) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        existing = self.store.get_persona(owner_id, pid)
        if not existing:
            return None
        clean = self._normalize_voice_payload(payload or {}, existing=existing, require_voice_id=True)
        clean = self._hydrate_local_voice_asset_binding(owner_id, pid, clean)
        persona = self.store.update_persona(owner_id, pid, clean)
        return self._sanitize_persona(persona) if persona else None

    def clear_persona_voice(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        existing = self.store.get_persona(owner_id, pid)
        if not existing:
            return None
        persona = self.store.update_persona(
            owner_id,
            pid,
            {
                "voice_id": "",
                "voice_name": "",
                "voice_provider": "default",
                "voice_config": {},
            },
        )
        return self._sanitize_persona(persona) if persona else None

    def bind_persona_avatar(self, user_id: str, persona_id: str, payload: dict[str, Any] | None) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        existing = self.store.get_persona(owner_id, pid)
        if not existing:
            return None
        clean = self._normalize_avatar_payload(payload or {}, existing=existing, require_avatar_id=True)
        persona = self.store.update_persona(owner_id, pid, clean)
        return self._sanitize_persona(persona) if persona else None

    def clear_persona_avatar(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        existing = self.store.get_persona(owner_id, pid)
        if not existing:
            return None
        persona = self.store.update_persona(
            owner_id,
            pid,
            {
                "avatar_id": "",
                "avatar_name": "",
                "avatar_provider": "default",
                "avatar_config": {},
                "avatar_preview_url": "",
            },
        )
        return self._sanitize_persona(persona) if persona else None

    def deactivate_persona(self, user_id: str, persona_id: str, *, session_id: str = "") -> dict[str, Any] | None:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        persona = self.store.deactivate_persona(owner_id, pid)
        if not persona:
            return None
        with self._session_lock:
            dead_keys = [key for key, value in self._session_overrides.items() if value == pid]
            for key in dead_keys:
                self._session_overrides.pop(key, None)
            if session_id:
                self._session_overrides.pop(str(session_id).strip(), None)
        return self._sanitize_persona(persona)

    def activate_persona(
        self,
        user_id: str,
        persona_id: str,
        *,
        session_id: str = "",
        session_only: bool = False,
    ) -> dict[str, Any]:
        owner_id = self._require_user_id(user_id)
        pid = self._require_persona_id(persona_id)
        persona = self.get_persona(owner_id, pid)
        if not persona:
            raise ValueError("persona_not_found")
        if not persona.get("is_active"):
            raise ValueError("persona_inactive")
        sid = str(session_id or "").strip()
        if session_only and sid:
            with self._session_lock:
                self._session_overrides[sid] = pid
            persona = dict(persona)
            persona["persona_source"] = "session_default"
            return persona
        updated = self.store.set_default_persona(owner_id, pid)
        persona = self._sanitize_persona(updated or persona)
        if sid:
            with self._session_lock:
                self._session_overrides[sid] = pid
        persona["persona_source"] = "user_default"
        return persona

    def resolve_chat_persona(
        self,
        user_id: str,
        *,
        persona_id: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        owner_id = self._require_user_id(user_id)
        explicit_persona_id = str(persona_id or "").strip()
        if explicit_persona_id:
            persona = self.get_persona(owner_id, explicit_persona_id)
            if not persona:
                raise ValueError("persona_not_found")
            if not persona.get("is_active"):
                raise ValueError("persona_inactive")
            persona["persona_source"] = "explicit"
            return persona

        sid = str(session_id or "").strip()
        if sid:
            with self._session_lock:
                override_id = self._session_overrides.get(sid, "")
            if override_id:
                persona = self.get_persona(owner_id, override_id)
                if persona and persona.get("is_active"):
                    persona["persona_source"] = "session_default"
                    return persona
                with self._session_lock:
                    self._session_overrides.pop(sid, None)

        personas = self.list_personas(owner_id, include_inactive=False, limit=200)
        for persona in personas:
            if persona.get("is_default"):
                persona["persona_source"] = "user_default"
                return persona
        if personas:
            persona = dict(personas[0])
            persona["persona_source"] = "user_default"
            return persona
        return builtin_family_persona(owner_id)

    def _normalize_payload(
        self,
        payload: dict[str, Any],
        *,
        partial: bool,
        existing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data = payload or {}
        current = existing or {}
        clean: dict[str, Any] = {}

        text_fields = {
            "name": 80,
            "relation_type": 32,
            "display_name": 40,
            "self_call": 20,
            "user_call": 20,
            "prompt_style": 600,
        }
        for key, max_len in text_fields.items():
            if key not in data and partial:
                continue
            raw = data.get(key, current.get(key, ""))
            value = str(raw or "").strip()
            if key == "relation_type":
                value = value.lower()
            if key == "display_name" and not value:
                relation_type = str(data.get("relation_type", current.get("relation_type", "")) or "").strip().lower()
                value = _RELATION_DISPLAY_NAMES.get(relation_type, "")
            if key == "prompt_style" and not value:
                relation_type = str(data.get("relation_type", current.get("relation_type", "")) or "").strip().lower()
                value = _RELATION_PROMPT_STYLES.get(relation_type, _RELATION_PROMPT_STYLES["family"])
            if key == "self_call" and not value:
                value = "我"
            if key == "name" and not value:
                raise ValueError("persona_name_required")
            if key == "relation_type" and not value:
                raise ValueError("relation_type_required")
            if key != "prompt_style" and len(value) > max_len:
                raise ValueError(f"{key}_too_long")
            if key == "prompt_style" and len(value) > max_len:
                raise ValueError("prompt_style_too_long")
            clean[key] = value

        relation_type = str(clean.get("relation_type", current.get("relation_type", "")) or "").strip().lower()
        raw_gender = data.get("gender", current.get("gender", ""))
        clean_gender = self._normalize_gender(raw_gender)
        if not clean_gender:
            clean_gender = _RELATION_GENDERS.get(relation_type, "")
        if clean_gender:
            clean["gender"] = clean_gender
        elif not partial or "gender" in data:
            clean["gender"] = ""

        if "display_name" in clean and not clean["display_name"]:
            clean["display_name"] = clean.get("name") or str(current.get("name") or "").strip()

        if not partial or "is_default" in data:
            clean["is_default"] = bool(data.get("is_default", current.get("is_default", False)))
        if not partial or "is_active" in data:
            clean["is_active"] = bool(data.get("is_active", current.get("is_active", True)))
        if clean.get("is_default") and not clean.get("is_active", True):
            raise ValueError("inactive_persona_cannot_be_default")
        return clean

    def _normalize_voice_payload(
        self,
        payload: dict[str, Any],
        *,
        existing: dict[str, Any] | None = None,
        require_voice_id: bool = False,
    ) -> dict[str, Any]:
        current = existing or {}
        voice_id = str(payload.get("voice_id", current.get("voice_id", "")) or "").strip()
        voice_name = str(payload.get("voice_name", current.get("voice_name", "")) or "").strip()
        voice_provider = str(payload.get("voice_provider", current.get("voice_provider", "default")) or "default").strip().lower() or "default"
        raw_config = payload.get("voice_config", current.get("voice_config", {}))
        if isinstance(raw_config, str):
            try:
                parsed = json.loads(raw_config or "{}")
            except Exception as exc:
                raise ValueError("voice_config_invalid_json") from exc
            raw_config = parsed
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise ValueError("voice_config_must_be_object")
        try:
            json.dumps(raw_config, ensure_ascii=False, sort_keys=True)
        except Exception as exc:
            raise ValueError("voice_config_not_serializable") from exc
        if require_voice_id and not voice_id:
            raise ValueError("voice_id_required")
        if len(voice_id) > 128:
            raise ValueError("voice_id_too_long")
        if len(voice_name) > 80:
            raise ValueError("voice_name_too_long")
        if len(voice_provider) > 40:
            raise ValueError("voice_provider_too_long")
        return {
            "voice_id": voice_id,
            "voice_name": voice_name,
            "voice_provider": voice_provider if voice_id else "default",
            "voice_config": raw_config if voice_id else {},
        }

    def _hydrate_local_voice_asset_binding(self, user_id: str, persona_id: str, clean: dict[str, Any]) -> dict[str, Any]:
        voice_id = str(clean.get("voice_id") or "").strip()
        if not voice_id:
            return clean
        current_config = clean.get("voice_config") if isinstance(clean.get("voice_config"), dict) else {}
        if current_config.get("source_audio_path"):
            return clean
        asset = self.store.get_voice_asset(user_id, persona_id, voice_id)
        if not asset or str(asset.get("status") or "").strip().lower() != "ready":
            return clean
        asset_config = self._decode_json_object(asset.get("voice_config"))
        if not asset_config.get("source_audio_path"):
            source_path = str(asset.get("source_audio_path") or "").strip()
            if not source_path:
                return clean
            asset_config = {
                **asset_config,
                "source_audio_path": source_path,
                "source_filename": str(asset.get("source_filename") or ""),
                "source_content_type": str(asset.get("source_content_type") or ""),
            }
        hydrated = dict(clean)
        hydrated["voice_name"] = str(asset.get("voice_name") or clean.get("voice_name") or voice_id)
        hydrated["voice_provider"] = str(asset.get("voice_provider") or clean.get("voice_provider") or "qwen3_tts").strip().lower() or "qwen3_tts"
        hydrated["voice_config"] = asset_config
        return hydrated

    @staticmethod
    def _decode_json_object(value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return dict(value)
        if isinstance(value, str):
            try:
                parsed = json.loads(value or "{}")
            except Exception:
                return {}
            return dict(parsed) if isinstance(parsed, dict) else {}
        return {}

    def _normalize_avatar_payload(
        self,
        payload: dict[str, Any],
        *,
        existing: dict[str, Any] | None = None,
        require_avatar_id: bool = False,
    ) -> dict[str, Any]:
        current = existing or {}
        avatar_id = str(payload.get("avatar_id", current.get("avatar_id", "")) or "").strip()
        avatar_name = str(payload.get("avatar_name", current.get("avatar_name", "")) or "").strip()
        avatar_provider = str(payload.get("avatar_provider", current.get("avatar_provider", "default")) or "default").strip().lower() or "default"
        avatar_preview_url = str(payload.get("avatar_preview_url", current.get("avatar_preview_url", "")) or "").strip()
        raw_config = payload.get("avatar_config", current.get("avatar_config", {}))
        if isinstance(raw_config, str):
            try:
                parsed = json.loads(raw_config or "{}")
            except Exception as exc:
                raise ValueError("avatar_config_invalid_json") from exc
            raw_config = parsed
        if raw_config is None:
            raw_config = {}
        if not isinstance(raw_config, dict):
            raise ValueError("avatar_config_must_be_object")
        try:
            json.dumps(raw_config, ensure_ascii=False, sort_keys=True)
        except Exception as exc:
            raise ValueError("avatar_config_not_serializable") from exc
        if require_avatar_id and not avatar_id:
            raise ValueError("avatar_id_required")
        if len(avatar_id) > 128:
            raise ValueError("avatar_id_too_long")
        if len(avatar_name) > 80:
            raise ValueError("avatar_name_too_long")
        if len(avatar_provider) > 40:
            raise ValueError("avatar_provider_too_long")
        if len(avatar_preview_url) > 1000:
            raise ValueError("avatar_preview_url_too_long")
        return {
            "avatar_id": avatar_id,
            "avatar_name": avatar_name,
            "avatar_provider": avatar_provider if avatar_id else "default",
            "avatar_config": raw_config if avatar_id else {},
            "avatar_preview_url": avatar_preview_url if avatar_id else "",
        }

    @staticmethod
    def _sanitize_persona(persona: dict[str, Any] | None) -> dict[str, Any]:
        if not persona:
            return {}
        raw_voice_config = persona.get("voice_config", {})
        if isinstance(raw_voice_config, str):
            try:
                voice_config = json.loads(raw_voice_config or "{}")
            except Exception:
                voice_config = {}
        elif isinstance(raw_voice_config, dict):
            voice_config = dict(raw_voice_config)
        else:
            voice_config = {}
        raw_avatar_config = persona.get("avatar_config", {})
        if isinstance(raw_avatar_config, str):
            try:
                avatar_config = json.loads(raw_avatar_config or "{}")
            except Exception:
                avatar_config = {}
        elif isinstance(raw_avatar_config, dict):
            avatar_config = dict(raw_avatar_config)
        else:
            avatar_config = {}
        voice_id = str(persona.get("voice_id") or "")
        voice_provider = str(persona.get("voice_provider") or ("default" if not voice_id else "qwen3_tts"))
        avatar_id = str(persona.get("avatar_id") or "")
        avatar_provider = str(persona.get("avatar_provider") or ("default" if not avatar_id else "flashhead"))
        relation_type = str(persona.get("relation_type") or "").strip().lower()
        return {
            "id": str(persona.get("id") or ""),
            "role_id": str(persona.get("id") or ""),
            "persona_id": str(persona.get("id") or ""),
            "user_id": str(persona.get("user_id") or ""),
            "name": str(persona.get("name") or ""),
            "relation_type": relation_type,
            "gender": str(persona.get("gender") or _RELATION_GENDERS.get(relation_type, "")),
            "display_name": str(persona.get("display_name") or ""),
            "self_call": str(persona.get("self_call") or "我"),
            "user_call": str(persona.get("user_call") or ""),
            "prompt_style": str(persona.get("prompt_style") or ""),
            "voice_id": voice_id,
            "voice_name": str(persona.get("voice_name") or ""),
            "voice_provider": voice_provider,
            "voice_config": voice_config if voice_id else {},
            "avatar_id": avatar_id,
            "avatar_name": str(persona.get("avatar_name") or ""),
            "avatar_provider": avatar_provider,
            "avatar_config": avatar_config if avatar_id else {},
            "avatar_preview_url": str(persona.get("avatar_preview_url") or "") if avatar_id else "",
            "is_default": bool(persona.get("is_default")),
            "is_active": bool(persona.get("is_active")),
            "created_at": str(persona.get("created_at") or ""),
            "updated_at": str(persona.get("updated_at") or ""),
            "is_builtin": bool(persona.get("is_builtin", False)),
            "persona_source": str(persona.get("persona_source") or ""),
        }

    @staticmethod
    def _normalize_gender(value: Any) -> str:
        raw = str(value or "").strip().lower()
        return _GENDER_ALIASES.get(raw, raw if raw in {"male", "female"} else "")

    @staticmethod
    def _require_user_id(user_id: str) -> str:
        owner_id = str(user_id or "").strip()
        if not owner_id:
            raise ValueError("user_id_required")
        return owner_id

    @staticmethod
    def _require_persona_id(persona_id: str) -> str:
        pid = str(persona_id or "").strip()
        if not pid:
            raise ValueError("persona_id_required")
        return pid
