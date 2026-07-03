"""Spoken role switching for speaker-device conversations."""
from __future__ import annotations

import os
import re
from typing import Any, Mapping

try:
    from cognitive_module.services.persona_service import PersonaService
except Exception:
    from services.persona_service import PersonaService  # type: ignore


_TARGETS = (
    {"relation_type": "daughter", "gender": "female", "keywords": ("女儿", "闺女", "姑娘")},
    {"relation_type": "son", "gender": "male", "keywords": ("儿子",)},
    {"relation_type": "granddaughter", "gender": "female", "keywords": ("孙女", "外孙女")},
    {"relation_type": "grandson", "gender": "male", "keywords": ("孙子", "外孙", "孙儿")},
    {"relation_type": "family", "gender": "", "keywords": ("家属", "家人", "亲人")},
    {"relation_type": "assistant", "gender": "", "keywords": ("助手", "机器人", "小伴")},
)

_NON_SWITCH_MARKERS = (
    "叫什么",
    "叫啥",
    "叫什",
    "记得",
    "知道",
    "是谁",
    "多大",
    "几岁",
    "电话",
    "住哪",
    "在哪里",
)

_COMMAND_PATTERNS = (
    r"(让|叫|喊|请|找)(我)?(的)?{kw}(来|过来|出来)?(跟我|和我)?(说话|说说话|聊天|聊聊|陪我|陪陪我)?",
    r"(换|切换|改)(成|到|为)?(我)?(的)?{kw}",
    r"(想|要|想要)(跟|和)(我)?(的)?{kw}(说话|说说话|聊天|聊聊)?",
    r"{kw}(来|过来|出来)(跟我|和我)?(说话|说说话|聊天|聊聊|陪我)?",
)


def resolve_spoken_role_switch(
    persona_service: PersonaService,
    user_id: str,
    text: str,
    *,
    current_persona: Mapping[str, Any] | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    """Return switch metadata when ``text`` asks another persona to speak."""
    owner_id = str(user_id or "").strip()
    spoken = str(text or "").strip()
    target = _detect_target(spoken)
    if not owner_id or not target:
        return {"matched": False}

    persona = _find_target_persona(persona_service, owner_id, target)
    if not persona:
        return {
            "matched": False,
            "target_relation_type": target["relation_type"],
            "target_gender": target["gender"],
            "reason": "target_persona_not_found",
        }

    target_id = str(persona.get("id") or persona.get("persona_id") or "").strip()
    current_id = str((current_persona or {}).get("id") or (current_persona or {}).get("persona_id") or "").strip()
    if target_id and target_id == current_id:
        enriched = _enrich_persona_for_switch(dict(persona), target)
        return {"matched": False, "persona": enriched, "reason": "already_active"}

    try:
        switched = persona_service.activate_persona(
            owner_id,
            target_id,
            session_id=str(session_id or owner_id),
            session_only=True,
        )
    except Exception:
        switched = dict(persona)
    switched = _enrich_persona_for_switch(dict(switched), target)
    switched["persona_source"] = "spoken_role_switch"
    event = _role_switch_event(current_persona or {}, switched, target)
    return {
        "matched": True,
        "target_relation_type": target["relation_type"],
        "target_gender": target["gender"],
        "persona": switched,
        "event": event,
    }


def _detect_target(text: str) -> dict[str, Any] | None:
    compact = _compact_text(text)
    if not compact:
        return None
    for target in _TARGETS:
        for keyword in target["keywords"]:
            if keyword not in compact:
                continue
            if not _looks_like_switch_command(compact, keyword):
                continue
            return dict(target, keyword=keyword)
    return None


def _looks_like_switch_command(text: str, keyword: str) -> bool:
    has_command = any(
        token in text
        for token in ("让", "叫", "喊", "请", "找", "换", "切换", "改成", "想跟", "想和", "要跟", "要和", "想要跟", "想要和")
    )
    if any(marker in text for marker in _NON_SWITCH_MARKERS) and not has_command:
        return False
    escaped = re.escape(keyword)
    return any(re.search(pattern.format(kw=escaped), text) for pattern in _COMMAND_PATTERNS)


def _find_target_persona(persona_service: PersonaService, user_id: str, target: Mapping[str, Any]) -> dict[str, Any] | None:
    relation_type = str(target.get("relation_type") or "").strip()
    keywords = [str(item) for item in target.get("keywords") or () if str(item)]
    personas = persona_service.list_personas(user_id, include_inactive=False, limit=200)
    scored: list[tuple[int, dict[str, Any]]] = []
    for persona in personas:
        score = _persona_match_score(persona, relation_type, keywords)
        if score > 0:
            scored.append((score, persona))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return dict(scored[0][1])


def _persona_match_score(persona: Mapping[str, Any], relation_type: str, keywords: list[str]) -> int:
    score = 0
    if str(persona.get("relation_type") or "").strip().lower() == relation_type:
        score += 100
    haystacks = (
        str(persona.get("display_name") or ""),
        str(persona.get("name") or ""),
        str(persona.get("self_call") or ""),
        str(persona.get("user_call") or ""),
    )
    for keyword in keywords:
        if any(keyword == item for item in haystacks):
            score += 40
        elif any(keyword in item for item in haystacks):
            score += 20
    return score


def _enrich_persona_for_switch(persona: dict[str, Any], target: Mapping[str, Any]) -> dict[str, Any]:
    gender = str(persona.get("gender") or target.get("gender") or "").strip().lower()
    persona["gender"] = gender
    if not str(persona.get("voice_id") or "").strip():
        default_voice = _default_voice_for_gender(gender)
        persona["default_voice"] = default_voice
        persona["voice_fallback"] = True
        persona["voice_fallback_reason"] = "missing_persona_voice"
    if not str(persona.get("avatar_id") or "").strip():
        persona["avatar_fallback"] = True
        persona["avatar_fallback_reason"] = "missing_persona_avatar"
    return persona


def _role_switch_event(current: Mapping[str, Any], persona: Mapping[str, Any], target: Mapping[str, Any]) -> dict[str, Any]:
    default_voice = persona.get("default_voice") if isinstance(persona.get("default_voice"), Mapping) else {}
    role_id = str(persona.get("id") or persona.get("persona_id") or "").strip()
    return {
        "type": "role_switch",
        "from_role_id": str(current.get("id") or current.get("persona_id") or ""),
        "from_display_name": str(current.get("display_name") or current.get("name") or ""),
        "active_role_id": role_id,
        "role_id": role_id,
        "persona_id": role_id,
        "display_name": str(persona.get("display_name") or persona.get("name") or ""),
        "target_relation_type": str(target.get("relation_type") or persona.get("relation_type") or ""),
        "target_gender": str(persona.get("gender") or target.get("gender") or ""),
        "voice_id": str(persona.get("voice_id") or ""),
        "voice_fallback": bool(persona.get("voice_fallback")),
        "voice_fallback_reason": str(persona.get("voice_fallback_reason") or ""),
        "default_voice": dict(default_voice),
        "avatar_id": str(persona.get("avatar_id") or ""),
        "avatar_fallback": bool(persona.get("avatar_fallback")),
        "avatar_fallback_reason": str(persona.get("avatar_fallback_reason") or ""),
        "persona": _persona_event_summary(persona),
    }


def _persona_event_summary(persona: Mapping[str, Any]) -> dict[str, Any]:
    role_id = str(persona.get("id") or persona.get("persona_id") or "").strip()
    return {
        "id": role_id,
        "role_id": role_id,
        "persona_id": role_id,
        "display_name": str(persona.get("display_name") or persona.get("name") or ""),
        "relation_type": str(persona.get("relation_type") or ""),
        "gender": str(persona.get("gender") or ""),
        "voice_id": str(persona.get("voice_id") or ""),
        "avatar_id": str(persona.get("avatar_id") or ""),
    }


def _default_voice_for_gender(gender: str) -> dict[str, Any]:
    clean_gender = str(gender or "").strip().lower()
    if clean_gender == "male":
        speaker = (
            os.getenv("CHATROBOT_DEFAULT_MALE_SICHUAN_VOICE")
            or os.getenv("DASHSCOPE_TTS_DEFAULT_MALE_VOICE")
            or os.getenv("CHATROBOT_DEFAULT_SICHUAN_VOICE")
            or os.getenv("DASHSCOPE_TTS_DEFAULT_VOICE")
            or "Cherry"
        )
    else:
        speaker = (
            os.getenv("CHATROBOT_DEFAULT_FEMALE_SICHUAN_VOICE")
            or os.getenv("DASHSCOPE_TTS_DEFAULT_FEMALE_VOICE")
            or os.getenv("CHATROBOT_DEFAULT_SICHUAN_VOICE")
            or os.getenv("DASHSCOPE_TTS_DEFAULT_VOICE")
            or "Cherry"
        )
        clean_gender = clean_gender or "female"
    return {
        "speaker": str(speaker or "Cherry").strip() or "Cherry",
        "gender": clean_gender,
        "dialect": "sichuan",
        "reason": "missing_persona_voice",
    }


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))
