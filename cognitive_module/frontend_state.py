"""Frontend state-machine contract for realtime device integration."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, Mapping


FRONTEND_STATES = (
    "idle",
    "listening",
    "transcribing",
    "thinking",
    "tool_calling",
    "speaking",
    "interrupted",
    "alerting",
    "error",
)

ERROR_CODES: Dict[str, str] = {
    "ASR_EMPTY_AUDIO": "No audio bytes were received.",
    "ASR_NO_SPEECH": "Audio did not contain valid speech.",
    "ASR_FAILED": "Speech recognition failed.",
    "LLM_FAILED": "LLM response generation failed.",
    "TTS_FAILED": "TTS synthesis failed.",
    "MCP_FAILED": "External content service failed.",
    "NOTIFICATION_FAILED": "Notification send or audit failed.",
    "NETWORK_INTERRUPTED": "Client or upstream stream was interrupted.",
    "VALIDATION_FAILED": "Request payload failed validation.",
}

_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "token",
    "password",
    "secret",
    "phone",
    "mobile",
    "address",
    "reference_audio_path",
    "reference_image_path",
}
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
_ID_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")


def redact_text(value: Any, max_chars: int = 240) -> str:
    text = str(value or "")
    text = _PHONE_RE.sub("[redacted_phone]", text)
    text = _ID_RE.sub("[redacted_id]", text)
    if len(text) > max_chars:
        return text[:max_chars] + "...[truncated]"
    return text


def redact_payload(value: Any, *, max_depth: int = 4) -> Any:
    if max_depth <= 0:
        return "[redacted_depth]"
    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            k = str(key)
            if any(s in k.lower() for s in _SENSITIVE_KEYS):
                out[k] = "[redacted]"
            else:
                out[k] = redact_payload(item, max_depth=max_depth - 1)
        return out
    if isinstance(value, list):
        return [redact_payload(item, max_depth=max_depth - 1) for item in value[:20]]
    if isinstance(value, tuple):
        return [redact_payload(item, max_depth=max_depth - 1) for item in value[:20]]
    if isinstance(value, str):
        return redact_text(value)
    return value


def frontend_state_event(
    state: str,
    *,
    phase: str,
    session_id: str = "",
    turn_id: int | None = None,
    message: str = "",
    error_code: str = "",
    detail: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    stable_state = state if state in FRONTEND_STATES else "error"
    payload: Dict[str, Any] = {
        "type": "state",
        "state": stable_state,
        "phase": phase,
        "session_id": session_id,
        "message": message,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    if turn_id is not None:
        payload["turn_id"] = turn_id
    if error_code:
        payload["error_code"] = error_code
        payload["error_message"] = ERROR_CODES.get(error_code, error_code)
    if detail:
        payload["detail"] = redact_payload(dict(detail))
    return payload


def state_for_stream_event(event: Mapping[str, Any]) -> str:
    event_type = str(event.get("type") or "")
    if event_type == "transcript":
        return "transcribing"
    if event_type == "token":
        return "thinking"
    if event_type in {"tts_segment_start", "audio_meta", "audio_chunk", "tts_segment_end"}:
        return "speaking"
    if event_type.startswith("digital_human"):
        return "speaking"
    if event_type == "tts_error":
        return "error"
    if event_type == "done":
        return "idle"
    return "thinking"
