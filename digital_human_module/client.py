"""HTTP client for the digital-human service with disabled-by-default fallback."""
from __future__ import annotations

import os
from typing import Any, Dict

try:
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore


VISION_SERVICE_URL = os.getenv("VISION_SERVICE_URL", "http://vision_service:8003").strip().rstrip("/")
DIGITAL_HUMAN_CLIENT_ENABLED = os.getenv("DIGITAL_HUMAN_CLIENT_ENABLED", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DIGITAL_HUMAN_CLIENT_TIMEOUT = max(3, int(os.getenv("DIGITAL_HUMAN_CLIENT_TIMEOUT", "30")))


def generate_digital_human(
    text: str,
    emotion: str = "neutral",
    user_id: str = "default",
    audio_url: str = "",
    *,
    mode: str = "",
    avatar_id: str = "",
    avatar_provider: str = "",
    avatar_config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    payload = {
        "text": text or "",
        "emotion": emotion or "neutral",
        "user_id": user_id or "default",
        "audio_url": audio_url or "",
        "mode": mode or "",
        "avatar_id": avatar_id or "",
        "avatar_provider": avatar_provider or "",
        "avatar_config": dict(avatar_config or {}),
    }
    if not DIGITAL_HUMAN_CLIENT_ENABLED:
        return {
            "ok": True,
            "status": "disabled",
            "message": "数字人客户端默认关闭；设置 DIGITAL_HUMAN_CLIENT_ENABLED=1 后调用 HTTP 服务。",
            "request": payload,
            "real_request_sent": False,
        }
    if requests is None:
        return {
            "ok": False,
            "status": "unavailable",
            "message": "requests 不可用，无法调用数字人 HTTP 服务。",
            "request": payload,
            "real_request_sent": False,
        }
    try:
        resp = requests.post(
            f"{VISION_SERVICE_URL}/vision/generate",
            json=payload,
            timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
        )
        data = resp.json()
        return {
            "ok": resp.status_code < 400,
            "status_code": resp.status_code,
            "response": data,
            "real_request_sent": True,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "message": str(exc),
            "request": payload,
            "real_request_sent": True,
        }
