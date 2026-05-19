from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import requests
try:
    from cognitive_module.frontend_state import redact_payload, redact_text
except Exception:  # pragma: no cover
    from frontend_state import redact_payload, redact_text


def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, low: int = 0, high: int = 10) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(high, value))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class NotificationResult:
    ok: bool
    status: str
    channel: str
    message_id: str
    sent_at: str
    error: str = ""
    provider: str = ""
    ack: Dict[str, Any] = field(default_factory=dict)
    confirm: Dict[str, Any] = field(default_factory=dict)
    escalation: Dict[str, Any] = field(default_factory=dict)
    audit_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _audit_log_path() -> Path:
    raw = os.getenv("NOTIFICATION_AUDIT_LOG_PATH", "/app/logs/notification_events.jsonl")
    primary = Path(raw)
    fallback = Path("/tmp/chatrobot/logs/notification_events.jsonl")
    for path in (primary, fallback):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return path
        except Exception:
            continue
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return fallback


def _write_audit_event(event: Mapping[str, Any]) -> str:
    path = _audit_log_path()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event), ensure_ascii=False, default=str) + "\n")
    return str(path)


def _mock_send(channel: str, message: str, target: str, metadata: Mapping[str, Any]) -> NotificationResult:
    sent_at = _utc_now_iso()
    message_id = f"mock_{uuid.uuid4().hex}"
    return NotificationResult(
        ok=True,
        status="sent",
        channel=channel,
        message_id=message_id,
        sent_at=sent_at,
        provider="mock_provider",
        ack={"required": False, "status": "not_required"},
        confirm={"required": False, "status": "not_required"},
        escalation={"enabled": False, "status": "not_started"},
    )


def _webhook_send(channel: str, message: str, target: str, metadata: Mapping[str, Any]) -> NotificationResult:
    sent_at = _utc_now_iso()
    message_id = f"webhook_{uuid.uuid4().hex}"
    url = os.getenv("NOTIFICATION_WEBHOOK_URL", "").strip()
    if not url:
        return NotificationResult(
            ok=False,
            status="failed",
            channel=channel,
            message_id=message_id,
            sent_at=sent_at,
            error="NOTIFICATION_WEBHOOK_URL is not configured",
            provider="webhook_provider",
            ack={"required": False, "status": "not_required"},
            confirm={"required": False, "status": "not_required"},
            escalation={"enabled": _env_bool("NOTIFICATION_ESCALATION_ENABLED", "0"), "status": "not_started"},
        )

    timeout = max(1.0, float(os.getenv("NOTIFICATION_WEBHOOK_TIMEOUT_SEC", "5")))
    payload = {
        "message_id": message_id,
        "channel": channel,
        "target": target,
        "message": message,
        "metadata": dict(metadata),
        "sent_at": sent_at,
    }
    retries = _env_int("NOTIFICATION_MAX_RETRIES", 2, 0, 5)
    backoff = max(0.1, float(os.getenv("NOTIFICATION_RETRY_BACKOFF_SEC", "0.5")))
    last_error = ""
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            ok = 200 <= resp.status_code < 300
            if ok:
                return NotificationResult(
                    ok=True,
                    status="sent",
                    channel=channel,
                    message_id=message_id,
                    sent_at=sent_at,
                    provider="webhook_provider",
                    ack={"required": _env_bool("NOTIFICATION_ACK_REQUIRED", "0"), "status": "pending" if _env_bool("NOTIFICATION_ACK_REQUIRED", "0") else "not_required"},
                    confirm={"required": _env_bool("NOTIFICATION_CONFIRM_REQUIRED", "0"), "status": "pending" if _env_bool("NOTIFICATION_CONFIRM_REQUIRED", "0") else "not_required"},
                    escalation={"enabled": _env_bool("NOTIFICATION_ESCALATION_ENABLED", "0"), "status": "not_started", "attempt": attempt + 1},
                )
            last_error = f"webhook_http_{resp.status_code}"
        except Exception as exc:
            last_error = str(exc)
        if attempt < retries:
            time.sleep(backoff * (2 ** attempt))
    escalation_enabled = _env_bool("NOTIFICATION_ESCALATION_ENABLED", "0")
    escalation_target = os.getenv("NOTIFICATION_ESCALATION_TARGET", "care_center_backup").strip()
    return NotificationResult(
        ok=False,
        status="failed",
        channel=channel,
        message_id=message_id,
        sent_at=sent_at,
        error=last_error,
        provider="webhook_provider",
        ack={"required": _env_bool("NOTIFICATION_ACK_REQUIRED", "0"), "status": "not_sent"},
        confirm={"required": _env_bool("NOTIFICATION_CONFIRM_REQUIRED", "0"), "status": "not_sent"},
        escalation={
            "enabled": escalation_enabled,
            "status": "queued" if escalation_enabled else "not_started",
            "target": escalation_target if escalation_enabled else "",
            "reason": "primary_notification_failed",
        },
    )


def send_message(
    *,
    channel: str,
    message: str,
    target: str = "",
    metadata: Optional[Mapping[str, Any]] = None,
    provider: str = "",
) -> NotificationResult:
    """Send a structured notification and always append an audit event."""
    metadata = dict(metadata or {})
    channel = (channel or os.getenv("NOTIFICATION_DEFAULT_CHANNEL", "send_message")).strip() or "send_message"
    provider = (provider or os.getenv("NOTIFICATION_PROVIDER", "mock_provider")).strip() or "mock_provider"
    target = target or os.getenv("NOTIFICATION_DEFAULT_TARGET", "family_and_care_center")
    started = time.perf_counter()

    if provider == "webhook_provider":
        result = _webhook_send(channel, message, target, metadata)
    else:
        result = _mock_send(channel, message, target, metadata)

    event = {
        "event_type": "notification.send_message",
        "provider": result.provider or provider,
        "channel": result.channel,
        "target": target,
        "message": redact_text(message, max_chars=300),
        "metadata": redact_payload(metadata),
        "result": result.to_dict(),
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
        "logged_at": _utc_now_iso(),
    }
    try:
        result.audit_path = _write_audit_event(event)
    except Exception as exc:
        result.ok = False
        result.status = "audit_failed"
        result.error = f"{result.error}; audit_failed: {exc}" if result.error else f"audit_failed: {exc}"
    return result
