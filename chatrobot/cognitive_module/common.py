"""Small common helpers for cognitive graph modules."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
import os
from uuid import uuid4


def _app_timezone() -> ZoneInfo:
    tz_name = os.getenv("TZ", "Asia/Shanghai")
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("Asia/Shanghai")


def format_clock_context(now: datetime | None = None) -> str:
    current = now.astimezone(_app_timezone()) if now else datetime.now(_app_timezone())
    return current.strftime("%Y-%m-%d %H:%M:%S %Z")


def resolve_session_id(session_id: str | None = None) -> str:
    value = (session_id or "").strip()
    return value or f"session-{uuid4().hex[:12]}"


def resolve_person_id(person_id: str | None = None) -> str:
    return resolve_session_id(person_id)
