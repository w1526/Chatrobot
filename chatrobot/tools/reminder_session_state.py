"""In-memory session state for the MCP Reminder Tool.

Stage 3 scope only: Reminder-local short state for clarification and
completion confirmation. This module is not wired into ReACT or MCP routing.
"""
from __future__ import annotations

import re
import threading
from copy import deepcopy
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

try:
    from .reminder_store import ReminderStore, get_default_store
    from .reminder_time_parser import DEFAULT_TIMEZONE, parse_chinese_reminder_time
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_store import ReminderStore, get_default_store
    from reminder_time_parser import DEFAULT_TIMEZONE, parse_chinese_reminder_time


COMPLETION_PATTERNS = (
    r"吃过了",
    r"已经吃过了",
    r"我吃过药了",
    r"吃完了",
    r"量过了",
    r"已经量过血压了",
    r"量过血压了",
    r"做完了",
    r"完成了",
    r"好了",
)


def _state_key(user_id: str, session_id: str) -> tuple[str, str]:
    return str(user_id or "default_user").strip(), str(session_id or "default_session").strip()


def _now_iso(timezone: str = DEFAULT_TIMEZONE) -> str:
    try:
        tz = ZoneInfo(timezone or DEFAULT_TIMEZONE)
    except Exception:
        tz = ZoneInfo(DEFAULT_TIMEZONE)
    return datetime.now(tz).replace(microsecond=0).isoformat()


class ReminderSessionState:
    """Reminder-only short state isolated by user_id and session_id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending_clarifications: dict[tuple[str, str], dict[str, Any]] = {}
        self._recent_triggered: dict[tuple[str, str], dict[str, Any]] = {}
        self._recent_turns: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def set_pending_clarification(self, user_id: str, session_id: str, payload: dict[str, Any]) -> None:
        item = deepcopy(dict(payload or {}))
        item.setdefault("created_at", _now_iso(str(item.get("timezone") or DEFAULT_TIMEZONE)))
        with self._lock:
            self._pending_clarifications[_state_key(user_id, session_id)] = item

    def get_pending_clarification(self, user_id: str, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            item = self._pending_clarifications.get(_state_key(user_id, session_id))
            return deepcopy(item) if item is not None else None

    def clear_pending_clarification(self, user_id: str, session_id: str) -> None:
        with self._lock:
            self._pending_clarifications.pop(_state_key(user_id, session_id), None)

    def set_recent_triggered_reminder(
        self,
        user_id: str,
        session_id: str,
        reminder_id: str,
        content: str | None = None,
        triggered_at: str | None = None,
    ) -> None:
        payload = {
            "reminder_id": str(reminder_id or "").strip(),
            "content": str(content or "").strip(),
            "triggered_at": str(triggered_at or _now_iso()),
        }
        if not payload["reminder_id"]:
            raise ValueError("reminder_id is required")
        with self._lock:
            self._recent_triggered[_state_key(user_id, session_id)] = payload

    def get_recent_triggered_reminder(self, user_id: str, session_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            item = self._recent_triggered.get(_state_key(user_id, session_id))
            return deepcopy(item) if item is not None else None

    def clear_recent_triggered_reminder(self, user_id: str, session_id: str) -> None:
        with self._lock:
            self._recent_triggered.pop(_state_key(user_id, session_id), None)

    def clear_session_state(self, user_id: str, session_id: str) -> None:
        key = _state_key(user_id, session_id)
        with self._lock:
            self._pending_clarifications.pop(key, None)
            self._recent_triggered.pop(key, None)
            self._recent_turns.pop(key, None)

    def append_recent_turn(
        self,
        user_id: str,
        session_id: str,
        role: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        item = {
            "role": str(role or "").strip(),
            "text": str(text or ""),
            "metadata": deepcopy(dict(metadata or {})),
            "created_at": _now_iso(),
        }
        key = _state_key(user_id, session_id)
        with self._lock:
            turns = self._recent_turns.setdefault(key, [])
            turns.append(item)
            del turns[:-20]

    def get_recent_turns(self, user_id: str, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
        key = _state_key(user_id, session_id)
        with self._lock:
            turns = list(self._recent_turns.get(key) or [])
        return deepcopy(turns[-max(1, int(limit)) :])


_DEFAULT_STATE = ReminderSessionState()


def set_pending_clarification(user_id: str, session_id: str, payload: dict[str, Any]) -> None:
    _DEFAULT_STATE.set_pending_clarification(user_id, session_id, payload)


def get_pending_clarification(user_id: str, session_id: str) -> Optional[dict[str, Any]]:
    return _DEFAULT_STATE.get_pending_clarification(user_id, session_id)


def clear_pending_clarification(user_id: str, session_id: str) -> None:
    _DEFAULT_STATE.clear_pending_clarification(user_id, session_id)


def set_recent_triggered_reminder(
    user_id: str,
    session_id: str,
    reminder_id: str,
    content: str | None = None,
    triggered_at: str | None = None,
) -> None:
    _DEFAULT_STATE.set_recent_triggered_reminder(user_id, session_id, reminder_id, content, triggered_at)


def get_recent_triggered_reminder(user_id: str, session_id: str) -> Optional[dict[str, Any]]:
    return _DEFAULT_STATE.get_recent_triggered_reminder(user_id, session_id)


def clear_recent_triggered_reminder(user_id: str, session_id: str) -> None:
    _DEFAULT_STATE.clear_recent_triggered_reminder(user_id, session_id)


def clear_session_state(user_id: str, session_id: str) -> None:
    _DEFAULT_STATE.clear_session_state(user_id, session_id)


def append_recent_turn(
    user_id: str,
    session_id: str,
    role: str,
    text: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    _DEFAULT_STATE.append_recent_turn(user_id, session_id, role, text, metadata)


def get_recent_turns(user_id: str, session_id: str, limit: int = 10) -> list[dict[str, Any]]:
    return _DEFAULT_STATE.get_recent_turns(user_id, session_id, limit)


def handle_reminder_clarification(
    user_id: str,
    session_id: str,
    user_text: str,
    now: datetime | None = None,
    *,
    state: ReminderSessionState | None = None,
    store: ReminderStore | None = None,
) -> dict[str, Any]:
    """Complete a pending reminder clarification, currently for missing time."""
    state_store = state or _DEFAULT_STATE
    reminder_store = store or get_default_store()
    pending = state_store.get_pending_clarification(user_id, session_id)
    if not pending:
        return {"handled": False, "reason": "no_pending_clarification"}

    if pending.get("missing_field") != "time":
        return {
            "handled": False,
            "reason": "unsupported_missing_field",
            "missing_field": pending.get("missing_field"),
        }

    date_text = str(pending.get("date_text") or "").strip()
    combined_text = f"{date_text}{str(user_text or '').strip()}"
    timezone = str(pending.get("timezone") or DEFAULT_TIMEZONE)
    parsed = parse_chinese_reminder_time(combined_text, now=now, timezone=timezone)
    if not parsed.get("success"):
        return {
            "handled": True,
            "action": "continue_clarification",
            "success": False,
            "reason": parsed.get("reason") or "time_parse_failed",
            "need_clarification": bool(parsed.get("need_clarification", True)),
            "missing_field": parsed.get("missing_field") or "time",
            "message_hint": "还需要补充具体提醒时间",
            "time_parse": parsed,
        }

    content = str(pending.get("content") or pending.get("title") or "").strip()
    title = str(pending.get("title") or content or "提醒").strip()
    reminder = reminder_store.create_reminder(
        user_id=user_id,
        title=title,
        content=content or title,
        raw_user_input=str(pending.get("raw_user_input") or ""),
        remind_at=str(parsed["remind_at"]),
        timezone=timezone,
        priority=str(pending.get("priority") or "normal"),
        confirm_required=bool(pending.get("confirm_required", False)),
        source=str(pending.get("source") or "text"),
    )
    state_store.clear_pending_clarification(user_id, session_id)
    return {
        "handled": True,
        "action": "create_reminder",
        "success": True,
        "reminder_id": reminder.id,
        "reminder": reminder.to_dict(),
        "time_parse": parsed,
        "message_hint": f"已创建{date_text}{parsed.get('time_text') or ''}的{reminder.content}提醒",
    }


def handle_reminder_completion_confirmation(
    user_id: str,
    session_id: str,
    user_text: str,
    *,
    state: ReminderSessionState | None = None,
    store: ReminderStore | None = None,
) -> dict[str, Any]:
    """Mark the recent triggered reminder as done when user confirms completion."""
    if not is_completion_confirmation(user_text):
        return {"handled": False, "reason": "not_completion_confirmation"}

    state_store = state or _DEFAULT_STATE
    recent = state_store.get_recent_triggered_reminder(user_id, session_id)
    if not recent:
        return {"handled": False, "reason": "no_recent_triggered_reminder"}

    reminder_store = store or get_default_store()
    reminder_id = str(recent.get("reminder_id") or "")
    reminder = reminder_store.complete_reminder(user_id, reminder_id)
    if reminder is None:
        return {
            "handled": True,
            "action": "complete_reminder",
            "success": False,
            "reminder_id": reminder_id,
            "reason": "reminder_not_found",
            "message_hint": "没有找到可完成的提醒",
        }

    state_store.clear_recent_triggered_reminder(user_id, session_id)
    return {
        "handled": True,
        "action": "complete_reminder",
        "success": True,
        "reminder_id": reminder.id,
        "reminder": reminder.to_dict(),
        "message_hint": f"已将{reminder.content or recent.get('content') or '提醒'}标记为完成",
    }


def is_completion_confirmation(text: str) -> bool:
    compact = re.sub(r"[\s，。！？!?,.]+", "", str(text or ""))
    if not compact:
        return False
    return any(re.search(pattern, compact) for pattern in COMPLETION_PATTERNS)
