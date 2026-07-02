"""Silent and due reminder checks for the MCP Reminder Tool.

Stage 4 scope only: callable checks for later ReACT/MCP integration. This
module does not start background timers and is not wired into the main flow.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable, Optional
from zoneinfo import ZoneInfo

try:
    from .reminder_models import Reminder
    from .reminder_session_state import ReminderSessionState, set_recent_triggered_reminder
    from .reminder_store import ReminderStore, get_default_store
    from .reminder_time_parser import DEFAULT_TIMEZONE
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_models import Reminder
    from reminder_session_state import ReminderSessionState, set_recent_triggered_reminder
    from reminder_store import ReminderStore, get_default_store
    from reminder_time_parser import DEFAULT_TIMEZONE


REMINDER_REPEAT_SUPPRESS_MINUTES = 30
STARTUP_HIGH_PRIORITY_LOOKAHEAD_MINUTES = 30


def get_startup_reminder_status(
    user_id: str,
    session_id: str,
    now: datetime | None = None,
    *,
    store: ReminderStore | None = None,
    state: ReminderSessionState | None = None,
) -> dict[str, Any]:
    """Silent startup/session-initialization check."""
    checker = _ReminderChecker(store or get_default_store(), state)
    return checker.startup_status(user_id, session_id, now)


def check_due_reminders(
    user_id: str,
    session_id: str,
    now: datetime | None = None,
    *,
    store: ReminderStore | None = None,
    state: ReminderSessionState | None = None,
) -> dict[str, Any]:
    """Check due reminders without creating a background timer."""
    checker = _ReminderChecker(store or get_default_store(), state)
    return checker.due_status(user_id, session_id, now)


class _ReminderChecker:
    def __init__(self, store: ReminderStore, state: ReminderSessionState | None = None) -> None:
        self.store = store
        self.state = state

    def startup_status(self, user_id: str, session_id: str, now: datetime | None) -> dict[str, Any]:
        checked_at = _coerce_now(now)
        all_items = self.store.query_reminders(user_id)
        active = _active_items(all_items)
        if not all_items:
            return _result("none", False, "没有提醒任务", checked_at)
        if not active:
            return _result("silent", False, "没有待提醒任务", checked_at)

        due_pending = [item for item in active if item.status == "pending" and _remind_at(item, checked_at) <= checked_at]
        if due_pending:
            triggered = self._trigger_reminders(user_id, session_id, due_pending, checked_at, startup=True)
            return _notify("存在到期或逾期提醒", triggered, checked_at)

        repeatable = [
            item
            for item in active
            if item.status == "triggered"
            and item.confirm_required
            and _remind_at(item, checked_at) <= checked_at
            and not _suppressed_by_repeat(item, checked_at)
            and not _suppressed_by_startup(item, checked_at)
        ]
        if repeatable:
            triggered = self._trigger_reminders(user_id, session_id, repeatable, checked_at, startup=True)
            return _notify("存在已提醒但尚未确认完成的提醒", triggered, checked_at)

        lookahead_end = checked_at + timedelta(minutes=STARTUP_HIGH_PRIORITY_LOOKAHEAD_MINUTES)
        upcoming_high = [
            item
            for item in active
            if item.status == "pending"
            and item.priority == "high"
            and checked_at < _remind_at(item, checked_at) <= lookahead_end
            and not _suppressed_by_startup(item, checked_at)
        ]
        if upcoming_high:
            notified = self._mark_startup_notified(user_id, upcoming_high, checked_at)
            return _notify("存在即将发生的高优先级提醒", notified, checked_at)

        return _result("silent", False, "存在未来提醒，但当前无需提醒", checked_at)

    def due_status(self, user_id: str, session_id: str, now: datetime | None) -> dict[str, Any]:
        checked_at = _coerce_now(now)
        all_items = self.store.query_reminders(user_id)
        active = _active_items(all_items)
        if not all_items:
            return _result("none", False, "没有提醒任务", checked_at)
        if not active:
            return _result("silent", False, "没有待提醒任务", checked_at)

        due_pending = [item for item in active if item.status == "pending" and _remind_at(item, checked_at) <= checked_at]
        if due_pending:
            triggered = self._trigger_reminders(user_id, session_id, due_pending, checked_at, startup=False)
            return _notify("存在到期提醒", triggered, checked_at)

        repeatable = [
            item
            for item in active
            if item.status == "triggered"
            and item.confirm_required
            and _remind_at(item, checked_at) <= checked_at
            and not _suppressed_by_repeat(item, checked_at)
        ]
        if repeatable:
            triggered = self._trigger_reminders(user_id, session_id, repeatable, checked_at, startup=False)
            return _notify("存在待确认完成的提醒", triggered, checked_at)

        return _result("silent", False, "存在未来提醒，但当前无需提醒", checked_at)

    def _trigger_reminders(
        self,
        user_id: str,
        session_id: str,
        reminders: Iterable[Reminder],
        checked_at: datetime,
        *,
        startup: bool,
    ) -> list[Reminder]:
        updated: list[Reminder] = []
        for reminder in sorted(reminders, key=_priority_sort_key):
            item = self.store.mark_reminder_triggered(
                user_id,
                reminder.id,
                _iso(checked_at),
                startup_notified_at=_iso(checked_at) if startup else None,
            )
            if item is not None:
                updated.append(item)
        recent = _choose_recent_triggered(updated)
        if recent is not None:
            self._set_recent(user_id, session_id, recent, checked_at)
        return updated

    def _mark_startup_notified(
        self,
        user_id: str,
        reminders: Iterable[Reminder],
        checked_at: datetime,
    ) -> list[Reminder]:
        updated: list[Reminder] = []
        for reminder in sorted(reminders, key=_priority_sort_key):
            item = self.store.update_reminder_fields(
                user_id,
                reminder.id,
                {"startup_notified_at": _iso(checked_at)},
            )
            if item is not None:
                updated.append(item)
        return updated

    def _set_recent(self, user_id: str, session_id: str, reminder: Reminder, checked_at: datetime) -> None:
        if not reminder.confirm_required:
            return
        if self.state is not None:
            self.state.set_recent_triggered_reminder(user_id, session_id, reminder.id, reminder.content, _iso(checked_at))
        else:
            set_recent_triggered_reminder(user_id, session_id, reminder.id, reminder.content, _iso(checked_at))


def _coerce_now(now: datetime | None) -> datetime:
    tz = ZoneInfo(DEFAULT_TIMEZONE)
    current = now or datetime.now(tz)
    if current.tzinfo is None:
        return current.replace(tzinfo=tz)
    return current.astimezone(tz)


def _parse_datetime(value: str | None, fallback_tz: ZoneInfo) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=fallback_tz)
    return parsed.astimezone(fallback_tz)


def _remind_at(reminder: Reminder, checked_at: datetime) -> datetime:
    return _parse_datetime(reminder.remind_at, checked_at.tzinfo or ZoneInfo(DEFAULT_TIMEZONE)) or datetime.max.replace(
        tzinfo=checked_at.tzinfo
    )


def _active_items(items: Iterable[Reminder]) -> list[Reminder]:
    return [item for item in items if item.status not in {"done", "cancelled"}]


def _suppressed_by_repeat(reminder: Reminder, checked_at: datetime) -> bool:
    last = _parse_datetime(reminder.last_triggered_at, checked_at.tzinfo or ZoneInfo(DEFAULT_TIMEZONE))
    return bool(last and checked_at - last < timedelta(minutes=REMINDER_REPEAT_SUPPRESS_MINUTES))


def _suppressed_by_startup(reminder: Reminder, checked_at: datetime) -> bool:
    last = _parse_datetime(reminder.startup_notified_at, checked_at.tzinfo or ZoneInfo(DEFAULT_TIMEZONE))
    return bool(last and checked_at - last < timedelta(minutes=REMINDER_REPEAT_SUPPRESS_MINUTES))


def _priority_sort_key(reminder: Reminder) -> tuple[int, datetime, str]:
    priority_order = {"high": 0, "normal": 1, "low": 2}
    fallback_now = datetime.now(ZoneInfo(DEFAULT_TIMEZONE))
    return (priority_order.get(reminder.priority, 1), _remind_at(reminder, fallback_now), reminder.id)


def _choose_recent_triggered(reminders: Iterable[Reminder]) -> Optional[Reminder]:
    candidates = [item for item in reminders if item.confirm_required]
    if not candidates:
        return None
    return sorted(candidates, key=_priority_sort_key)[0]


def _reminder_payload(reminder: Reminder) -> dict[str, Any]:
    return {
        "id": reminder.id,
        "content": reminder.content,
        "remind_at": reminder.remind_at,
        "priority": reminder.priority,
        "confirm_required": reminder.confirm_required,
        "status": reminder.status,
    }


def _notify(reason: str, reminders: list[Reminder], checked_at: datetime) -> dict[str, Any]:
    if not reminders:
        return _result("silent", False, "没有需要提醒的事项", checked_at)
    content = reminders[0].content or reminders[0].title or "提醒事项"
    return {
        "action": "notify",
        "should_speak": True,
        "reason": reason,
        "reminders": [_reminder_payload(item) for item in reminders],
        "message_hint": f"现在到{content}时间了" if reason != "存在即将发生的高优先级提醒" else f"{content}很快就要到时间了",
        "checked_at": _iso(checked_at),
    }


def _result(action: str, should_speak: bool, reason: str, checked_at: datetime) -> dict[str, Any]:
    return {
        "action": action,
        "should_speak": should_speak,
        "reason": reason,
        "reminders": [],
        "message_hint": None,
        "checked_at": _iso(checked_at),
    }


def _iso(value: datetime) -> str:
    return value.replace(microsecond=0).isoformat()
