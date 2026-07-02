from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from tools.reminder_session_state import (
    ReminderSessionState,
    handle_reminder_clarification,
    handle_reminder_completion_confirmation,
)
from tools.reminder_store import ReminderStore


NOW = datetime(2026, 5, 25, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


def _pending_payload():
    return {
        "type": "create_reminder",
        "content": "吃药",
        "title": "吃药提醒",
        "raw_user_input": "明天提醒我吃药",
        "date_text": "明天",
        "time_text": None,
        "timezone": "Asia/Shanghai",
        "missing_field": "time",
        "priority": "high",
        "confirm_required": True,
        "source": "text",
        "created_at": "2026-05-25T10:00:00+08:00",
    }


def test_pending_clarification_set_get_clear_and_isolation():
    state = ReminderSessionState()
    state.set_pending_clarification("user_a", "session_a", _pending_payload())
    state.set_pending_clarification("user_b", "session_a", {"content": "喝水", "missing_field": "time"})
    state.set_pending_clarification("user_a", "session_b", {"content": "休息", "missing_field": "time"})

    assert state.get_pending_clarification("user_a", "session_a")["content"] == "吃药"
    assert state.get_pending_clarification("user_b", "session_a")["content"] == "喝水"
    assert state.get_pending_clarification("user_a", "session_b")["content"] == "休息"

    state.clear_pending_clarification("user_a", "session_a")
    assert state.get_pending_clarification("user_a", "session_a") is None
    assert state.get_pending_clarification("user_b", "session_a")["content"] == "喝水"
    assert state.get_pending_clarification("user_a", "session_b")["content"] == "休息"


def test_handle_clarification_creates_reminder_and_clears_pending(tmp_path):
    state = ReminderSessionState()
    store = ReminderStore(tmp_path / "reminders.db")
    state.set_pending_clarification("user_a", "session_a", _pending_payload())

    result = handle_reminder_clarification(
        "user_a",
        "session_a",
        "早上九点",
        now=NOW,
        state=state,
        store=store,
    )

    assert result["handled"] is True, result
    assert result["success"] is True, result
    assert result["action"] == "create_reminder", result
    assert state.get_pending_clarification("user_a", "session_a") is None

    reminder = store.get_reminder("user_a", result["reminder_id"])
    assert reminder is not None
    assert reminder.remind_at == "2026-05-26T09:00:00+08:00"
    assert reminder.content == "吃药"
    assert reminder.priority == "high"
    assert reminder.confirm_required is True


def test_handle_clarification_parse_failure_keeps_pending(tmp_path):
    state = ReminderSessionState()
    store = ReminderStore(tmp_path / "reminders.db")
    state.set_pending_clarification("user_a", "session_a", _pending_payload())

    result = handle_reminder_clarification(
        "user_a",
        "session_a",
        "过会儿吧",
        now=NOW,
        state=state,
        store=store,
    )

    assert result["handled"] is True, result
    assert result["success"] is False, result
    assert result["need_clarification"] is True, result
    assert state.get_pending_clarification("user_a", "session_a")["content"] == "吃药"
    assert store.query_reminders("user_a") == []


def test_recent_triggered_set_get_clear_and_isolation():
    state = ReminderSessionState()
    state.set_recent_triggered_reminder("user_a", "session_a", "reminder_a", "吃药", "2026-05-25T09:00:00+08:00")
    state.set_recent_triggered_reminder("user_b", "session_a", "reminder_b", "喝水", "2026-05-25T09:00:00+08:00")
    state.set_recent_triggered_reminder("user_a", "session_b", "reminder_c", "休息", "2026-05-25T09:00:00+08:00")

    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == "reminder_a"
    assert state.get_recent_triggered_reminder("user_b", "session_a")["reminder_id"] == "reminder_b"
    assert state.get_recent_triggered_reminder("user_a", "session_b")["reminder_id"] == "reminder_c"

    state.clear_recent_triggered_reminder("user_a", "session_a")
    assert state.get_recent_triggered_reminder("user_a", "session_a") is None
    assert state.get_recent_triggered_reminder("user_b", "session_a")["reminder_id"] == "reminder_b"
    assert state.get_recent_triggered_reminder("user_a", "session_b")["reminder_id"] == "reminder_c"


def test_completion_confirmation_marks_done_and_clears_recent(tmp_path):
    state = ReminderSessionState()
    store = ReminderStore(tmp_path / "reminders.db")
    reminder = store.create_reminder(
        "user_a",
        "吃药提醒",
        "吃药",
        "明天早上九点提醒我吃药",
        "2026-05-25T09:00:00+08:00",
        priority="high",
        confirm_required=True,
    )
    state.set_recent_triggered_reminder("user_a", "session_a", reminder.id, "吃药", "2026-05-25T09:00:00+08:00")

    result = handle_reminder_completion_confirmation(
        "user_a",
        "session_a",
        "吃过了",
        state=state,
        store=store,
    )

    assert result["handled"] is True, result
    assert result["success"] is True, result
    assert result["action"] == "complete_reminder", result
    assert state.get_recent_triggered_reminder("user_a", "session_a") is None

    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.status == "done"
    assert loaded.completed_at

    second = handle_reminder_completion_confirmation("user_a", "session_a", "吃过了", state=state, store=store)
    assert second["handled"] is False, second
    assert second["reason"] == "no_recent_triggered_reminder"


def test_completion_confirmation_without_recent_does_not_crash(tmp_path):
    state = ReminderSessionState()
    store = ReminderStore(tmp_path / "reminders.db")

    result = handle_reminder_completion_confirmation(
        "user_a",
        "session_a",
        "吃过了",
        state=state,
        store=store,
    )

    assert result["handled"] is False, result
    assert result["reason"] == "no_recent_triggered_reminder"


def test_completion_confirmation_ignores_unrelated_text(tmp_path):
    state = ReminderSessionState()
    store = ReminderStore(tmp_path / "reminders.db")

    result = handle_reminder_completion_confirmation(
        "user_a",
        "session_a",
        "我想查天气",
        state=state,
        store=store,
    )

    assert result["handled"] is False, result
    assert result["reason"] == "not_completion_confirmation"
