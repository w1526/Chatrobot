from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from tools.reminder_checker import check_due_reminders, get_startup_reminder_status
from tools.reminder_session_state import ReminderSessionState
from tools.reminder_store import ReminderStore


NOW = datetime(2026, 5, 25, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


def _store(tmp_path):
    return ReminderStore(tmp_path / "reminders.db")


def _create(store, user_id="user_a", remind_at=None, priority="normal", confirm_required=True, content="吃药"):
    when = remind_at or (NOW - timedelta(minutes=1))
    return store.create_reminder(
        user_id,
        f"{content}提醒",
        content,
        f"提醒我{content}",
        when.isoformat(),
        priority=priority,
        confirm_required=confirm_required,
    )


def test_startup_no_reminders_is_silent(tmp_path):
    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=_store(tmp_path), state=ReminderSessionState())

    assert result["should_speak"] is False, result
    assert result["action"] == "none", result


def test_startup_future_tomorrow_reminder_is_silent(tmp_path):
    store = _store(tmp_path)
    _create(store, remind_at=NOW + timedelta(days=1))

    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert result["should_speak"] is False, result
    assert result["action"] == "silent", result


def test_startup_due_pending_triggers_and_sets_recent(tmp_path):
    store = _store(tmp_path)
    state = ReminderSessionState()
    reminder = _create(store, remind_at=NOW - timedelta(minutes=5), confirm_required=True)

    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=state)

    assert result["should_speak"] is True, result
    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.status == "triggered"
    assert loaded.last_triggered_at == NOW.isoformat()
    assert loaded.startup_notified_at == NOW.isoformat()
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == reminder.id


def test_due_pending_triggers_and_sets_recent(tmp_path):
    store = _store(tmp_path)
    state = ReminderSessionState()
    reminder = _create(store, remind_at=NOW - timedelta(minutes=1), confirm_required=True)

    result = check_due_reminders("user_a", "session_a", now=NOW, store=store, state=state)

    assert result["should_speak"] is True, result
    assert result["reason"] == "存在到期提醒"
    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.status == "triggered"
    assert loaded.last_triggered_at == NOW.isoformat()
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == reminder.id


def test_triggered_repeat_within_30_minutes_is_silent(tmp_path):
    store = _store(tmp_path)
    reminder = _create(store, remind_at=NOW - timedelta(minutes=10), confirm_required=True)
    store.mark_reminder_triggered("user_a", reminder.id, NOW - timedelta(minutes=5))

    result = check_due_reminders("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert result["should_speak"] is False, result


def test_triggered_confirm_required_after_30_minutes_repeats(tmp_path):
    store = _store(tmp_path)
    state = ReminderSessionState()
    reminder = _create(store, remind_at=NOW - timedelta(minutes=60), confirm_required=True)
    store.mark_reminder_triggered("user_a", reminder.id, NOW - timedelta(minutes=31))

    result = check_due_reminders("user_a", "session_a", now=NOW, store=store, state=state)

    assert result["should_speak"] is True, result
    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.last_triggered_at == NOW.isoformat()
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == reminder.id


def test_done_and_cancelled_never_trigger(tmp_path):
    store = _store(tmp_path)
    done = _create(store, remind_at=NOW - timedelta(hours=1), content="吃药")
    cancelled = _create(store, remind_at=NOW - timedelta(hours=1), content="喝水")
    store.complete_reminder("user_a", done.id)
    store.cancel_reminder("user_a", cancelled.id)

    startup = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())
    due = check_due_reminders("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert startup["should_speak"] is False, startup
    assert due["should_speak"] is False, due
    assert store.get_reminder("user_a", done.id).status == "done"
    assert store.get_reminder("user_a", cancelled.id).status == "cancelled"


def test_startup_high_priority_within_30_minutes_pre_notifies(tmp_path):
    store = _store(tmp_path)
    reminder = _create(store, remind_at=NOW + timedelta(minutes=20), priority="high", confirm_required=True)

    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert result["should_speak"] is True, result
    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.status == "pending"
    assert loaded.startup_notified_at == NOW.isoformat()


def test_startup_high_priority_outside_30_minutes_is_silent(tmp_path):
    store = _store(tmp_path)
    _create(store, remind_at=NOW + timedelta(minutes=31), priority="high")

    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert result["should_speak"] is False, result


def test_startup_normal_priority_within_30_minutes_is_silent(tmp_path):
    store = _store(tmp_path)
    _create(store, remind_at=NOW + timedelta(minutes=20), priority="normal")

    result = get_startup_reminder_status("user_a", "session_a", now=NOW, store=store, state=ReminderSessionState())

    assert result["should_speak"] is False, result


def test_user_and_session_isolation_for_due_and_recent(tmp_path):
    store = _store(tmp_path)
    state = ReminderSessionState()
    user_a = _create(store, user_id="user_a", remind_at=NOW - timedelta(minutes=1), confirm_required=True)
    user_b = _create(store, user_id="user_b", remind_at=NOW - timedelta(minutes=1), confirm_required=True, content="喝水")

    result = check_due_reminders("user_a", "session_a", now=NOW, store=store, state=state)

    assert result["should_speak"] is True, result
    assert store.get_reminder("user_a", user_a.id).status == "triggered"
    assert store.get_reminder("user_b", user_b.id).status == "pending"
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == user_a.id
    assert state.get_recent_triggered_reminder("user_a", "session_b") is None
    assert state.get_recent_triggered_reminder("user_b", "session_a") is None
