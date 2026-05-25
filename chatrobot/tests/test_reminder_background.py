from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from tools.reminder_background import ReminderBackgroundScheduler
from tools.reminder_session_state import ReminderSessionState
from tools.reminder_store import ReminderStore
from tools.reminder_tool import ReminderTool


NOW = datetime(2026, 5, 25, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


def test_background_scheduler_queues_only_due_notifications(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    state = ReminderSessionState()
    tool = ReminderTool(store=store, state=state)
    scheduler = ReminderBackgroundScheduler(tool, interval_seconds=60)
    scheduler.register_session("user_a", "session_a")

    store.create_reminder(
        "user_a",
        "上课提醒",
        "有节课要上",
        "十分钟后我有节课要上，记得提醒我",
        (NOW + timedelta(days=1)).isoformat(),
    )
    assert scheduler.check_once(now=NOW) == []
    assert scheduler.drain("session_a") == []

    due = store.create_reminder(
        "user_a",
        "吃药提醒",
        "吃药",
        "提醒我吃药",
        (NOW - timedelta(minutes=1)).isoformat(),
        priority="high",
        confirm_required=True,
    )
    emitted = scheduler.check_once(now=NOW)
    assert len(emitted) == 1
    assert emitted[0]["should_speak"] is True
    assert emitted[0]["reminders"][0]["id"] == due.id

    queued = scheduler.drain("session_a")
    assert len(queued) == 1
    assert queued[0]["reminders"][0]["content"] == "吃药"
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == due.id


def test_background_scheduler_respects_session_isolation(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    state = ReminderSessionState()
    tool = ReminderTool(store=store, state=state)
    scheduler = ReminderBackgroundScheduler(tool, interval_seconds=60)
    scheduler.register_session("user_a", "session_a")
    scheduler.register_session("user_b", "session_b")

    due = store.create_reminder(
        "user_b",
        "喝水提醒",
        "喝水",
        "提醒我喝水",
        (NOW - timedelta(minutes=1)).isoformat(),
    )

    emitted = scheduler.check_once(now=NOW)
    assert len(emitted) == 1
    assert emitted[0]["session_id"] == "session_b"
    assert emitted[0]["reminders"][0]["id"] == due.id
    assert scheduler.drain("session_a") == []
    assert len(scheduler.drain("session_b")) == 1
