from __future__ import annotations

from datetime import datetime

from tools.reminder_store import ReminderStore


def test_create_query_and_user_isolation(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")

    created = store.create_reminder(
        user_id="user_a",
        title="吃药",
        content="吃药",
        raw_user_input="明天早上九点提醒我吃药",
        remind_at=datetime(2026, 5, 26, 9, 0, 0),
        priority="high",
        confirm_required=True,
    )
    store.create_reminder(
        user_id="user_b",
        title="喝水",
        content="喝水",
        raw_user_input="半小时后提醒我喝水",
        remind_at="2026-05-25T18:00:00",
    )

    user_a_items = store.query_reminders("user_a")
    user_b_items = store.query_reminders("user_b")

    assert [item.id for item in user_a_items] == [created.id]
    assert len(user_b_items) == 1
    assert user_b_items[0].content == "喝水"
    assert store.get_reminder("user_b", created.id) is None
    assert user_a_items[0].priority == "high"
    assert user_a_items[0].confirm_required is True


def test_cancel_and_complete_keep_records(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")

    to_cancel = store.create_reminder(
        "user_a",
        "量血压",
        "量血压",
        "今天晚上提醒我量血压",
        "2026-05-25T20:00:00",
    )
    to_complete = store.create_reminder(
        "user_a",
        "吃药",
        "吃药",
        "明天早上九点提醒我吃药",
        "2026-05-26T09:00:00",
    )

    cancelled = store.cancel_reminder("user_a", to_cancel.id)
    completed = store.complete_reminder("user_a", to_complete.id)

    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert cancelled.completed_at is None
    assert completed is not None
    assert completed.status == "done"
    assert completed.completed_at

    all_items = store.query_reminders("user_a")
    assert {item.id for item in all_items} == {to_cancel.id, to_complete.id}
    assert [item.id for item in store.query_reminders("user_a", status="cancelled")] == [to_cancel.id]
    assert [item.id for item in store.query_reminders("user_a", status="done")] == [to_complete.id]


def test_persistence_across_store_reinitialization(tmp_path):
    db_path = tmp_path / "reminders.db"
    first_store = ReminderStore(db_path)
    created = first_store.create_reminder(
        "user_a",
        "给女儿打电话",
        "给女儿打电话",
        "今天下午三点提醒我给女儿打电话",
        "2026-05-25T15:00:00",
    )
    first_store.cancel_reminder("user_a", created.id)

    second_store = ReminderStore(db_path)
    loaded = second_store.get_reminder("user_a", created.id)

    assert loaded is not None
    assert loaded.id == created.id
    assert loaded.status == "cancelled"
    assert len(second_store.query_reminders("user_a")) == 1
