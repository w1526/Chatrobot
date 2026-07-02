from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from tools.reminder_store import ReminderStore
from tools.reminder_time_parser import parse_chinese_reminder_time


NOW = datetime(2026, 5, 25, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


def _assert_remind_at(text: str, expected: str):
    result = parse_chinese_reminder_time(text, now=NOW)
    assert result["success"] is True, result
    assert result["need_clarification"] is False, result
    assert result["remind_at"] == expected, result


def test_parse_required_stage2_cases():
    cases = [
        ("今天晚上八点提醒我量血压", "2026-05-25T20:00:00+08:00"),
        ("明天早上九点提醒我吃药", "2026-05-26T09:00:00+08:00"),
        ("后天下午三点提醒我去医院", "2026-05-27T15:00:00+08:00"),
        ("半小时后提醒我喝水", "2026-05-25T10:30:00+08:00"),
        ("10分钟后提醒我喝水", "2026-05-25T10:10:00+08:00"),
        ("两小时后提醒我休息", "2026-05-25T12:00:00+08:00"),
        ("5月30日上午九点提醒我复诊", "2026-05-30T09:00:00+08:00"),
        ("2026年5月30日下午三点提醒我复诊", "2026-05-30T15:00:00+08:00"),
        ("下午3点半提醒我喝水", "2026-05-25T15:30:00+08:00"),
    ]
    for text, expected in cases:
        _assert_remind_at(text, expected)


def test_date_without_time_needs_clarification():
    for text, date_text in [
        ("明天提醒我吃药", "明天"),
        ("5月30日提醒我复诊", "5月30日"),
    ]:
        result = parse_chinese_reminder_time(text, now=NOW)
        assert result["success"] is False, result
        assert result["need_clarification"] is True, result
        assert result["missing_field"] == "time", result
        assert result["date_text"] == date_text, result
        assert result["remind_at"] is None, result


def test_unparseable_time_returns_structured_clarification():
    result = parse_chinese_reminder_time("过段时间提醒我", now=NOW)

    assert result["success"] is False, result
    assert result["need_clarification"] is True, result
    assert result["missing_field"] == "time", result
    assert result["reason"], result


def test_parser_can_feed_stage1_store_without_coupling(tmp_path):
    result = parse_chinese_reminder_time("明天早上九点提醒我吃药", now=NOW)
    assert result["success"] is True, result

    store = ReminderStore(tmp_path / "reminders.db")
    reminder = store.create_reminder(
        user_id="user_a",
        title="吃药",
        content="吃药",
        raw_user_input="明天早上九点提醒我吃药",
        remind_at=result["remind_at"],
        priority="high",
        confirm_required=True,
    )

    loaded = store.get_reminder("user_a", reminder.id)
    assert loaded is not None
    assert loaded.remind_at == "2026-05-26T09:00:00+08:00"
    assert loaded.content == "吃药"
