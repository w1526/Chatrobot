from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from tools.action_executor import ActionExecutor
from tools.react_tool_router import route_react_tool
from tools.reminder_session_state import ReminderSessionState
from tools.reminder_store import ReminderStore
from tools.reminder_tool import ReminderTool


NOW = datetime(2026, 5, 25, 10, 0, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


def _tool(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    state = ReminderSessionState()
    return ReminderTool(store=store, state=state), store, state


def _executor(tool):
    return ActionExecutor(reminder_tool=tool)


def test_create_reminder_through_action_executor(tmp_path):
    tool, store, _state = _tool(tmp_path)
    result = _executor(tool).execute(
        {
            "user_id": "user_a",
            "session_id": "session_a",
            "intent": "reminder_create",
            "normalized_text": "明天早上九点提醒我吃药",
        }
    )

    assert result["action_type"] == "mcp_reminder", result
    assert result["action"] == "create", result
    assert result["success"] is True, result
    assert "2026年5月26日09点00分" in result["message_hint"], result
    reminders = store.query_reminders("user_a")
    assert len(reminders) == 1
    assert reminders[0].remind_at == "2026-05-26T09:00:00+08:00"
    assert reminders[0].priority == "high"
    assert reminders[0].confirm_required is True


def test_multiturn_clarification_create_query_and_cancel(tmp_path):
    tool, store, state = _tool(tmp_path)

    first = tool.execute(
        "dispatch_text",
        {"user_id": "user_a", "session_id": "session_a", "text": "明天提醒我吃药", "now": NOW},
    )
    assert first["success"] is True, first
    assert first["reason"] == "missing_time", first
    assert state.get_pending_clarification("user_a", "session_a")["content"] == "吃药"

    second = tool.execute(
        "dispatch_text",
        {"user_id": "user_a", "session_id": "session_a", "text": "早上九点", "now": NOW},
    )
    assert second["success"] is True, second
    assert second["action"] == "handle_clarification", second
    assert state.get_pending_clarification("user_a", "session_a") is None

    query = tool.execute(
        "dispatch_text",
        {"user_id": "user_a", "session_id": "session_a", "text": "明天有什么提醒？", "now": NOW},
    )
    assert query["success"] is True, query
    assert query["data"]["count"] == 1, query
    assert query["reminders"][0]["content"] == "吃药"

    cancel = tool.execute(
        "dispatch_text",
        {"user_id": "user_a", "session_id": "session_a", "text": "取消明天吃药提醒", "now": NOW},
    )
    assert cancel["success"] is True, cancel
    reminder_id = cancel["reminders"][0]["id"]
    assert store.get_reminder("user_a", reminder_id).status == "cancelled"


def test_relative_class_reminder_returns_chinese_message_hint(tmp_path):
    tool, store, _state = _tool(tmp_path)
    result = tool.execute(
        "dispatch_text",
        {"user_id": "user_a", "session_id": "session_a", "text": "十分钟后我有节课要上，记得提醒我", "now": NOW},
    )

    assert result["success"] is True, result
    assert result["action"] == "create", result
    assert "好的，我会在" in result["message_hint"]
    assert "有节课要上" in result["message_hint"]
    assert "You have" not in result["message_hint"]
    reminders = store.query_reminders("user_a")
    assert reminders[0].remind_at == "2026-05-25T10:10:00+08:00"


def test_due_check_completion_silent_and_repeat_suppression(tmp_path):
    tool, store, state = _tool(tmp_path)
    due = store.create_reminder(
        "user_a",
        "吃药提醒",
        "吃药",
        "提醒我吃药",
        (NOW - timedelta(minutes=1)).isoformat(),
        priority="high",
        confirm_required=True,
    )

    check = tool.execute("check_due", {"user_id": "user_a", "session_id": "session_a", "now": NOW})
    assert check["should_speak"] is True, check
    assert store.get_reminder("user_a", due.id).status == "triggered"
    assert state.get_recent_triggered_reminder("user_a", "session_a")["reminder_id"] == due.id

    repeat = tool.execute("check_due", {"user_id": "user_a", "session_id": "session_a", "now": NOW + timedelta(minutes=5)})
    assert repeat["should_speak"] is False, repeat

    done = tool.execute("dispatch_text", {"user_id": "user_a", "session_id": "session_a", "text": "吃过了", "now": NOW})
    assert done["success"] is True, done
    assert store.get_reminder("user_a", due.id).status == "done"


def test_future_reminder_startup_and_due_checks_are_silent(tmp_path):
    tool, store, _state = _tool(tmp_path)
    store.create_reminder(
        "user_a",
        "喝水提醒",
        "喝水",
        "明天提醒我喝水",
        (NOW + timedelta(days=1)).isoformat(),
    )

    startup = tool.execute("startup_check", {"user_id": "user_a", "session_id": "session_a", "now": NOW})
    due = tool.execute("check_due", {"user_id": "user_a", "session_id": "session_a", "now": NOW})

    assert startup["should_speak"] is False, startup
    assert due["should_speak"] is False, due


def test_router_keeps_normal_chat_and_existing_weather_tool_paths():
    normal = route_react_tool({"normalized_text": "今天真不错，我们聊聊天"})
    weather = route_react_tool({"normalized_text": "上海今天天气怎么样", "slots": {"city": "上海"}})
    reminder = route_react_tool({"normalized_text": "明天早上九点提醒我吃药", "intent": "reminder_create"})
    reminder_query = route_react_tool({"normalized_text": "明天有什么提醒？", "intent": "chat"})
    reminder_cancel = route_react_tool({"normalized_text": "取消明天吃药提醒", "intent": "cancel"})
    reminder_done = route_react_tool({"normalized_text": "吃过了", "intent": "chat"})

    assert normal["need_tool"] is False, normal
    assert weather["tool_type"] in {"mcp_content", "tavily_search"}, weather
    assert reminder["tool_type"] == "action_executor", reminder
    assert reminder_query["tool_type"] == "action_executor", reminder_query
    assert reminder_cancel["tool_type"] == "action_executor", reminder_cancel
    assert reminder_done["tool_type"] == "action_executor", reminder_done
