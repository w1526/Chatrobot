from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from memory.memory_extractor import MemoryExtractor
from tools.react_tool_router import route_react_tool
from tools.reminder_time_parser import parse_chinese_reminder_time


NOW = datetime(2026, 5, 25, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))


MCP_TOOL_CASES = [
    {
        "id": "mcp_weather_sichuan_luoyu",
        "category": "mcp_tool",
        "user_input": "成都今天落雨不，天气咋样？",
        "pre_memory": [],
        "expected_trigger_module": "weather: tavily_search 或 mcp_content.weather",
        "expected_result": "触发天气/实时检索工具，查询城市为成都；回答应包含天气或降雨相关结果。",
        "route_assertion": {"tool_type": "tavily_search", "tool_name": "tavily.search"},
    },
    {
        "id": "mcp_news_elder_policy",
        "category": "mcp_tool",
        "user_input": "最近养老政策新闻给我摆一下",
        "pre_memory": [],
        "expected_trigger_module": "news: tavily_search 或 mcp_content.news",
        "expected_result": "触发新闻/实时检索工具，围绕养老政策返回新闻摘要，不写入长期记忆。",
        "route_assertion": {"tool_type": "tavily_search", "tool_name": "tavily.search"},
    },
    {
        "id": "mcp_music_direct",
        "category": "mcp_tool",
        "user_input": "给我放一首舒缓的音乐",
        "pre_memory": [],
        "expected_trigger_module": "mcp_content.content.music",
        "expected_result": "触发音乐内容工具，返回舒缓音乐推荐或播放计划；该请求不应被保存为偏好记忆。",
        "route_assertion": {"tool_type": "mcp_content", "tool_name": "content.music"},
    },
    {
        "id": "mcp_story_sichuan_baige",
        "category": "mcp_tool",
        "user_input": "摆个故事给我听",
        "pre_memory": [],
        "expected_trigger_module": "mcp_content.content.story",
        "expected_result": "触发故事工具，返回适合陪伴场景的故事内容。",
        "route_assertion": {"tool_type": "mcp_content", "tool_name": "content.story"},
    },
    {
        "id": "mcp_health_sichuan_naokehunk",
        "category": "mcp_tool",
        "user_input": "脑壳昏，给我讲点健康科普",
        "pre_memory": [],
        "expected_trigger_module": "mcp_content.content.health_knowledge",
        "expected_result": "触发健康科普工具，给出非诊断性健康科普，并提示严重症状及时就医。",
        "route_assertion": {"tool_type": "mcp_content", "tool_name": "content.health_knowledge"},
    },
    {
        "id": "mcp_reminder_health",
        "category": "mcp_tool",
        "user_input": "明儿早上九点提醒我量血压",
        "pre_memory": [],
        "expected_trigger_module": "action_executor.mcp_reminder.create",
        "expected_result": "触发提醒工具，创建健康类高优先级提醒；时间应解析为明天早上九点。",
        "route_assertion": {"tool_type": "action_executor", "tool_name": "action.execute"},
    },
    {
        "id": "mcp_reminder_followup_visit",
        "category": "mcp_tool",
        "user_input": "后儿下午三点提醒我复诊",
        "pre_memory": [],
        "expected_trigger_module": "action_executor.mcp_reminder.create",
        "expected_result": "触发提醒工具，创建后天下午三点复诊提醒；健康相关提醒应带更高优先级或确认要求。",
        "route_assertion": {"tool_type": "action_executor", "tool_name": "action.execute"},
    },
]


MEMORY_CASES = [
    {
        "id": "memory_write_profile_preference",
        "category": "memory",
        "user_input": "我现在住在成都，喜欢听川剧。",
        "pre_memory": [],
        "expected_trigger_module": "memory.write",
        "expected_result": "写入常住城市成都和音乐偏好川剧两条长期记忆。",
    },
    {
        "id": "memory_retrieve_city",
        "category": "memory",
        "user_input": "我住哪个城市？",
        "pre_memory": ["用户现在住在成都"],
        "expected_trigger_module": "memory.retrieve",
        "expected_result": "检索到常住城市成都；若命中多条地点记忆，应优先使用最新且置信度最高的记录。",
    },
    {
        "id": "memory_update_city",
        "category": "memory",
        "user_input": "我现在搬到重庆住了",
        "pre_memory": ["用户现在住在成都"],
        "expected_trigger_module": "memory.update",
        "expected_result": "将常住城市更新为重庆；旧的成都记录应被标记为过期或降低优先级，避免同时作为当前城市使用。",
    },
    {
        "id": "memory_conflict_music_preference",
        "category": "memory",
        "user_input": "我不爱听川剧了，最近更喜欢舒缓的老歌",
        "pre_memory": ["用户喜欢听川剧"],
        "expected_trigger_module": "memory.conflict_resolve",
        "expected_result": "识别偏好冲突，保留历史信息但当前音乐偏好应更新为舒缓老歌。",
    },
    {
        "id": "memory_missing_preference",
        "category": "memory",
        "user_input": "你晓得我喜欢啥子音乐不？",
        "pre_memory": [],
        "expected_trigger_module": "memory.retrieve_missing",
        "expected_result": "检索不到偏好时应明确说明暂未记住，不编造音乐偏好，并可追问用户是否要补充。",
    },
]


MCP_MEMORY_LINK_CASES = [
    {
        "id": "link_weather_by_residence",
        "category": "mcp_memory_link",
        "user_input": "落雨不？帮我按常住城市查天气",
        "pre_memory": ["用户现在住在成都"],
        "expected_trigger_module": "memory.retrieve + weather",
        "expected_result": "先检索常住城市成都，再触发天气工具查询成都天气/降雨。",
        "route_assertion": {"tool_type": "tavily_search", "tool_name": "tavily.search"},
    },
    {
        "id": "link_music_by_preference",
        "category": "mcp_memory_link",
        "user_input": "给我放点我喜欢的音乐",
        "pre_memory": ["用户比较喜欢舒缓的音乐"],
        "expected_trigger_module": "memory.retrieve + mcp_content.content.music",
        "expected_result": "先检索音乐偏好，再触发音乐工具，优先推荐舒缓音乐。",
        "route_assertion": {"tool_type": "mcp_content", "tool_name": "content.music"},
    },
    {
        "id": "link_health_habit_to_reminder",
        "category": "mcp_memory_link",
        "user_input": "按我平时习惯，明儿提醒我量血压",
        "pre_memory": ["用户每天早上八点量血压"],
        "expected_trigger_module": "memory.retrieve + action_executor.mcp_reminder.create",
        "expected_result": "先检索健康习惯，再创建明天早上八点量血压提醒；健康提醒应为高优先级。",
        "route_assertion": {"tool_type": "action_executor", "tool_name": "action.execute"},
    },
]


ALL_CASES = MCP_TOOL_CASES + MEMORY_CASES + MCP_MEMORY_LINK_CASES
REQUIRED_FIELDS = {"user_input", "pre_memory", "expected_trigger_module", "expected_result"}


def test_all_function_cases_include_required_fields():
    assert len(ALL_CASES) >= 12
    for case in ALL_CASES:
        missing = REQUIRED_FIELDS - set(case)
        assert not missing, f"{case.get('id', '<missing id>')} missing {missing}"
        assert isinstance(case["user_input"], str) and case["user_input"].strip()
        assert isinstance(case["pre_memory"], list)
        assert isinstance(case["expected_trigger_module"], str) and case["expected_trigger_module"].strip()
        assert isinstance(case["expected_result"], str) and case["expected_result"].strip()


def test_case_matrix_covers_required_tools_memory_ops_and_dialect():
    modules = "\n".join(case["expected_trigger_module"] for case in ALL_CASES)
    inputs = "\n".join(case["user_input"] for case in ALL_CASES)

    for required in ("weather", "news", "music", "story", "health_knowledge", "mcp_reminder"):
        assert required in modules
    for required in ("memory.write", "memory.retrieve", "memory.update", "memory.conflict_resolve", "memory.retrieve_missing"):
        assert required in modules
    for dialect in ("明儿", "后儿", "摆个故事", "脑壳昏", "落雨不"):
        assert dialect in inputs


@pytest.mark.parametrize(
    "case",
    [case for case in ALL_CASES if "route_assertion" in case],
    ids=lambda case: case["id"],
)
def test_current_router_matches_automated_mcp_cases(case):
    plan = route_react_tool({"normalized_text": case["user_input"], "slots": {}})
    expected = case["route_assertion"]
    assert plan["need_tool"] is True, plan
    assert plan["tool_type"] == expected["tool_type"], plan
    assert plan["tool_name"] == expected["tool_name"], plan


def test_memory_extractor_supports_write_and_missing_memory_baselines():
    extractor = MemoryExtractor()
    written = extractor.extract("我现在住在成都，喜欢听川剧。", "")
    contents = {item["content"] for item in written}

    assert "用户现在住在成都" in contents
    assert "用户喜欢听川剧" in contents
    assert extractor.extract("你晓得我喜欢啥子音乐不？", "") == []


@pytest.mark.xfail(
    reason="当前提醒时间解析尚未把四川话“明儿/后儿”归一为明天/后天；该契约样例用于记录待补齐能力。",
    strict=True,
)
@pytest.mark.parametrize(
    ("text", "expected_remind_at"),
    [
        ("明儿早上九点提醒我量血压", "2026-05-26T09:00:00+08:00"),
        ("后儿下午三点提醒我复诊", "2026-05-27T15:00:00+08:00"),
    ],
)
def test_sichuan_relative_day_reminder_parser_contract(text, expected_remind_at):
    parsed = parse_chinese_reminder_time(text, now=NOW)
    assert parsed["success"] is True
    assert parsed["remind_at"] == expected_remind_at
