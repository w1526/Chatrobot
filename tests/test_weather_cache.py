from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SCOPEMEM_PROFILE", "balanced")


import cognitive_module.main as main  # noqa: E402
from cognitive_module.main import WeatherCache  # noqa: E402
from cognitive_module.orchestration import chat_graph as chat_graph_module  # noqa: E402


def test_weather_cache_formats_zero_weather_code_as_clear(tmp_path):
    cache = WeatherCache(tmp_path / "weather_cache.json")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    hour_label = now.strftime("%Y-%m-%dT%H:00")
    day_label = now.strftime("%Y-%m-%d")
    item = {
        "city": "上海",
        "provider": "open-meteo",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "coords": {"timezone": "Asia/Shanghai"},
        "raw": {
            "hourly": {
                "time": [hour_label],
                "temperature_2m": [26],
                "relative_humidity_2m": [52],
                "precipitation_probability": [2],
                "precipitation": [0],
                "weather_code": [0],
                "wind_speed_10m": [10.1],
            },
            "daily": {
                "time": [day_label],
                "temperature_2m_max": [30],
                "temperature_2m_min": [18],
                "precipitation_probability_max": [2],
                "weather_code": [0],
            },
        },
    }

    result = cache._format_lookup(item, "today")

    assert result is not None
    assert "晴" in result["answer"]
    assert "天气未知" not in result["answer"]


def test_weather_search_decision_prefers_local_cache_for_three_day_window():
    for date_key in ("today", "tomorrow", "day_after_tomorrow", "after_tomorrow"):
        decision = main.build_search_decision(
            "weather_query",
            {"city": "上海", "date": date_key},
            "上海天气怎么样",
            "上海天气怎么样",
        )

        assert decision["need_external_search"] is True
        assert decision["tool_needed"] == "weather_lookup"
        assert decision["reason"] == "weather_query"

    future = main.build_search_decision(
        "weather_query",
        {"city": "上海", "date": "next_week"},
        "下周上海天气怎么样",
        "下周上海天气怎么样",
    )

    assert future["tool_needed"] == "tavily_search"


def test_weather_date_key_keeps_day_after_tomorrow_aliases():
    assert main._weather_date_key("day_after_tomorrow") == "after_tomorrow"
    assert main._weather_date_key("after_tomorrow") == "after_tomorrow"
    assert main._weather_date_key("后天") == "after_tomorrow"


def test_weather_startup_prefetch_forces_fresh_remote_refresh(monkeypatch, tmp_path):
    cache = WeatherCache(tmp_path / "weather_cache.json")
    calls = []

    def fake_refresh_city(city, force=False):
        calls.append((city, force))
        return {"city": city}

    class ImmediateThread:
        def __init__(self, target, args=(), name="", daemon=False):
            self.target = target
            self.args = args
            self.name = name
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(cache, "refresh_city", fake_refresh_city)
    monkeypatch.setattr(main.threading, "Thread", ImmediateThread)

    cache.start_prefetch(["上海", "成都"])

    assert calls == [("上海", True), ("成都", True)]


def test_mcp_weather_node_uses_local_cache_for_after_tomorrow(monkeypatch):
    graph = object.__new__(main.ChatGraph)
    graph._default_city = "上海"

    class StubWeatherCache:
        def __init__(self):
            self.lookups = []

        def lookup(self, city, date_key="today"):
            self.lookups.append((city, date_key))
            return {
                "ok": True,
                "provider": "local_weather_cache",
                "query": f"{city} {date_key} weather",
                "answer": f"{city}后天天气晴，适合短时间出门。",
                "results": [
                    {
                        "title": f"{city}后天天气",
                        "url": "local://weather-cache",
                        "content": f"{city}后天天气晴。",
                    }
                ],
                "cache": {"hit": True},
            }

    cache = StubWeatherCache()
    graph._weather_cache = cache

    tavily_calls = []

    def fake_tavily(query, session_id, user_text, max_results=None):
        tavily_calls.append((query, session_id, user_text, max_results))
        return {
            "ok": True,
            "provider": "tavily",
            "answer": "不应该调用 Tavily",
            "results": [{"title": "tavily", "content": "fallback"}],
        }

    monkeypatch.setattr(chat_graph_module, "tavily_search", fake_tavily)
    state = {
        "session_id": "weather-cache-after-tomorrow",
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "day_after_tomorrow"},
        "user_text": "上海后天天气怎么样",
        "normalized_text": "查询上海后天天气",
        "tool_router_decision": {
            "need_external_search": True,
            "tool_needed": "weather_lookup",
            "search_query": "上海后天天气预报",
            "reason": "weather_query",
        },
        "route": [],
    }

    out = graph._mcp_content_node(state)

    assert cache.lookups == [("上海", "after_tomorrow")]
    assert tavily_calls == []
    assert out["tool_results"]["provider"] == "local_weather_cache"
    assert out["tool_results"]["cache"]["hit"] is True


def test_decision_center_rescues_weather_query_when_policy_says_chat(monkeypatch):
    graph = object.__new__(main.ChatGraph)
    graph._session_working_context = {}

    def fake_dialogue_json(prompt, phase):
        if phase == "dialogue_policy":
            return (
                {
                    "next_action": "respond",
                    "dialogue_act": "chat",
                    "confidence": "high",
                    "reason": "unit test simulates policy miss",
                },
                "{}",
                "fake",
            )
        return ({"verdict": "approve", "reason": "approve policy miss"}, "{}", "fake")

    monkeypatch.setattr(graph, "_call_dialogue_json", fake_dialogue_json)
    state = {
        "session_id": "weather-policy-rescue",
        "user_text": "上海后天天气怎么样",
        "normalized_text": "上海后天天气怎么样",
        "emotion": "neutral",
        "slots": {},
        "route": [],
    }

    out = graph._llm_decision_center_node(state)

    assert out["intent"] == "weather_query"
    assert out["slots"]["city"] == "上海"
    assert out["slots"]["date"] == "day_after_tomorrow"
    assert out["need_tool"] is True
    assert out["tool_hint"] == "weather_lookup"
    assert out["decision_result"]["next_action"] == "use_tool"
