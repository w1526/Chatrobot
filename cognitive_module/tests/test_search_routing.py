import unittest
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import cognitive_module.main as main
import cognitive_module.orchestration.chat_graph as chat_graph_module


class FakeBochaResponse:
    status_code = 200
    text = '{"code": 200, "data": {"webPages": {"value": [{"name": "Bocha result", "url": "https://example.test/r", "snippet": "snippet", "summary": "summary"}]}}}'

    def json(self):
        return {
            "code": 200,
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "Bocha result",
                            "url": "https://example.test/r",
                            "snippet": "snippet",
                            "summary": "summary",
                        }
                    ]
                }
            },
        }


class SearchRoutingTest(unittest.TestCase):
    def test_world_cup_battle_result_question_triggers_search(self):
        yesterday = datetime.now(ZoneInfo("Asia/Shanghai")) - timedelta(days=1)
        yesterday_label = f"{yesterday.year}年{yesterday.month}月{yesterday.day}日"
        decision = main.build_search_decision(
            "chat",
            {},
            "你好，昨天世界杯的战果如何？",
            "你好，昨天世界杯的战果如何？",
        )
        self.assertTrue(decision["need_external_search"])
        self.assertEqual(decision["tool_needed"], "tavily_search")
        self.assertEqual(decision["reason"], "dynamic_fact_search")
        self.assertIn(yesterday_label, str(decision["search_query"]))
        self.assertNotIn("昨天", str(decision["search_query"]))

    def test_esports_result_question_triggers_search(self):
        decision = main.build_search_decision(
            "chat",
            {},
            "昨天的CS比赛PGL阿斯塔纳站中猎鹰对战绿龙，最终谁获得了胜利？",
            "昨天的CS比赛PGL阿斯塔纳站中猎鹰对战绿龙，最终谁获得了胜利？",
        )
        self.assertTrue(decision["need_external_search"])
        self.assertEqual(decision["tool_needed"], "tavily_search")
        self.assertIn("结果", decision["search_query"])
        self.assertEqual(decision["reason"], "dynamic_fact_search")

    def test_recent_event_numeric_question_triggers_search(self):
        decision = main.build_search_decision(
            "chat",
            {},
            "昨天那场发布会最终公布的价格是多少？",
            "昨天那场发布会最终公布的价格是多少？",
        )
        self.assertTrue(decision["need_external_search"])
        self.assertEqual(decision["tool_needed"], "tavily_search")
        self.assertEqual(decision["reason"], "dynamic_fact_search")

    def test_react_tool_router_preserves_policy_exact_date_query(self):
        graph = main.ChatGraph.__new__(main.ChatGraph)
        graph._default_city = "上海"
        state = {
            "intent": "chat",
            "slots": {},
            "user_text": "昨天世界杯的赛果怎么样？",
            "normalized_text": "昨天世界杯的赛果怎么样？",
            "decision_result": {
                "need_tool": True,
                "tool_hint": "tavily_search",
                "tool_type": "tavily_search",
                "tool_name": "web_search",
                "tool_query": "2026年6月30日世界杯赛果",
            },
        }

        routed = graph._tool_router_node(state)

        self.assertEqual(routed["tool_query"], "2026年6月30日世界杯赛果")
        self.assertEqual(routed["tool_router_decision"]["search_query"], "2026年6月30日世界杯赛果")

    def test_iterative_research_starts_with_specific_tool_query(self):
        graph = main.ChatGraph.__new__(main.ChatGraph)
        graph._weather_query_from_state = lambda state: ""
        graph._llm_research_decision = lambda *args, **kwargs: {
            "can_answer": True,
            "answer": "6月30日赛果",
            "confidence": "high",
            "resolved_facts": {},
        }
        calls = []
        old_tavily = chat_graph_module.tavily_search

        def fake_tavily(query, session_id, user_text, max_results=None):
            calls.append(query)
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "6月30日赛果",
                "results": [{"title": "赛果", "url": "https://example.test", "content": "6月30日赛果"}],
            }

        try:
            chat_graph_module.tavily_search = fake_tavily
            graph._run_iterative_research(
                {"session_id": "unit", "user_text": "昨天世界杯的赛果怎么样？", "slots": {}},
                "2026年6月30日世界杯赛果",
            )
        finally:
            chat_graph_module.tavily_search = old_tavily

        self.assertEqual(calls[0], "2026年6月30日世界杯赛果")

    def test_default_iterative_research_budget_is_two_steps(self):
        graph = main.ChatGraph.__new__(main.ChatGraph)
        graph._weather_query_from_state = lambda state: ""
        graph._llm_research_decision = lambda *args, **kwargs: {
            "can_answer": False,
            "next_query": f"继续查 {len(calls) + 1}",
            "resolved_facts": {},
        }
        calls = []
        old_tavily = chat_graph_module.tavily_search

        def fake_tavily(query, session_id, user_text, max_results=None):
            calls.append(query)
            return {
                "ok": True,
                "provider": "bocha",
                "query": query,
                "answer": "",
                "results": [{"title": f"结果{len(calls)}", "url": "https://example.test", "content": "仍缺关键事实"}],
            }

        try:
            chat_graph_module.tavily_search = fake_tavily
            graph._run_iterative_research(
                {"session_id": "unit", "user_text": "昨天世界杯的赛果怎么样？", "slots": {}},
                "昨天世界杯赛果",
            )
        finally:
            chat_graph_module.tavily_search = old_tavily

        self.assertEqual(len(calls), 2)

    def test_tavily_results_are_not_short_circuited_when_answerability_is_low(self):
        graph = main.ChatGraph.__new__(main.ChatGraph)
        state = {
            "session_id": "unit",
            "user_text": "昨天世界杯的赛果怎么样？",
            "intent": "chat",
            "tool_results": {
                "ok": True,
                "tool_type": "tavily_search",
                "answer": "",
                "summary": "1. 赛果: 昨天世界杯赛果：法国4-1挪威，塞内加尔5-0伊拉克。",
                "results": [
                    {
                        "title": "赛果",
                        "url": "https://example.test/scores",
                        "content": "昨天世界杯赛果：法国4-1挪威，塞内加尔5-0伊拉克。",
                    }
                ],
                "answerability": {
                    "can_answer": False,
                    "missing_facts": ["answer"],
                    "stopped_by": "max_research_steps",
                },
            },
        }

        graph._prepare_non_llm_response_draft(state)

        self.assertNotIn("response_draft", state)
        self.assertNotEqual(state.get("final_prompt_skip_reason"), "tavily_unanswerable_fixed_response")


class SearchWebBochaTest(unittest.TestCase):
    def test_search_web_uses_bocha_json_api(self):
        old_api_key = main.TAVILY_API_KEY
        old_get = main.requests.get
        old_post = main.requests.post
        old_trace = main.write_search_trace
        get_attempts = []
        post_attempts = []
        traces = []

        def fake_get(*args, **kwargs):
            get_attempts.append((args, kwargs))
            raise AssertionError("SearXNG HTTP GET must not be called")

        def fake_post(*args, **kwargs):
            post_attempts.append((args, kwargs))
            return FakeBochaResponse()

        try:
            main.TAVILY_API_KEY = "test-key"
            main.requests.get = fake_get
            main.requests.post = fake_post
            main.write_search_trace = traces.append

            result = main.search_web("联网搜索测试", "unit-session", "帮我查一下")
        finally:
            main.TAVILY_API_KEY = old_api_key
            main.requests.get = old_get
            main.requests.post = old_post
            main.write_search_trace = old_trace

        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "bocha")
        self.assertEqual(result["results"][0]["title"], "Bocha result")
        self.assertEqual(result["results"][0]["content"], "summary")
        self.assertEqual(post_attempts[0][0][0], "https://api.bocha.cn/v1/web-search")
        self.assertEqual(post_attempts[0][1]["json"]["query"], "联网搜索测试")
        self.assertEqual(post_attempts[0][1]["json"]["count"], 3)
        self.assertEqual(post_attempts[0][1]["json"]["summary"], True)
        self.assertEqual(post_attempts[0][1]["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(get_attempts, [])

    def test_tavily_search_wrapper_uses_bocha_http(self):
        old_api_key = main.TAVILY_API_KEY
        old_get = main.requests.get
        old_post = main.requests.post
        old_trace = main.write_search_trace
        get_attempts = []
        post_attempts = []
        traces = []

        def fake_get(*args, **kwargs):
            get_attempts.append((args, kwargs))
            raise AssertionError("SearXNG HTTP GET must not be called")

        def fake_post(*args, **kwargs):
            post_attempts.append((args, kwargs))
            return FakeBochaResponse()

        try:
            main.TAVILY_API_KEY = "test-key"
            main.requests.get = fake_get
            main.requests.post = fake_post
            main.write_search_trace = traces.append

            result = main.tavily_search("联网搜索兼容测试", "unit-session", "帮我查一下")
        finally:
            main.TAVILY_API_KEY = old_api_key
            main.requests.get = old_get
            main.requests.post = old_post
            main.write_search_trace = old_trace

        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "bocha")
        self.assertEqual(result["tool_name"], "bocha.web_search")
        self.assertEqual(len(post_attempts), 1)
        self.assertEqual(get_attempts, [])

    def test_missing_bocha_api_key_fails_without_http(self):
        old_api_key = main.TAVILY_API_KEY
        old_post = main.requests.post
        old_trace = main.write_search_trace
        post_attempts = []
        traces = []

        def fake_post(*args, **kwargs):
            post_attempts.append((args, kwargs))
            raise AssertionError("Bocha HTTP must not be called")

        try:
            main.TAVILY_API_KEY = ""
            main.requests.post = fake_post
            main.write_search_trace = traces.append

            result = main.tavily_search("联网搜索失败测试", "unit-session", "帮我查一下")
        finally:
            main.TAVILY_API_KEY = old_api_key
            main.requests.post = old_post
            main.write_search_trace = old_trace

        self.assertFalse(result["ok"])
        self.assertEqual(result["provider"], "bocha")
        self.assertIn("BOCHA_API_KEY missing", result["error"])
        self.assertEqual(post_attempts, [])

    def test_health_reports_bocha_without_fallback(self):
        health_globals = main.health.__globals__
        old_api_key = health_globals["TAVILY_API_KEY"]
        old_check_service = main.check_service
        old_weather_status = main.chat_graph.weather_cache_status
        old_memory_health = main.chat_graph.memory_health
        try:
            health_globals["TAVILY_API_KEY"] = "test-key"
            main.check_service = lambda *args, **kwargs: {"ok": True}
            main.chat_graph.weather_cache_status = lambda: {"enabled": False}
            main.chat_graph.memory_health = lambda: {"ok": True}

            data = main.health()
        finally:
            health_globals["TAVILY_API_KEY"] = old_api_key
            main.check_service = old_check_service
            main.chat_graph.weather_cache_status = old_weather_status
            main.chat_graph.memory_health = old_memory_health

        self.assertEqual(data["search"]["provider"], "bocha")
        self.assertTrue(data["search"]["configured"])
        self.assertEqual(data["search"]["fallback"], "none")
        self.assertEqual(data["mcp_content"]["provider"], "bocha")

    def test_search_node_reports_bocha_tool_name(self):
        graph = main.ChatGraph.__new__(main.ChatGraph)
        graph._weather_query_from_state = lambda state: ""
        graph._run_iterative_research = lambda state, query: {
            "payload": {
                "ok": True,
                "provider": "bocha",
                "query": query,
                "answer": "搜索摘要",
                "results": [{"title": "Bocha result", "url": "https://example.test", "content": "summary"}],
            },
            "answerability": {"can_answer": True, "answer": "搜索摘要", "stopped_by": "answerable"},
            "research_trace": [{"step_index": 1}],
            "evidence_items": [],
            "resolved_facts": {},
            "missing_facts": [],
        }
        graph._append_react_trace = lambda *args, **kwargs: None

        state = {"session_id": "unit", "user_text": "查新闻", "tool_query": "查新闻"}

        out = graph._tavily_search_node(state)

        self.assertEqual(out["mcp_result"]["provider"], "bocha")
        self.assertEqual(out["mcp_result"]["tool_name"], "bocha.web_search")


if __name__ == "__main__":
    unittest.main()
