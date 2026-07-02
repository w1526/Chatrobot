import unittest

import cognitive_module.main as main


class FakeTavilyResponse:
    status_code = 200
    text = '{"answer": "ok", "results": []}'

    def json(self):
        return {"answer": "ok", "results": []}


class SearchRoutingTest(unittest.TestCase):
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


class TavilySearchRetryTest(unittest.TestCase):
    def test_retries_transient_ssl_errors_before_returning_success(self):
        old_key = main.TAVILY_API_KEY
        old_post = main.requests.post
        old_trace = main.write_search_trace
        old_backoff = main.TAVILY_RETRY_BACKOFF_SECONDS
        attempts = []
        traces = []

        def fake_post(*args, **kwargs):
            attempts.append((args, kwargs))
            if len(attempts) < 3:
                raise main.requests.exceptions.SSLError("temporary TLS EOF")
            return FakeTavilyResponse()

        try:
            main.TAVILY_API_KEY = "unit-test-key"
            main.requests.post = fake_post
            main.write_search_trace = traces.append
            main.TAVILY_RETRY_BACKOFF_SECONDS = 0

            result = main.tavily_search("联网搜索重试测试", "unit-session", "帮我查一下")
        finally:
            main.TAVILY_API_KEY = old_key
            main.requests.post = old_post
            main.write_search_trace = old_trace
            main.TAVILY_RETRY_BACKOFF_SECONDS = old_backoff

        self.assertTrue(result["ok"])
        self.assertEqual(result["answer"], "ok")
        self.assertEqual(len(attempts), 3)

    def test_returns_error_after_retry_attempts_are_exhausted(self):
        old_key = main.TAVILY_API_KEY
        old_post = main.requests.post
        old_trace = main.write_search_trace
        old_backoff = main.TAVILY_RETRY_BACKOFF_SECONDS
        attempts = []
        traces = []

        def fake_post(*args, **kwargs):
            attempts.append((args, kwargs))
            raise main.requests.exceptions.SSLError("persistent TLS EOF")

        try:
            main.TAVILY_API_KEY = "unit-test-key"
            main.requests.post = fake_post
            main.write_search_trace = traces.append
            main.TAVILY_RETRY_BACKOFF_SECONDS = 0

            result = main.tavily_search("联网搜索失败测试", "unit-session", "帮我查一下")
        finally:
            main.TAVILY_API_KEY = old_key
            main.requests.post = old_post
            main.write_search_trace = old_trace
            main.TAVILY_RETRY_BACKOFF_SECONDS = old_backoff

        self.assertFalse(result["ok"])
        self.assertIn("persistent TLS EOF", result["error"])
        self.assertEqual(len(attempts), 3)


if __name__ == "__main__":
    unittest.main()
