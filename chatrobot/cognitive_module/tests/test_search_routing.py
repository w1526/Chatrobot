import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import cognitive_module.main as main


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

    def test_tonight_esports_schedule_question_triggers_search(self):
        decision = main.build_search_decision(
            "chat",
            {},
            "今天晚上无畏契约的两场比赛分别是谁打谁",
            "今天晚上无畏契约的两场比赛分别是谁打谁",
        )
        self.assertTrue(decision["need_external_search"])
        self.assertEqual(decision["tool_needed"], "tavily_search")
        self.assertEqual(decision["reason"], "dynamic_fact_search")
        self.assertIn("无畏契约", decision["search_query"])

    def test_relative_day_search_query_is_enriched_with_absolute_date_and_original_text(self):
        now = datetime(2026, 6, 15, 17, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        user_text = "昨天无畏契约伦敦大师赛的两场比赛都是谁打谁，结果是什么"
        query = main.enrich_search_query_with_time_focus(
            "Valorant London Masters yesterday matches results",
            user_text,
            now=now,
        )

        self.assertIn(user_text, query)
        self.assertIn("2026-06-14", query)
        self.assertIn("2026年6月14日", query)
        self.assertIn("6月14日", query)

    def test_relative_day_requires_matching_temporal_evidence(self):
        now = datetime(2026, 6, 15, 17, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
        focus = main.resolve_relative_date_focus("昨天那场发布会最终公布的价格是多少？", now=now)

        self.assertEqual(focus["iso_date"], "2026-06-14")
        self.assertFalse(main.evidence_supports_time_focus([{"content": "6月9日发布了价格。"}], focus))
        self.assertTrue(main.evidence_supports_time_focus([{"content": "2026年6月14日发布了价格。"}], focus))


if __name__ == "__main__":
    unittest.main()
