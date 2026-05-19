import unittest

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


if __name__ == "__main__":
    unittest.main()
