import unittest

import cognitive_module.main as main


class ResponseLengthConfigTest(unittest.TestCase):
    def test_prompt_contains_configured_response_length_limits(self):
        old_chars = main.LLM_RESPONSE_MAX_CHARS
        old_sentences = main.LLM_RESPONSE_MAX_SENTENCES
        try:
            main.LLM_RESPONSE_MAX_CHARS = 90
            main.LLM_RESPONSE_MAX_SENTENCES = 2
            prompt = main.chat_graph._build_prompt(
                {
                    "session_id": "u1",
                    "emotion": "neutral",
                    "normalized_text": "帮我推荐晚饭",
                    "intent": "chat",
                    "slots": {},
                    "risk_level": "low",
                    "units_alerts": [],
                    "memory_retrieved": [],
                    "mcp_context": "",
                    "action_result": "无",
                },
                "2026-05-13 12:00:00",
                "",
                "帮我推荐晚饭",
                "帮我推荐晚饭",
            )
        finally:
            main.LLM_RESPONSE_MAX_CHARS = old_chars
            main.LLM_RESPONSE_MAX_SENTENCES = old_sentences

        self.assertIn("回复长度控制", prompt)
        self.assertIn("2 句以内", prompt)
        self.assertIn("约 90 个中文字符以内", prompt)

    def test_story_prompt_uses_longer_story_length_policy(self):
        prompt = main.chat_graph._build_prompt(
            {
                "session_id": "u1",
                "emotion": "neutral",
                "normalized_text": "给我讲个适合老人听的小故事，轻松一点",
                "intent": "content_request",
                "slots": {"content_type": "story"},
                "risk_level": "low",
                "units_alerts": [],
                "memory_retrieved": [],
                "mcp_context": "",
                "action_result": "无",
            },
            "2026-05-13 12:00:00",
            "",
            "给我讲个适合老人听的小故事，轻松一点",
            "给我讲个适合老人听的小故事，轻松一点",
        )

        self.assertIn("这是讲故事请求", prompt)
        self.assertIn("约 350-600 个中文字符", prompt)
        self.assertIn("不要只给故事简介", prompt)

    def test_weather_prompt_uses_short_spoken_answer_policy(self):
        prompt = main.chat_graph._build_prompt(
            {
                "session_id": "u1",
                "emotion": "neutral",
                "normalized_text": "今天上海天气怎么样",
                "intent": "weather_query",
                "slots": {},
                "risk_level": "low",
                "units_alerts": [],
                "memory_retrieved": [],
                "mcp_context": "",
                "action_result": "无",
            },
            "2026-05-13 12:00:00",
            "",
            "今天上海天气怎么样",
            "今天上海天气怎么样",
        )

        self.assertIn("这是天气查询", prompt)
        self.assertIn("约 70-120 个中文字符", prompt)

    def test_greeting_prompt_uses_brief_policy(self):
        prompt = main.chat_graph._build_prompt(
            {
                "session_id": "u1",
                "emotion": "neutral",
                "normalized_text": "请用一句话打个招呼",
                "intent": "chat",
                "slots": {},
                "risk_level": "low",
                "units_alerts": [],
                "memory_retrieved": [],
                "mcp_context": "",
                "action_result": "无",
            },
            "2026-05-13 12:00:00",
            "",
            "请用一句话打个招呼",
            "请用一句话打个招呼",
        )

        self.assertIn("这是寒暄/打招呼", prompt)
        self.assertIn("约 30-70 个中文字符", prompt)

    def test_tts_does_not_truncate_by_default(self):
        long_text = "第一句话完整播报。第二句话也完整播报。" * 20
        self.assertFalse(main.TTS_SPEAK_SUMMARY_ONLY)
        self.assertEqual(main._summarize_text_for_tts(long_text, 80), long_text)

    def test_story_memory_window_filters_previous_generated_story(self):
        window = main.chat_graph._compose_memory_window(
            "story-unit",
            "给我讲个适合老人听的小故事",
            [
                "用户: 给我讲个适合老人听的小故事",
                "助手: 好的，我给您讲个轻松的小故事。从前有个小镇，每天都有温暖的阳光和友好的邻居。",
                "用户: 我喜欢花",
                "助手: 我记住了，您喜欢花。",
            ],
            trace_phase="unit",
        )

        joined = "\n".join(window)
        self.assertNotIn("从前有个小镇", joined)
        self.assertIn("我喜欢花", joined)


if __name__ == "__main__":
    unittest.main()
