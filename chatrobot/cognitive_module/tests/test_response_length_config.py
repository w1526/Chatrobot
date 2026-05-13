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


if __name__ == "__main__":
    unittest.main()
