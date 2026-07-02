import unittest

from cognitive_module.dialect_normalizer import infer_text_emotion, normalize_sichuan_text
from cognitive_module.graph import ChatGraph


class EmotionModuleTest(unittest.TestCase):
    def test_text_emotion_detects_negative_sichuan_health_words(self):
        self.assertEqual(infer_text_emotion("我今天胸口闷，心头有点烦", "neutral"), "negative")

    def test_text_emotion_keeps_sensevoice_positive_when_text_is_neutral(self):
        self.assertEqual(infer_text_emotion("要得，帮我看看天气", "positive"), "positive")

    def test_text_emotion_can_override_audio_preset_when_user_is_explicitly_negative(self):
        graph = ChatGraph.__new__(ChatGraph)
        state = {
            "raw_user_text": "我不开心，睡不着",
            "normalized_text": "我不开心，睡不着",
            "emotion_preset": "positive",
        }
        result = graph._emotion_node(state)
        self.assertEqual(result["emotion"], "negative")
        self.assertEqual(result["emotion_result"]["source"], "text_lexicon")

    def test_dialect_normalization_feeds_emotion_lexicon(self):
        normalized = normalize_sichuan_text("我晓得，今天不舒服，莫得精神")
        self.assertIn("知道", normalized)
        self.assertIn("没有", normalized)
        self.assertEqual(infer_text_emotion(normalized), "negative")


if __name__ == "__main__":
    unittest.main()
