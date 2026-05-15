import unittest

import cognitive_module.main as main


class FakeResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def json(self):
        return {
            "status": "success",
            "message": "ok",
            "mode": "soulx_flashhead_2d",
            "video_url": "/outputs/demo.mp4",
            "animation_data": {"talking": True},
        }


class DigitalHumanIntegrationTest(unittest.TestCase):
    def test_face_upload_accepts_octet_stream_jpeg(self):
        image_bytes = b"\xff\xd8\xff\xe0" + b"jpeg-bytes" + b"\xff\xd9"

        ext = main.validate_digital_human_face(
            "微信图片_20260515_105.jpg",
            "application/octet-stream",
            image_bytes,
        )

        self.assertEqual(ext, ".jpg")

    def test_browser_fallback_when_client_disabled(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = False
            state = {
                "session_id": "u1",
                "response": "你好",
                "emotion": "neutral",
                "tts_audio_url": "/audio/a.wav",
                "tts_audio_urls": ["/audio/a.wav"],
            }
            out = main._generate_digital_human(state)
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
        self.assertTrue(out["ok"])
        self.assertEqual(out["status"], "browser_fallback")
        self.assertFalse(out["real_request_sent"])

    def test_calls_vision_service_and_returns_video_url(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_post = main.requests.post
        captured = {}

        def fake_post(url, json, timeout):
            captured["url"] = url
            captured["json"] = json
            captured["timeout"] = timeout
            return FakeResponse()

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.requests.post = fake_post
            state = {
                "session_id": "u1",
                "response": "你好",
                "emotion": "positive",
                "tts_audio_url": "/audio/a.wav",
                "tts_audio_urls": ["/audio/a.wav", "/audio/b.wav"],
            }
            out = main._generate_digital_human(state)
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
        self.assertTrue(out["ok"])
        self.assertEqual(out["video_url"], "/outputs/demo.mp4")
        self.assertEqual(captured["json"]["audio_urls"], ["/audio/a.wav", "/audio/b.wav"])
        self.assertEqual(captured["json"]["emotion"], "positive")


if __name__ == "__main__":
    unittest.main()
