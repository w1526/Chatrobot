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


class FakeSegmentResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self, segment_index=0, ok=True):
        self.segment_index = segment_index
        self.ok = ok

    def json(self):
        if not self.ok:
            return {
                "status": "error",
                "message": f"segment {self.segment_index} failed",
                "mode": "soulx_flashhead_2d",
            }
        return {
            "status": "success",
            "message": "segment ok",
            "mode": "soulx_flashhead_2d",
            "video_url": f"/outputs/u1_turn0001_seg{self.segment_index:04d}.mp4",
            "details": {"segment_index": self.segment_index},
        }


class FakeFlashHeadStartResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def json(self):
        return {
            "ok": True,
            "status": "success",
            "message": "session ok",
            "mode": "soulx_flashhead_2d",
            "session_id": "u1_turn0001",
        }


class FakeFlashHeadChunkResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def __init__(self, segment_index=0, ok=True):
        self.segment_index = segment_index
        self.ok = ok

    def json(self):
        if not self.ok:
            return {
                "ok": False,
                "status": "error",
                "message": f"chunk {self.segment_index} failed",
                "mode": "soulx_flashhead_2d",
            }
        return {
            "ok": True,
            "status": "success",
            "message": "chunk ok",
            "mode": "soulx_flashhead_2d",
            "video_chunk_url": f"/outputs/flashhead_sessions/u1_turn0001/chunk_{self.segment_index:04d}.mp4",
            "details": {"chunk_index": self.segment_index},
        }


class FakeFlashHeadFinishResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def json(self):
        return {
            "ok": True,
            "status": "finished",
            "message": "finished",
            "mode": "soulx_flashhead_2d",
            "session_id": "u1_turn0001",
        }


class FakeRealtimeResponse:
    status_code = 200
    headers = {"content-type": "application/json"}

    def json(self):
        return {
            "status": "streaming",
            "message": "stream ok",
            "mode": "livetalking_musetalk",
            "stream_url": "/ws/avatar/u1",
            "stream_mode": "websocket",
            "task_id": "task-1",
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
        self.assertTrue(str(out["video_url"]).startswith("/api/resources/"))
        self.assertTrue(str(out["resource_id"]))
        self.assertTrue(str(out["task_id"]))
        self.assertTrue(str(out["poll_url"]).startswith("/api/tasks/"))
        self.assertEqual(captured["json"]["audio_urls"], ["/audio/a.wav", "/audio/b.wav"])
        self.assertEqual(captured["json"]["emotion"], "positive")

    def test_segment_streamer_emits_segment_events(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_post = main.requests.post

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            self.assertTrue(streamer.enabled)
            streamer.enqueue_from_tts_event(
                {"type": "tts_segment_end", "segment_id": 0, "text": "你好。", "audio_url": "/audio/a.wav", "sample_rate": 24000},
                {0: {"quick_ack": False}},
            )
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode

        self.assertTrue(any(evt.get("type") == "digital_human_segment" for evt in events))
        self.assertTrue(any(evt.get("type") == "digital_human_segment_done" for evt in events))

    def test_segment_streamer_starts_from_audio_meta_when_audio_url_ready(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_post = main.requests.post
        captured = {}

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                captured["url"] = url
                captured["json"] = json
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            streamer.enqueue_from_tts_event(
                {"type": "audio_meta", "segment_id": 0, "text": "你好。", "audio_url": "/audio/a.wav", "sample_rate": 24000},
                {0: {"quick_ack": False}},
            )
            streamer.enqueue_from_tts_event(
                {"type": "tts_segment_end", "segment_id": 0, "text": "你好。", "audio_url": "/audio/a.wav", "sample_rate": 24000},
                {0: {"quick_ack": False}},
            )
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode

        self.assertEqual(streamer.segment_count, 1)
        self.assertTrue(captured["url"].endswith("/flashhead/session/push_audio_chunk"))
        self.assertEqual(captured["json"]["audio_url"], "/audio/a.wav")
        queued = [evt for evt in events if evt.get("type") == "digital_human_segment_queued"]
        self.assertTrue(queued)
        self.assertEqual(queued[0].get("trigger_event"), "audio_meta")
        self.assertTrue(any(evt.get("type") == "digital_human_segment" for evt in events))

    def test_segment_streamer_fallback_when_all_segments_fail(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_fallback = main.DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO
        old_post = main.requests.post

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=False)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO = True
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            streamer.enqueue_from_tts_event(
                {"type": "tts_segment_end", "segment_id": 0, "text": "你好。", "audio_url": "/audio/a.wav", "sample_rate": 24000},
                {0: {"quick_ack": False}},
            )
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO = old_fallback

        self.assertTrue(any(evt.get("type") == "digital_human_segment_error" for evt in events))
        self.assertTrue(streamer.should_fallback_full_video())

    def test_realtime_streamer_calls_avatar_speak(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_post = main.requests.post

        def fake_post(url, json, timeout):
            self.assertTrue(url.endswith("/avatar/speak"))
            self.assertEqual(json["mode"], "livetalking_musetalk")
            return FakeRealtimeResponse()

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="livetalking_musetalk",
                face_profile={},
            )
            streamer.enqueue_from_tts_event(
                {"type": "tts_segment_end", "segment_id": 0, "text": "你好。", "audio_url": "/audio/a.wav", "sample_rate": 24000},
                {0: {"quick_ack": False}},
            )
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode

        self.assertTrue(any(evt.get("type") == "digital_human_stream" for evt in events))


if __name__ == "__main__":
    unittest.main()
