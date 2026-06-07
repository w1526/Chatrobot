import unittest
import base64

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

    def __init__(self, final_video_url=""):
        self.final_video_url = final_video_url

    def json(self):
        return {
            "ok": True,
            "status": "finished",
            "message": "finished",
            "mode": "soulx_flashhead_2d",
            "session_id": "u1_turn0001",
            "merged": bool(self.final_video_url),
            "final_video_url": self.final_video_url,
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
    @staticmethod
    def _pcm_event(segment_id, byte_count, sample_rate=1000, text="你好。", quick_ack=False):
        return (
            {
                "type": "audio_chunk",
                "segment_id": segment_id,
                "text": text,
                "sample_rate": sample_rate,
                "pcm_b64": base64.b64encode(b"\x01\x00" * (byte_count // 2)).decode("ascii"),
                "byte_length": byte_count,
            },
            {segment_id: {"quick_ack": quick_ack}},
        )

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

    def test_persona_avatar_binding_is_forwarded_to_vision_service(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_post = main.requests.post
        captured = {}

        def fake_post(url, json, timeout):
            captured["url"] = url
            captured["json"] = json
            return FakeResponse()

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.requests.post = fake_post
            state = {
                "session_id": "u1",
                "response": "你好",
                "emotion": "positive",
                "tts_audio_url": "/audio/a.wav",
                "tts_audio_urls": ["/audio/a.wav"],
                "persona": {
                    "id": "persona_son",
                    "persona_id": "persona_son",
                    "user_id": "u1",
                    "avatar_id": "son_avatar_001",
                    "avatar_provider": "flashhead",
                    "avatar_config": {},
                },
            }
            out = main._generate_digital_human(state)
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled

        self.assertTrue(out["ok"])
        self.assertEqual(captured["json"]["avatar_id"], "son_avatar_001")
        self.assertEqual(captured["json"]["avatar_provider"], "flashhead")
        self.assertEqual(captured["json"]["mode"], "flashhead_2d")
        self.assertEqual(out["avatar_id_requested"], "son_avatar_001")
        self.assertEqual(out["avatar_id"], "son_avatar_001")

    def test_persona_avatar_failure_falls_back_to_default(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_post = main.requests.post
        calls = []

        class FailingAvatarResponse:
            status_code = 500
            headers = {"content-type": "application/json"}

            def json(self):
                return {"status": "error", "message": "avatar_not_found", "mode": "flashhead_2d"}

        def fake_post(url, json, timeout):
            calls.append(dict(json))
            if len(calls) == 1:
                return FailingAvatarResponse()
            return FakeResponse()

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.requests.post = fake_post
            state = {
                "session_id": "u1",
                "response": "你好",
                "emotion": "positive",
                "tts_audio_url": "/audio/a.wav",
                "tts_audio_urls": ["/audio/a.wav"],
                "persona": {
                    "id": "persona_son",
                    "persona_id": "persona_son",
                    "user_id": "u1",
                    "avatar_id": "bad_avatar",
                    "avatar_provider": "flashhead",
                    "avatar_config": {},
                },
            }
            out = main._generate_digital_human(state)
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled

        self.assertTrue(out["ok"])
        self.assertTrue(out["avatar_fallback"])
        self.assertEqual(out["avatar_provider"], "default")
        self.assertEqual(calls[0]["avatar_id"], "bad_avatar")
        self.assertNotIn("avatar_id", calls[1])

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

    def test_realtime_streamer_exposes_webrtc_contract(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_post = main.requests.post

        class FakeWebrtcResponse:
            status_code = 200
            headers = {"content-type": "application/json"}

            def json(self):
                return {
                    "status": "streaming",
                    "message": "webrtc stream ok",
                    "mode": "livetalking_musetalk",
                    "stream_url": "",
                    "stream_mode": "webrtc",
                    "task_id": "task-webrtc",
                    "webrtc": {
                        "offer_url": "/avatar/offer",
                        "speak_url": "/avatar/speak",
                        "session_id": "u1",
                        "livetalking_url_configured": True,
                        "webrtc_ready": True,
                    },
                    "details": {"realtime_backend": "livetalking"},
                }

        def fake_post(url, json, timeout):
            self.assertTrue(url.endswith("/avatar/speak"))
            self.assertEqual(json["mode"], "livetalking_musetalk")
            return FakeWebrtcResponse()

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

        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(len(stream_events), 1)
        event = stream_events[0]
        self.assertEqual(event.get("stream_mode"), "webrtc")
        self.assertEqual(event.get("offer_url"), "/avatar/offer")
        self.assertEqual(event.get("speak_url"), "/avatar/speak")
        self.assertEqual(event.get("webrtc", {}).get("session_id"), "u1")
        self.assertEqual(event.get("details", {}).get("realtime_backend"), "livetalking")

    def test_realtime_streamer_falls_back_to_flashhead_segment_when_webrtc_unavailable(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_post = main.requests.post
        calls = []

        class UnavailableWebrtcResponse:
            status_code = 503
            headers = {"content-type": "application/json"}

            def json(self):
                return {
                    "status": "unavailable",
                    "message": "LiveTalking WebRTC 实时后端未就绪",
                    "mode": "livetalking_musetalk",
                    "details": {"realtime_backend": "livetalking"},
                }

        def fake_post(url, json, timeout):
            calls.append((url, dict(json)))
            if url.endswith("/avatar/speak"):
                return UnavailableWebrtcResponse()
            if url.endswith("/vision/clone2d"):
                return FakeResponse()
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

        self.assertTrue(calls[0][0].endswith("/avatar/speak"))
        self.assertTrue(calls[1][0].endswith("/vision/clone2d"))
        segment_events = [evt for evt in events if evt.get("type") == "digital_human_segment"]
        self.assertEqual(len(segment_events), 1)
        self.assertTrue(segment_events[0].get("realtime_fallback"))
        self.assertEqual(segment_events[0].get("fallback_from_mode"), "livetalking_musetalk")
        self.assertTrue(str(segment_events[0].get("video_url") or "").startswith("/api/resources/"))

    def test_flashhead_pcm_stream_flushes_micro_chunks_and_final_tail(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_chunk_ms = main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS
        old_min_ms = main.DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS
        old_post = main.requests.post
        chunks = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                chunks.append(dict(json))
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = True
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 1000
            main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = 1200
            main.DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS = 700
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer("u1", 1, "neutral", "flashhead_2d")

            evt, meta = self._pcm_event(0, 600 * 2)
            streamer.enqueue_from_tts_event(evt, meta)
            self.assertEqual(streamer.segment_count, 0)
            evt, meta = self._pcm_event(0, 600 * 2)
            streamer.enqueue_from_tts_event(evt, meta)
            self.assertEqual(streamer.segment_count, 1)

            evt, meta = self._pcm_event(1, 400 * 2, text="再见。")
            streamer.enqueue_from_tts_event(evt, meta)
            streamer.enqueue_from_tts_event({"type": "tts_segment_end", "segment_id": 1, "text": "再见。", "sample_rate": 1000}, {1: {"quick_ack": False}})
            self.assertEqual(streamer.segment_count, 1)
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms
            main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = old_chunk_ms
            main.DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS = old_min_ms

        self.assertEqual(len(chunks), 2)
        self.assertEqual([chunk["chunk_index"] for chunk in chunks], [0, 1])
        self.assertTrue(all(chunk.get("audio_b64") for chunk in chunks))
        self.assertFalse(any(chunk.get("audio_url") for chunk in chunks))
        segments = [evt for evt in events if evt.get("type") == "digital_human_segment"]
        self.assertEqual([evt.get("segment_index") for evt in segments], [0, 1])
        done = [evt for evt in events if evt.get("type") == "digital_human_segment_done"][-1]
        self.assertEqual(done.get("total_segments"), 2)
        self.assertEqual(done.get("success_segments"), 2)
        self.assertEqual(done.get("metrics", {}).get("pcm_micro_chunk_count"), 2)

    def test_flashhead_segment_done_exposes_final_video_url(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse(final_video_url="/outputs/final.mp4")
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = True
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 100
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer("u1", 1, "neutral", "flashhead_2d")
            evt, meta = self._pcm_event(0, 200 * 2)
            streamer.enqueue_from_tts_event(evt, meta)
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        done = [evt for evt in events if evt.get("type") == "digital_human_segment_done"][-1]
        self.assertEqual(done.get("final_video_url"), "/outputs/final.mp4")
        self.assertTrue(done.get("merged"))
        self.assertEqual(done.get("finish", {}).get("final_video_url"), "/outputs/final.mp4")

    def test_flashhead_default_chunk_ms_keeps_short_first_and_longer_followups(self):
        self.assertEqual(main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS, 1200)
        self.assertGreaterEqual(main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS, 3500)
        self.assertLessEqual(main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS, 4000)
        self.assertEqual(main.DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS, 700)

    def test_flashhead_pcm_stream_ignores_quick_ack(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post
        calls = []

        def fake_post(url, json, timeout):
            calls.append(url)
            return FakeFlashHeadStartResponse()

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = True
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 100
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer("u1", 1, "neutral", "flashhead_2d")
            evt, meta = self._pcm_event(0, 400 * 2, quick_ack=True)
            streamer.enqueue_from_tts_event(evt, meta)
            streamer.enqueue_from_tts_event({"type": "tts_segment_end", "segment_id": 0, "sample_rate": 1000}, {0: {"quick_ack": True}})
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        self.assertEqual(calls, [])
        self.assertFalse(any(evt.get("type") == "digital_human_segment" for evt in events))
        done = [evt for evt in events if evt.get("type") == "digital_human_segment_done"][-1]
        self.assertEqual(done.get("total_segments"), 0)

    def test_flashhead_pcm_stream_failure_continues_to_later_chunk(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_chunk_ms = main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS
        old_post = main.requests.post
        chunk_calls = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/session/push_audio_chunk"):
                chunk_calls.append(dict(json))
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=len(chunk_calls) > 1)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = True
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 100
            main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = 100
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer("u1", 1, "neutral", "flashhead_2d")
            evt, meta = self._pcm_event(0, 200 * 2)
            streamer.enqueue_from_tts_event(evt, meta)
            evt, meta = self._pcm_event(1, 200 * 2, text="第二段。")
            streamer.enqueue_from_tts_event(evt, meta)
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms
            main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = old_chunk_ms

        self.assertEqual(len(chunk_calls), 2)
        self.assertTrue(any(evt.get("type") == "digital_human_segment_error" for evt in events))
        self.assertTrue(any(evt.get("type") == "digital_human_segment" and evt.get("segment_index") == 1 for evt in events))
        done = [evt for evt in events if evt.get("type") == "digital_human_segment_done"][-1]
        self.assertEqual(done.get("success_segments"), 1)
        self.assertEqual(done.get("failed_segments"), 1)


if __name__ == "__main__":
    unittest.main()
