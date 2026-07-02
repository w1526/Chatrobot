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


class FakeFlashHeadWebRTCChunkResponse:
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
                "message": f"webrtc chunk {self.segment_index} failed",
                "mode": "soulx_flashhead_2d",
            }
        return {
            "ok": True,
            "status": "streaming",
            "message": "chunk forwarded to WebRTC media tracks",
            "mode": "soulx_flashhead_2d",
            "stream_mode": "webrtc",
            "frame_count": 3,
            "details": {"chunk_index": self.segment_index, "webrtc_primary": True},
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


class DigitalHumanIntegrationTest(unittest.TestCase):
    def test_tts_streamer_stale_turn_does_not_emit_audio_chunks(self):
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        old_stream_enabled = main.TTS_STREAM_ENABLED
        old_post = main._post_tts_segment_pcm

        def fake_post(*args, **kwargs):
            return {
                "ok": True,
                "pcm_b64": base64.b64encode(b"\x01\x00" * 20).decode("ascii"),
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "voice_provider_used": "default",
            }

        try:
            main.TTS_REALTIME_STREAM_ENABLED = False
            main.TTS_STREAM_ENABLED = True
            main._post_tts_segment_pcm = fake_post
            streamer = main.TTSAudioEventStreamer(
                "u1",
                "neutral",
                None,
                turn_id=1,
                stream_id="stream-old",
                stale_check=lambda: False,
            )
            streamer.push_final_text("你好。")
            events = list(streamer.iter_until_done())
        finally:
            main._post_tts_segment_pcm = old_post
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            main.TTS_STREAM_ENABLED = old_stream_enabled

        self.assertFalse(any(evt.get("type") == "audio_chunk" for evt in events))

    def test_default_flashhead_snapshot_uses_frame_stream(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            snapshot = streamer.snapshot()
            streamer.finish()
            list(streamer.iter_until_done())
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode

        self.assertEqual(main.DIGITAL_HUMAN_STREAM_MODE, "flashhead_frames")
        self.assertEqual(snapshot.get("stream_mode"), "flashhead_frames")
        self.assertEqual(snapshot.get("stream_url"), "/ws/avatar/u1")
        self.assertTrue(snapshot.get("frame_stream_primary"))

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
        self.assertEqual(out["video_url"], "/outputs/demo.mp4")
        self.assertTrue(str(out["resource_id"]))
        self.assertTrue(str(out["resource_url"]).startswith("/api/resources/"))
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

        self.assertTrue(any(evt.get("type") == "digital_human_stream" for evt in events))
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
        self.assertTrue(any(evt.get("type") == "digital_human_stream" for evt in events))

    def test_flashhead_segment_video_mode_emits_video_segment_events(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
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
            main.DIGITAL_HUMAN_STREAM_MODE = "segment_video"
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = False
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
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm

        self.assertEqual(streamer.stream_mode, "segment_video")
        self.assertFalse(any(evt.get("type") == "digital_human_stream" for evt in events))
        segments = [evt for evt in events if evt.get("type") == "digital_human_segment"]
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].get("segment_index"), 0)
        self.assertEqual(segments[0].get("video_url"), "/outputs/flashhead_sessions/u1_turn0001/chunk_0000.mp4")
        self.assertTrue(segments[0].get("video_includes_audio"))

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

    def test_flashhead_frame_stream_snapshot_exposes_ws_contract(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "flashhead_frames"
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            snapshot = streamer.snapshot()
            streamer.finish()
            list(streamer.iter_until_done())
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode

        self.assertEqual(snapshot.get("mode"), "flashhead_2d")
        self.assertEqual(snapshot.get("stream_mode"), "flashhead_frames")
        self.assertEqual(snapshot.get("stream_url"), "/ws/avatar/u1")
        self.assertEqual(snapshot.get("flashhead_session_id"), streamer.flashhead_session_id)
        self.assertTrue(snapshot.get("frame_stream_primary"))

    def test_flashhead_webrtc_snapshot_keeps_ws_contract_and_adds_optional_fields(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_ice = getattr(main, "DIGITAL_HUMAN_WEBRTC_ICE_SERVERS", None)

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "webrtc"
            main.DIGITAL_HUMAN_WEBRTC_ICE_SERVERS = [{"urls": "turn:turn.example.com"}]
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            snapshot = streamer.snapshot()
            streamer.finish()
            list(streamer.iter_until_done())
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            if old_ice is None:
                try:
                    delattr(main, "DIGITAL_HUMAN_WEBRTC_ICE_SERVERS")
                except AttributeError:
                    pass
            else:
                main.DIGITAL_HUMAN_WEBRTC_ICE_SERVERS = old_ice

        self.assertEqual(snapshot.get("mode"), "flashhead_2d")
        self.assertEqual(snapshot.get("stream_url"), "/ws/avatar/u1")
        self.assertEqual(snapshot.get("stream_mode"), "webrtc")
        self.assertEqual(snapshot.get("fallback_stream_mode"), "flashhead_frames")
        self.assertEqual(snapshot.get("flashhead_session_id"), streamer.flashhead_session_id)
        self.assertEqual(snapshot.get("ice_servers"), [{"urls": "turn:turn.example.com"}])
        self.assertTrue(snapshot.get("suppress_local_tts"))
        self.assertTrue(snapshot.get("webrtc_primary"))
        self.assertFalse(snapshot.get("frame_stream_primary"))

    def test_flashhead_av_ws_snapshot_prefers_unified_stream_url(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "ws_av_clocked"
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            snapshot = streamer.snapshot()
            streamer.finish()
            list(streamer.iter_until_done())
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode

        self.assertEqual(snapshot.get("stream_mode"), "ws_av_clocked")
        self.assertEqual(snapshot.get("stream_url"), "/ws/av/u1")
        self.assertEqual(snapshot.get("av_stream_url"), "/ws/av/u1")
        self.assertEqual(snapshot.get("clock_mode"), "audio_master")
        self.assertTrue(snapshot.get("suppress_local_tts"))

    def test_segment_stream_start_event_prefers_av_ws_when_state_requests_it(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "flashhead_frames"
            graph = main.ChatGraph()
            streamer = main.DigitalHumanSegmentEventStreamer(
                session_id="u1",
                turn_id=1,
                emotion="neutral",
                mode="flashhead_2d",
                face_profile={},
            )
            event = graph._segment_stream_start_event(
                {"session_id": "u1", "turn_id": 1, "digital_human_stream_mode": "ws_av_clocked"},
                streamer,
            )
            streamer.finish()
            list(streamer.iter_until_done())
        finally:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode

        self.assertEqual(event.get("stream_mode"), "ws_av_clocked")
        self.assertEqual(event.get("stream_url"), "/ws/av/u1")
        self.assertEqual(event.get("av_stream_url"), "/ws/av/u1")
        self.assertEqual(event.get("clock_mode"), "audio_master")
        self.assertTrue(event.get("suppress_local_tts"))

    def test_flashhead_webrtc_forwards_pcm_to_media_track_without_mp4_segment_event(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post
        chunk_calls = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/webrtc/audio"):
                chunk_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadWebRTCChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "webrtc"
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
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        self.assertEqual(len(chunk_calls), 1)
        payload = chunk_calls[0]["json"]
        self.assertEqual(payload["session_id"], streamer.flashhead_session_id)
        self.assertEqual(payload["stream_session_id"], "u1")
        self.assertEqual(payload["stream_mode"], "webrtc")
        self.assertTrue(payload["audio_b64"])
        self.assertFalse([evt for evt in events if evt.get("type") == "digital_human_segment" and evt.get("video_url")])
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(len(stream_events), 1)
        self.assertEqual(stream_events[0].get("stream_url"), "/ws/avatar/u1")
        self.assertEqual(stream_events[0].get("stream_mode"), "webrtc")
        self.assertTrue(stream_events[0].get("suppress_local_tts"))
        self.assertTrue(stream_events[0].get("webrtc_primary"))
        self.assertFalse(stream_events[0].get("mp4_fallback"))

    def test_flashhead_webrtc_sync_uses_existing_webrtc_audio_endpoint(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post
        chunk_calls = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/webrtc/audio"):
                chunk_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadWebRTCChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "webrtc_sync"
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
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        self.assertEqual(len(chunk_calls), 1)
        self.assertTrue(chunk_calls[0]["url"].endswith("/flashhead/webrtc/audio"))
        self.assertEqual(chunk_calls[0]["json"]["stream_mode"], "webrtc_sync")
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(len(stream_events), 1)
        self.assertEqual(stream_events[0].get("stream_mode"), "webrtc_sync")
        self.assertEqual(stream_events[0].get("clock_mode"), "frame_audio_sync")


    def test_flashhead_av_ws_forwards_pcm_and_uses_unified_stream_url(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post
        chunk_calls = []

        av_calls = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/av/audio_chunk"):
                av_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/push_audio_chunk"):
                chunk_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "ws_av_clocked"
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
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        self.assertEqual(len(chunk_calls), 1)
        self.assertEqual(len(av_calls), 1)
        payload = chunk_calls[0]["json"]
        self.assertEqual(payload["stream_mode"], "ws_av_clocked")
        self.assertEqual(av_calls[0]["json"]["stream_mode"], "ws_av_clocked")
        self.assertTrue(av_calls[0]["json"]["audio_b64"])
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(stream_events[0].get("stream_url"), "/ws/av/u1")
        self.assertEqual(stream_events[0].get("av_stream_url"), "/ws/av/u1")
        self.assertEqual(stream_events[0].get("stream_mode"), "ws_av_clocked")
        self.assertEqual(stream_events[0].get("clock_mode"), "audio_master")
        self.assertTrue(stream_events[0].get("suppress_local_tts"))

    def test_flashhead_av_ws_request_mode_overrides_global_legacy_stream_mode(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
        old_pcm = main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM
        old_first_ms = main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
        old_post = main.requests.post
        chunk_calls = []
        av_calls = []

        def fake_post(url, json, timeout):
            if url.endswith("/flashhead/session/start"):
                return FakeFlashHeadStartResponse()
            if url.endswith("/flashhead/av/audio_chunk"):
                av_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/push_audio_chunk"):
                chunk_calls.append({"url": url, "json": dict(json)})
                return FakeFlashHeadChunkResponse(segment_index=int(json.get("chunk_index") or 0), ok=True)
            if url.endswith("/flashhead/session/finish"):
                return FakeFlashHeadFinishResponse()
            self.fail(f"unexpected url: {url}")

        try:
            main.DIGITAL_HUMAN_CLIENT_ENABLED = True
            main.DIGITAL_HUMAN_2D_ENABLED = True
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = True
            main.DIGITAL_HUMAN_STREAM_MODE = "flashhead_frames"
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = True
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 100
            main.requests.post = fake_post
            streamer = main.DigitalHumanSegmentEventStreamer(
                "u1",
                1,
                "neutral",
                "flashhead_2d",
                stream_mode="ws_av_clocked",
            )
            evt, meta = self._pcm_event(0, 200 * 2)
            streamer.enqueue_from_tts_event(evt, meta)
            streamer.finish()
            events = list(streamer.iter_until_done())
        finally:
            main.requests.post = old_post
            main.DIGITAL_HUMAN_CLIENT_ENABLED = old_enabled
            main.DIGITAL_HUMAN_2D_ENABLED = old_2d_enabled
            main.DIGITAL_HUMAN_2D_SEGMENT_MODE = old_segment_mode
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode
            main.DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = old_pcm
            main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = old_first_ms

        self.assertEqual(len(av_calls), 1)
        self.assertEqual(len(chunk_calls), 1)
        self.assertEqual(av_calls[0]["json"]["stream_mode"], "ws_av_clocked")
        self.assertEqual(chunk_calls[0]["json"]["stream_mode"], "ws_av_clocked")
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(stream_events[0].get("stream_url"), "/ws/av/u1")
        self.assertEqual(stream_events[0].get("stream_mode"), "ws_av_clocked")
        self.assertTrue(stream_events[0].get("suppress_local_tts"))

    def test_flashhead_frame_stream_reports_stream_without_mp4_segment_event(self):
        old_enabled = main.DIGITAL_HUMAN_CLIENT_ENABLED
        old_2d_enabled = main.DIGITAL_HUMAN_2D_ENABLED
        old_segment_mode = main.DIGITAL_HUMAN_2D_SEGMENT_MODE
        old_stream_mode = main.DIGITAL_HUMAN_STREAM_MODE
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
            main.DIGITAL_HUMAN_STREAM_MODE = "flashhead_frames"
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
            main.DIGITAL_HUMAN_STREAM_MODE = old_stream_mode

        self.assertFalse([evt for evt in events if evt.get("type") == "digital_human_segment" and evt.get("video_url")])
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual(len(stream_events), 1)
        self.assertEqual(stream_events[0].get("stream_url"), "/ws/avatar/u1")
        self.assertEqual(stream_events[0].get("stream_mode"), "flashhead_frames")
        self.assertTrue(stream_events[0].get("frame_stream_primary"))
        self.assertTrue(stream_events[0].get("mp4_fallback"))
        self.assertTrue(stream_events[0].get("fallback_video_url"))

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
        stream_events = [evt for evt in events if evt.get("type") == "digital_human_stream"]
        self.assertEqual([evt.get("segment_index") for evt in stream_events], [0, 1])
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
        self.assertEqual(main.DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS, 300)
        self.assertEqual(main.DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS, 1800)
        self.assertEqual(main.DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS, 600)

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
        self.assertTrue(any(evt.get("type") == "digital_human_stream" and evt.get("segment_index") == 1 for evt in events))
        done = [evt for evt in events if evt.get("type") == "digital_human_segment_done"][-1]
        self.assertEqual(done.get("success_segments"), 1)
        self.assertEqual(done.get("failed_segments"), 1)


if __name__ == "__main__":
    unittest.main()
