import base64
import asyncio
import io
import json
import os
import tempfile
import time
import unittest
import wave
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from cognitive_module.streaming_text_queue import TextSegmentQueue, iter_segments

os.environ.setdefault("SCOPEMEM_PROFILE", "balanced")

import cognitive_module.main as main
from cognitive_module.orchestration import chat_graph as chat_graph_module


def tiny_wav_bytes(duration_sec: float = 0.1, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * int(sample_rate * duration_sec))
    return buf.getvalue()


class TextSegmentQueueTest(unittest.TestCase):
    def test_default_first_segment_limits_prioritize_early_real_reply(self):
        q = TextSegmentQueue()

        self.assertEqual(q.first_min_chars, 6)
        self.assertEqual(q.first_target_chars, 12)
        self.assertEqual(q.first_max_chars, 24)
        self.assertFalse(q.allow_comma_split)

    def test_first_segment_without_punctuation_flushes_at_24_chars(self):
        q = TextSegmentQueue()
        q.push("测" * 25)

        segment = q.pop_ready()

        self.assertEqual(segment, "测" * 24)
        self.assertEqual(q.last_popped_reason, "max_chars")

    def test_first_segment_soft_tail_comma_flushes_earlier_without_global_comma_split(self):
        q = TextSegmentQueue()
        text = "莫慌，我先帮您看看这个情况，"
        q.push(text)

        segment = q.pop_ready()

        self.assertEqual(segment, text)
        self.assertEqual(q.last_popped_reason, "first_segment_soft_tail")

    def test_strong_punctuation_segments_after_min_chars(self):
        q = TextSegmentQueue()
        q.push("今天天气不错。我们一起出去走走？")
        self.assertEqual(q.pop_ready(), "今天天气不错。")
        self.assertEqual(q.pop_ready(), "我们一起出去走走？")

    def test_weak_comma_does_not_split_too_early(self):
        q = TextSegmentQueue()
        q.push("你好，")
        self.assertIsNone(q.pop_ready())
        q.push("我现在帮你查一下今天的天气和附近空气质量，")
        segment = q.pop_ready()
        self.assertIsNotNone(segment)
        self.assertGreaterEqual(len(segment), int(q.first_target_chars))
        self.assertTrue(segment.endswith("，"))

    def test_tiny_dunhao_does_not_split_too_early(self):
        q = TextSegmentQueue(first_target_chars=24)
        q.push("苹果、香蕉、梨子、")
        self.assertIsNone(q.pop_ready())
        q.push("西瓜、葡萄、橙子、桃子、")
        segment = q.pop_ready()
        self.assertIsNotNone(segment)
        self.assertGreaterEqual(len(segment), 21)
        self.assertTrue(segment.endswith("、"))

    def test_first_short_reply_splits_before_min_chars(self):
        q = TextSegmentQueue()
        q.push("好的。")
        self.assertEqual(q.pop_ready(), "好的。")

    def test_no_punctuation_long_text_uses_max_chars(self):
        q = TextSegmentQueue(first_target_chars=10, first_max_chars=16, target_chars=10, max_chars=16)
        q.push("这个回复没有任何标点但是内容确实很长")
        segment = q.pop_ready()
        self.assertIsNotNone(segment)
        self.assertEqual(len(segment), 16)

    def test_target_chars_soft_cut_with_space(self):
        q = TextSegmentQueue(first_min_chars=4, first_target_chars=10, first_max_chars=30)
        q.push("这是一段较长文本，后面继续")
        segment = q.pop_ready()
        self.assertIsNotNone(segment)
        self.assertLessEqual(len(segment), 10)
        self.assertTrue(segment.endswith("，"))

    def test_finish_flushes_remaining_buffer(self):
        q = TextSegmentQueue()
        q.push("剩余文本")
        self.assertIsNone(q.pop_ready())
        self.assertEqual(q.drain(), ["剩余文本"])

    def test_environment_overrides_defaults(self):
        env = {
            "TTS_FIRST_SEGMENT_MIN_CHARS": "5",
            "TTS_FIRST_SEGMENT_TARGET_CHARS": "18",
            "TTS_FIRST_SEGMENT_MAX_CHARS": "30",
            "TTS_SEGMENT_MIN_CHARS": "9",
            "TTS_SEGMENT_TARGET_CHARS": "40",
            "TTS_SEGMENT_MAX_CHARS": "70",
        }
        with patch.dict(os.environ, env, clear=False):
            q = TextSegmentQueue()
        self.assertEqual(q.first_min_chars, 5)
        self.assertEqual(q.first_target_chars, 18)
        self.assertEqual(q.first_max_chars, 30)
        self.assertEqual(q.min_chars, 9)
        self.assertEqual(q.target_chars, 40)
        self.assertEqual(q.max_chars, 70)

    def test_long_text_without_punctuation_soft_cuts(self):
        text = "这个回复没有标点但是内容很长需要尽快切分给语音合成模块播放"
        segments = list(iter_segments([text], max_chars=12))
        self.assertGreaterEqual(len(segments), 3)
        self.assertTrue(all(segment for segment in segments))


class QuickAckDefaultTest(unittest.TestCase):
    def test_quick_ack_is_disabled_by_default(self):
        self.assertFalse(main.ENABLE_TTS_QUICK_ACK)

    def test_chat_quick_ack_does_not_use_heard_you_phrase(self):
        self.assertNotIn("我听到了", main.choose_quick_ack_text({"intent": "chat"}))

    def test_default_quick_ack_does_not_queue_fixed_reply(self):
        old_tts = main._post_tts_segment_pcm
        calls = []

        def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
            calls.append(text)
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": base64.b64encode(b"\x00\x00" * 64).decode("ascii"),
                "audio_url": "/audio/quick-ack.wav",
            }

        try:
            main._post_tts_segment_pcm = fake_tts
            streamer = main.TTSAudioEventStreamer("unit-session", "neutral", None)
            streamer.push_quick_ack("我在听。")
            streamer.finish_text()
            events = list(streamer.iter_until_done())
            self.assertEqual(calls, [])
            self.assertEqual(streamer.segments, [])
            self.assertNotIn("tts_segment_queued", [event["type"] for event in events])
            self.assertEqual(streamer.snapshot_metrics()["quick_ack_text"], "")
        finally:
            main._post_tts_segment_pcm = old_tts


class VoiceProfileTest(unittest.TestCase):
    def test_reference_audio_validation_and_session_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_dir = main.VOICE_CLONE_DIR
            old_profiles = main.VOICE_PROFILES
            old_sessions = main.SESSION_VOICE_IDS
            old_path = main.VOICE_PROFILES_PATH
            try:
                main.VOICE_CLONE_DIR = Path(tmp)
                main.VOICE_PROFILES_PATH = Path(tmp) / "voice_profiles.json"
                main.VOICE_PROFILES = {}
                main.SESSION_VOICE_IDS = {}
                profile = main.save_voice_profile("unit-session", tiny_wav_bytes(), "ref.wav", "audio/wav")
                self.assertTrue(Path(profile["reference_audio_path"]).exists())
                status = main.get_voice_status("unit-session")
                self.assertTrue(status["voice_clone_enabled"])
                self.assertEqual(status["voice_id"], profile["voice_id"])
                reset = main.reset_voice_profile("unit-session")
                self.assertTrue(reset["ok"])
                self.assertFalse(main.get_voice_status("unit-session")["voice_clone_enabled"])
            finally:
                main.VOICE_CLONE_DIR = old_dir
                main.VOICE_PROFILES_PATH = old_path
                main.VOICE_PROFILES = old_profiles
                main.SESSION_VOICE_IDS = old_sessions

    def test_rejects_unsupported_audio_extension(self):
        with self.assertRaises(ValueError):
            main.validate_reference_audio("ref.txt", 128)

    def test_webm_reference_audio_is_transcoded_to_wav_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_dir = main.VOICE_CLONE_DIR
            old_profiles = main.VOICE_PROFILES
            old_sessions = main.SESSION_VOICE_IDS
            old_path = main.VOICE_PROFILES_PATH

            def fake_run(args, capture_output=True, timeout=30):
                if args[0] == "/usr/bin/ffmpeg":
                    output_path = Path(args[-1])
                    output_path.write_bytes(tiny_wav_bytes())
                    return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
                return SimpleNamespace(returncode=0, stdout=b"0.1\n", stderr=b"")

            try:
                main.VOICE_CLONE_DIR = Path(tmp)
                main.VOICE_PROFILES_PATH = Path(tmp) / "voice_profiles.json"
                main.VOICE_PROFILES = {}
                main.SESSION_VOICE_IDS = {}
                with patch.object(main._profile_store.shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None):
                    with patch.object(main._profile_store.subprocess, "run", fake_run):
                        profile = main.save_voice_profile(
                            "10086:elder_001",
                            b"fake-webm-bytes",
                            "voice-clone-reference.webm",
                            "audio/webm",
                        )
                self.assertTrue(profile["transcoded"])
                self.assertEqual(profile["source_format"], ".webm")
                self.assertTrue(profile["reference_audio_path"].endswith(".wav"))
                self.assertTrue(Path(profile["reference_audio_path"]).exists())
                self.assertTrue(main.get_voice_status("10086:elder_001")["voice_clone_enabled"])
                sanitized = main._sanitize_voice_profile_for_api(profile)
                self.assertEqual(sanitized["source_format"], ".webm")
                self.assertEqual(sanitized["stored_format"], ".wav")
                self.assertTrue(sanitized["transcoded"])
            finally:
                main.VOICE_CLONE_DIR = old_dir
                main.VOICE_PROFILES_PATH = old_path
                main.VOICE_PROFILES = old_profiles
                main.SESSION_VOICE_IDS = old_sessions

    def test_reference_audio_transcode_uses_explicit_ffmpeg_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            ffmpeg_path = Path(tmp) / "bin" / "ffmpeg"
            ffmpeg_path.parent.mkdir(parents=True)
            ffmpeg_path.write_text("#!/bin/sh\n", encoding="utf-8")
            source = Path(tmp) / "input.webm"
            output = Path(tmp) / "output.wav"
            source.write_bytes(b"fake-webm-bytes")

            def fake_run(args, capture_output=True, timeout=30):
                self.assertEqual(args[0], str(ffmpeg_path))
                Path(args[-1]).write_bytes(tiny_wav_bytes())
                return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

            with patch.dict(os.environ, {"FFMPEG_PATH": str(ffmpeg_path)}, clear=False):
                with patch.object(main._profile_store.shutil, "which", lambda name: None):
                    with patch.object(main._profile_store.subprocess, "run", fake_run):
                        main._profile_store._transcode_reference_audio(source, output)

            self.assertTrue(output.exists())

    def test_health_reports_voice_upload_transcode_dependencies(self):
        import cognitive_module.api.routes as routes

        fake_graph = SimpleNamespace(
            memory_health=lambda: {"ok": True},
            weather_cache_status=lambda: {"enabled": False},
        )
        with patch.object(routes, "chat_graph", fake_graph):
            with patch.object(routes, "check_service", lambda url, name: {"name": name, "ok": True}):
                with patch.object(routes, "write_status", lambda payload: None):
                    with patch.object(main._profile_store.shutil, "which", lambda name: f"/usr/bin/{name}"):
                        data = main.health()

        deps = data["chat_api"]["voice_upload"]["dependencies"]
        self.assertTrue(deps["ffmpeg"]["ok"])
        self.assertEqual(deps["ffmpeg"]["path"], "/usr/bin/ffmpeg")
        self.assertTrue(deps["ffprobe"]["ok"])
        self.assertEqual(deps["ffprobe"]["path"], "/usr/bin/ffprobe")

    def test_cognitive_dockerfile_installs_ffmpeg_for_voice_upload_transcoding(self):
        dockerfile = Path(__file__).resolve().parents[1] / "Dockerfile"
        content = dockerfile.read_text(encoding="utf-8")
        self.assertIn("ffmpeg", content)

    def test_realtime_persona_prepare_failure_streams_default_voice(self):
        old_post = main.requests.post
        ref = Path(tempfile.gettempdir()) / f"persona-prepare-fallback-{time.time():.6f}.wav"
        ref.write_bytes(tiny_wav_bytes())
        pcm = b"\x09\x00" * 128
        calls = []

        class FakeResponse:
            def __init__(self, status_code, payload=None, lines=None, text=""):
                self.status_code = status_code
                self._payload = payload or {}
                self._lines = lines or []
                self.text = text
                self.headers = {"content-type": "application/json"}

            def json(self):
                return dict(self._payload)

            def iter_lines(self, decode_unicode=False):
                for event in self._lines:
                    line = json.dumps(event)
                    yield line if decode_unicode else line.encode("utf-8")

        def fake_post(url, **kwargs):
            calls.append({"url": url, "json": kwargs.get("json"), "data": kwargs.get("data")})
            if url.endswith("/tts/voice_profile/prepare"):
                return FakeResponse(500, {"error": "Required input 'preferred_name' is invalid"})
            if url.endswith("/tts/synthesize_stream"):
                self.assertEqual(kwargs["json"]["speaker"], "default")
                self.assertNotIn("voice_id", kwargs["json"])
                return FakeResponse(
                    200,
                    {},
                    [
                        {"type": "audio_meta", "sample_rate": 24000, "channels": 1, "format": "pcm_s16le"},
                        {
                            "type": "audio_chunk",
                            "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                            "byte_length": len(pcm),
                            "sample_rate": 24000,
                        },
                        {"type": "tts_segment_end", "audio_url": "/audio/default-fallback.wav"},
                    ],
                )
            return FakeResponse(404, {"error": "unexpected_url"}, text="unexpected_url")

        try:
            main.requests.post = fake_post
            events = list(
                main._iter_tts_segment_stream_events(
                    "第一段。",
                    "neutral",
                    None,
                    {
                        "user_id": "user_demo",
                        "persona_id": "persona_son",
                        "voice_id": "son_voice_001",
                        "voice_provider": "qwen3_tts",
                        "voice_config": {"source_audio_path": str(ref), "source_filename": ref.name},
                    },
                )
            )
        finally:
            main.requests.post = old_post
            ref.unlink(missing_ok=True)

        self.assertIn("audio_chunk", [event["type"] for event in events])
        self.assertEqual([call["url"].rsplit("/", 1)[-1] for call in calls], ["prepare", "synthesize_stream"])
        end = [event for event in events if event["type"] == "tts_segment_end"][-1]
        self.assertTrue(end["voice_fallback"])
        self.assertEqual(end["voice_provider_used"], "default")
        self.assertIn("preferred_name", end["voice_fallback_reason"])

    def test_voice_http_upload_status_reset(self):
        class FakeUploadFile:
            filename = "ref.wav"
            content_type = "audio/wav"

            async def read(self):
                return tiny_wav_bytes()

        with tempfile.TemporaryDirectory() as tmp:
            old_dir = main.VOICE_CLONE_DIR
            old_profiles = main.VOICE_PROFILES
            old_sessions = main.SESSION_VOICE_IDS
            old_path = main.VOICE_PROFILES_PATH
            try:
                main.VOICE_CLONE_DIR = Path(tmp)
                main.VOICE_PROFILES_PATH = Path(tmp) / "voice_profiles.json"
                main.VOICE_PROFILES = {}
                main.SESSION_VOICE_IDS = {}
                result = asyncio.run(main.upload_tts_voice_reference(FakeUploadFile(), person_id="unit-session", ref_text=""))
                self.assertTrue(result["ok"])
                status = main.tts_voice_status(person_id="unit-session")
                self.assertTrue(status["voice_clone_enabled"])
                reset = main.reset_tts_voice({"person_id": "unit-session"})
                self.assertTrue(reset["ok"])
                status = main.tts_voice_status(person_id="unit-session")
                self.assertFalse(status["voice_clone_enabled"])
            finally:
                main.VOICE_CLONE_DIR = old_dir
                main.VOICE_PROFILES_PATH = old_path
                main.VOICE_PROFILES = old_profiles
                main.SESSION_VOICE_IDS = old_sessions


class TTSAudioEventStreamerTest(unittest.TestCase):
    def test_streamer_emits_ordered_audio_chunks(self):
        old = main._post_tts_segment_pcm
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        pcm = b"\x01\x00" * 4096

        def fake_tts(text, emotion, voice_profile):
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "audio_url": "/audio/fake.wav",
            }

        try:
            main._post_tts_segment_pcm = fake_tts
            main.TTS_REALTIME_STREAM_ENABLED = False
            streamer = main.TTSAudioEventStreamer("unit-session", "neutral", None)
            streamer.push_final_text("这是很完整的第一句话。这里也是完整的第二句话。")
            events = list(streamer.iter_until_done())
            types = [event["type"] for event in events]
            self.assertIn("tts_segment_start", types)
            self.assertIn("audio_meta", types)
            self.assertIn("audio_chunk", types)
            self.assertIn("tts_segment_end", types)
            self.assertEqual(streamer.audio_urls, ["/audio/fake.wav", "/audio/fake.wav"])
        finally:
            main._post_tts_segment_pcm = old
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime

    def test_parallel_tts_keeps_audio_events_ordered(self):
        old_tts = main._post_tts_segment_pcm
        old_parallel = main.TTS_PARALLEL_SEGMENTS
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        pcm = b"\x02\x00" * 512
        calls = []

        def fake_tts(text, emotion, voice_profile):
            calls.append(text)
            if "第一段" in text:
                time.sleep(0.12)
            else:
                time.sleep(0.01)
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "audio_url": f"/audio/{text}.wav",
            }

        try:
            main._post_tts_segment_pcm = fake_tts
            main.TTS_PARALLEL_SEGMENTS = 2
            main.TTS_REALTIME_STREAM_ENABLED = False
            streamer = main.TTSAudioEventStreamer("unit-session", "neutral", None)
            streamer._enqueue_segment("第一段。")
            streamer._enqueue_segment("第二段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            starts = [event["segment_id"] for event in events if event["type"] == "tts_segment_start"]
            self.assertEqual(starts, [0, 1])
            self.assertEqual(streamer.audio_urls, ["/audio/第一段。.wav", "/audio/第二段。.wav"])
            self.assertEqual(set(calls), {"第一段。", "第二段。"})
        finally:
            main._post_tts_segment_pcm = old_tts
            main.TTS_PARALLEL_SEGMENTS = old_parallel
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime

    def test_realtime_tts_forwards_audio_chunk_immediately(self):
        old_stream = main._iter_tts_segment_stream_events
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        pcm = b"\x03\x00" * 256

        def fake_stream(text, emotion, voice_profile):
            yield {"type": "audio_meta", "sample_rate": 24000, "channels": 1, "format": "pcm_s16le"}
            yield {
                "type": "audio_chunk",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "byte_length": len(pcm),
                "sample_rate": 24000,
            }
            yield {"type": "tts_segment_end", "audio_url": "/audio/realtime.wav", "pcm_bytes": len(pcm), "sample_rate": 24000}

        try:
            main._iter_tts_segment_stream_events = fake_stream
            main.TTS_REALTIME_STREAM_ENABLED = True
            streamer = main.TTSAudioEventStreamer("unit-session", "neutral", None)
            streamer._enqueue_segment("第一段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            types = [event["type"] for event in events]
            self.assertIn("audio_chunk", types)
            self.assertEqual(streamer.audio_urls, ["/audio/realtime.wav"])
            self.assertTrue(streamer.snapshot_metrics()["true_model_streaming"])
        finally:
            main._iter_tts_segment_stream_events = old_stream
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime

    def test_realtime_tts_uses_persona_clone_voice_profile(self):
        old_stream = main._iter_tts_segment_stream_events
        old_tts = main._post_tts_segment_pcm
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        ref = Path(tempfile.gettempdir()) / f"persona-realtime-{time.time():.6f}.wav"
        ref.write_bytes(tiny_wav_bytes())
        stream_calls = []
        pcm_calls = []
        pcm = b"\x05\x00" * 256

        def fake_stream(text, emotion, voice_profile, persona_voice=None):
            stream_calls.append({
                "text": text,
                "voice_profile": dict(voice_profile or {}),
                "persona_voice": dict(persona_voice or {}),
            })
            yield {
                "type": "tts_segment_start",
                "voice_provider_used": "qwen3_tts_vc_realtime",
                "voice_profile_id_used": "son_voice_001:realtime",
                "voice_clone_mode": "realtime_voice_id",
                "true_model_streaming": True,
            }
            yield {"type": "audio_meta", "sample_rate": 24000, "channels": 1, "format": "pcm_s16le"}
            yield {
                "type": "audio_chunk",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "byte_length": len(pcm),
                "sample_rate": 24000,
            }
            yield {
                "type": "tts_segment_end",
                "audio_url": "/audio/persona-realtime.wav",
                "pcm_bytes": len(pcm),
                "sample_rate": 24000,
                "voice_provider_used": "qwen3_tts_vc_realtime",
                "voice_profile_id_used": "son_voice_001:realtime",
                "voice_clone_mode": "realtime_voice_id",
            }

        def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
            pcm_calls.append(text)
            return {"ok": False, "error": "should_not_use_pcm"}

        try:
            main._iter_tts_segment_stream_events = fake_stream
            main._post_tts_segment_pcm = fake_tts
            main.TTS_REALTIME_STREAM_ENABLED = True
            streamer = main.TTSAudioEventStreamer(
                "unit-session",
                "neutral",
                None,
                persona={
                    "id": "persona_son",
                    "user_id": "user_demo",
                    "voice_id": "son_voice_001",
                    "voice_provider": "qwen3_tts",
                    "voice_config": {"source_audio_path": str(ref), "source_filename": ref.name},
                },
            )
            streamer._enqueue_segment("第一段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            self.assertEqual(pcm_calls, [])
            self.assertEqual(stream_calls[0]["persona_voice"]["voice_id"], "son_voice_001")
            self.assertIn("audio_chunk", [event["type"] for event in events])
            metrics = streamer.snapshot_metrics()
            self.assertTrue(metrics["true_model_streaming"])
            self.assertEqual(metrics["voice_clone_mode"], "realtime_voice_id")
            self.assertEqual(metrics["voice_profile_id_used"], "son_voice_001:realtime")
        finally:
            main._iter_tts_segment_stream_events = old_stream
            main._post_tts_segment_pcm = old_tts
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            ref.unlink(missing_ok=True)

    def test_realtime_tts_uses_session_clone_voice_profile(self):
        old_stream = main._iter_tts_segment_stream_events
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        ref = Path(tempfile.gettempdir()) / f"session-realtime-{time.time():.6f}.wav"
        ref.write_bytes(tiny_wav_bytes())
        stream_calls = []
        pcm = b"\x06\x00" * 256

        def fake_stream(text, emotion, voice_profile, persona_voice=None):
            stream_calls.append(dict(voice_profile or {}))
            yield {"type": "audio_meta", "sample_rate": 24000, "channels": 1, "format": "pcm_s16le"}
            yield {
                "type": "audio_chunk",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "byte_length": len(pcm),
                "sample_rate": 24000,
                "voice_provider_used": "qwen3_tts_vc_realtime",
            }
            yield {
                "type": "tts_segment_end",
                "audio_url": "/audio/session-realtime.wav",
                "pcm_bytes": len(pcm),
                "sample_rate": 24000,
                "voice_provider_used": "qwen3_tts_vc_realtime",
                "voice_profile_id_used": "session_voice_001:realtime",
                "voice_clone_mode": "realtime_voice_id",
            }

        try:
            main._iter_tts_segment_stream_events = fake_stream
            main.TTS_REALTIME_STREAM_ENABLED = True
            streamer = main.TTSAudioEventStreamer(
                "unit-session",
                "neutral",
                {
                    "voice_id": "session_voice_001",
                    "session_id": "unit-session",
                    "reference_audio_path": str(ref),
                    "filename": ref.name,
                    "content_type": "audio/wav",
                    "ref_text": "",
                },
            )
            streamer._enqueue_segment("第一段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            self.assertEqual(stream_calls[0]["voice_id"], "session_voice_001")
            self.assertIn("audio_chunk", [event["type"] for event in events])
            self.assertTrue(streamer.snapshot_metrics()["true_model_streaming"])
        finally:
            main._iter_tts_segment_stream_events = old_stream
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            ref.unlink(missing_ok=True)

    def test_persona_voice_overrides_session_clone_voice_profile(self):
        old_tts = main._post_tts_segment_pcm
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        session_ref = Path(tempfile.gettempdir()) / f"session-override-{time.time():.6f}.wav"
        persona_ref = Path(tempfile.gettempdir()) / f"persona-override-{time.time():.6f}.wav"
        session_ref.write_bytes(tiny_wav_bytes())
        persona_ref.write_bytes(tiny_wav_bytes())
        calls = []

        def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
            calls.append({
                "voice_profile": dict(voice_profile or {}),
                "persona_voice": dict(persona_voice or {}),
            })
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": "AAAAAA==",
                "pcm_bytes": 4,
                "audio_url": "/audio/persona-override.wav",
                "voice_provider_used": "qwen3_tts",
            }

        try:
            main._post_tts_segment_pcm = fake_tts
            main.TTS_REALTIME_STREAM_ENABLED = False
            streamer = main.TTSAudioEventStreamer(
                "unit-session",
                "neutral",
                {
                    "voice_id": "session_voice_001",
                    "session_id": "unit-session",
                    "reference_audio_path": str(session_ref),
                    "filename": session_ref.name,
                    "content_type": "audio/wav",
                    "ref_text": "",
                },
                persona={
                    "id": "persona_son",
                    "user_id": "unit-session",
                    "voice_id": "son_voice_001",
                    "voice_provider": "qwen3_tts",
                    "voice_config": {"source_audio_path": str(persona_ref), "source_filename": persona_ref.name},
                },
            )
            streamer._enqueue_segment("第一段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            self.assertEqual(calls[0]["voice_profile"], {})
            self.assertEqual(calls[0]["persona_voice"]["voice_id"], "son_voice_001")
            self.assertEqual(streamer.tts_mode, "persona_voice")
            self.assertIn("audio_chunk", [event["type"] for event in events])
        finally:
            main._post_tts_segment_pcm = old_tts
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            session_ref.unlink(missing_ok=True)
            persona_ref.unlink(missing_ok=True)

    def test_realtime_clone_stream_falls_back_to_pcm_when_no_audio(self):
        old_stream = main._iter_tts_segment_stream_events
        old_tts = main._post_tts_segment_pcm
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        ref = Path(tempfile.gettempdir()) / f"fallback-realtime-{time.time():.6f}.wav"
        ref.write_bytes(tiny_wav_bytes())
        fallback_calls = []
        pcm = b"\x07\x00" * 256

        def fake_stream(text, emotion, voice_profile, persona_voice=None):
            yield {"type": "tts_error", "error": "prepare_failed"}

        def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
            fallback_calls.append({
                "text": text,
                "persona_voice": dict(persona_voice or {}),
            })
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "pcm_bytes": len(pcm),
                "audio_url": "/audio/fallback.wav",
                "voice_provider_used": "qwen3_tts",
            }

        try:
            main._iter_tts_segment_stream_events = fake_stream
            main._post_tts_segment_pcm = fake_tts
            main.TTS_REALTIME_STREAM_ENABLED = True
            streamer = main.TTSAudioEventStreamer(
                "unit-session",
                "neutral",
                None,
                persona={
                    "id": "persona_son",
                    "user_id": "user_demo",
                    "voice_id": "son_voice_001",
                    "voice_provider": "qwen3_tts",
                    "voice_config": {"source_audio_path": str(ref), "source_filename": ref.name},
                },
            )
            streamer._enqueue_segment("第一段。")
            streamer.segment_queue.put(None)
            events = list(streamer.iter_until_done())
            self.assertEqual(fallback_calls[0]["persona_voice"]["voice_id"], "son_voice_001")
            self.assertIn("audio_chunk", [event["type"] for event in events])
            self.assertEqual(streamer.audio_urls, ["/audio/fallback.wav"])
        finally:
            main._iter_tts_segment_stream_events = old_stream
            main._post_tts_segment_pcm = old_tts
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            ref.unlink(missing_ok=True)

    def test_quick_ack_bypasses_realtime_tts_by_default(self):
        old_stream = main._iter_tts_segment_stream_events
        old_tts = main._post_tts_segment_pcm
        old_enabled = main.ENABLE_TTS_QUICK_ACK
        old_realtime = main.TTS_REALTIME_STREAM_ENABLED
        old_quick_realtime = getattr(main, "TTS_QUICK_ACK_REALTIME_ENABLED", False)
        pcm = b"\x04\x00" * 256
        realtime_calls = []
        pcm_calls = []

        def fake_stream(text, emotion, voice_profile):
            realtime_calls.append(text)
            yield {"type": "tts_error", "error": "should_not_use_realtime_for_quick_ack"}

        def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
            pcm_calls.append((text, cache_enabled))
            return {
                "ok": True,
                "sample_rate": 24000,
                "channels": 1,
                "format": "pcm_s16le",
                "pcm_b64": base64.b64encode(pcm).decode("ascii"),
                "audio_url": "/audio/quick-ack.wav",
            }

        try:
            main._iter_tts_segment_stream_events = fake_stream
            main._post_tts_segment_pcm = fake_tts
            main.ENABLE_TTS_QUICK_ACK = True
            main.TTS_REALTIME_STREAM_ENABLED = True
            main.TTS_QUICK_ACK_REALTIME_ENABLED = False
            streamer = main.TTSAudioEventStreamer("unit-session", "neutral", None)
            streamer.push_quick_ack("我在听。")
            streamer.finish_text()
            events = list(streamer.iter_until_done())
            self.assertEqual(realtime_calls, [])
            self.assertEqual(pcm_calls, [("我在听。", True)])
            self.assertIn("audio_chunk", [event["type"] for event in events])
            self.assertEqual(streamer.audio_urls, ["/audio/quick-ack.wav"])
        finally:
            main._iter_tts_segment_stream_events = old_stream
            main._post_tts_segment_pcm = old_tts
            main.ENABLE_TTS_QUICK_ACK = old_enabled
            main.TTS_REALTIME_STREAM_ENABLED = old_realtime
            main.TTS_QUICK_ACK_REALTIME_ENABLED = old_quick_realtime


class FirstAudioLatencyFixTest(unittest.TestCase):
    def test_llm_stream_http_timeout_uses_env_tuple(self):
        old_requests = main.requests
        calls = []

        class FakeResponse:
            status_code = 200
            text = ""

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"type": "end", "ok": True})

        class FakeRequests:
            @staticmethod
            def post(url, json=None, stream=False, timeout=None):
                calls.append({"url": url, "stream": stream, "timeout": timeout})
                return FakeResponse()

        try:
            main.requests = FakeRequests
            with patch.dict(os.environ, {"LLM_STREAM_CONNECT_TIMEOUT_SEC": "3", "LLM_STREAM_READ_TIMEOUT_SEC": "9"}):
                self.assertEqual(list(main.iter_llm_stream_token_text("你好")), [])
            self.assertEqual(calls[0]["timeout"], (3, 9))
            self.assertTrue(calls[0]["stream"])
        finally:
            main.requests = old_requests

    def test_stream_response_times_out_before_first_llm_token(self):
        old_stream = chat_graph_module.iter_llm_stream_token_text

        class FakeTTSStreamer:
            segment_meta = {}

            def __init__(self):
                self.final_text = ""
                self.original_text = ""
                self.finished = False

            def drain_events(self):
                return iter(())

            def push_delta(self, text):
                raise AssertionError("slow LLM token should not be consumed after first-token timeout")

            def push_final_text(self, text):
                self.final_text = text

            def mark_original_text(self, text):
                self.original_text = text

            def finish_text(self):
                self.finished = True

            def iter_until_done(self):
                return iter(())

        def slow_stream(prompt):
            time.sleep(0.2)
            yield "这句来得太慢"

        state = {
            "session_id": "unit-llm-timeout",
            "turn_id": 1,
            "user_text": "你好",
            "normalized_text": "你好",
            "intent": "chat",
            "slots": {},
            "emotion": "neutral",
            "memory_retrieved": {"skipped": True},
            "tool_results": {},
            "sensor_risk_context": {},
        }
        streamer = FakeTTSStreamer()
        try:
            chat_graph_module.iter_llm_stream_token_text = slow_stream
            with patch.dict(os.environ, {"LLM_FIRST_TOKEN_TIMEOUT_SEC": "0.05"}):
                start = time.perf_counter()
                events = list(main.chat_graph._stream_response_and_tts(state, streamer, start))
                elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 0.15)
            self.assertEqual([event["type"] for event in events if event.get("type") == "token"], [])
            self.assertEqual(state["stream_metrics"].get("llm_timeout_reason"), "first_token_timeout")
            self.assertIn("stream_first_token_timeout", state["decision_result"].get("llm_meta", ""))
            self.assertTrue(streamer.final_text)
            self.assertTrue(streamer.finished)
        finally:
            chat_graph_module.iter_llm_stream_token_text = old_stream

    def test_persist_persona_realtime_voice_profile_decodes_json_configs(self):
        old_asset_service = main.persona_asset_service
        old_persona_service = main.persona_service
        updated_assets = []
        bound_payloads = []

        class FakeStore:
            def get_voice_asset(self, user_id, persona_id, voice_id):
                return {
                    "voice_config": json.dumps({"source_audio_path": "/tmp/ref.wav", "source_filename": "ref.wav"})
                }

            def update_voice_asset(self, user_id, persona_id, voice_id, updates):
                updated_assets.append(updates)
                return updates

        class FakeAssetService:
            store = FakeStore()

        class FakePersonaService:
            def bind_persona_voice(self, user_id, persona_id, payload):
                bound_payloads.append(payload)
                return payload

        persona_voice = {
            "user_id": "user_demo",
            "persona_id": "persona_demo",
            "voice_id": "voice_demo",
            "voice_name": "测试音色",
            "voice_provider": "qwen3_tts",
            "voice_config": json.dumps({"source_audio_path": "/tmp/ref.wav", "source_filename": "ref.wav"}),
        }
        prepared = {
            "voice_profile_id": "voice_demo:realtime",
            "voice": "qwen-tts-vc-demo",
            "target_model": main.DASHSCOPE_TTS_VC_REALTIME_MODEL,
        }

        try:
            main.persona_asset_service = FakeAssetService()
            main.persona_service = FakePersonaService()
            main._persist_persona_realtime_voice_profile(persona_voice, prepared)
            self.assertEqual(updated_assets[0]["voice_config"]["realtime_voice"], "qwen-tts-vc-demo")
            self.assertEqual(bound_payloads[0]["voice_config"]["realtime_voice_profile_id"], "voice_demo:realtime")
            self.assertIsInstance(persona_voice["voice_config"], dict)
        finally:
            main.persona_asset_service = old_asset_service
            main.persona_service = old_persona_service

    def test_existing_persona_realtime_voice_skips_prepare(self):
        ref = Path(tempfile.gettempdir()) / f"persona-realtime-cache-{time.time():.6f}.wav"
        ref.write_bytes(tiny_wav_bytes())
        old_post = main.requests.post

        def fail_post(*args, **kwargs):
            raise AssertionError("existing realtime voice should skip prepare HTTP call")

        persona_voice = {
            "user_id": "user_demo",
            "persona_id": "persona_demo",
            "voice_id": "voice_demo",
            "voice_config": {
                "source_audio_path": str(ref),
                "source_filename": ref.name,
                "realtime_voice_profile_id": "voice_demo:realtime",
                "realtime_voice": "qwen-tts-vc-ready",
                "realtime_target_model": main.DASHSCOPE_TTS_VC_REALTIME_MODEL,
            },
        }
        try:
            main.requests.post = fail_post
            prepared = main._ensure_realtime_voice_profile_prepared(None, persona_voice, timeout=1)
            self.assertTrue(prepared["ok"])
            self.assertTrue(prepared["cache_hit"])
            self.assertEqual(prepared["voice"], "qwen-tts-vc-ready")
            self.assertEqual(prepared["prepare_ms"], 0.0)
        finally:
            main.requests.post = old_post
            ref.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
