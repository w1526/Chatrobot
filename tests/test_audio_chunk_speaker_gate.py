from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SCOPEMEM_PROFILE", "balanced")


from cognitive_module.api import routes  # noqa: E402
from cognitive_module.device_audio.voice_gate import VoiceFeatures  # noqa: E402
from cognitive_module.main import app, clear_audio_session, resolve_session_id  # noqa: E402


ACTIVE = (1.0, 0.0, 0.0)
OTHER = (0.0, 1.0, 0.0)


def _ndjson_events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


def _patch_audio_asr(monkeypatch, texts):
    values = list(texts)

    def fake_asr(*args, **kwargs):
        text = values.pop(0)
        return True, text, "", "neutral", [{"node": "asr.transcribe", "elapsed_ms": 1.0}]

    monkeypatch.setattr(routes, "run_asr_and_emotion_for_audio", fake_asr)


def _patch_speaker_features(monkeypatch, embeddings):
    values = list(embeddings)

    def fake_features(*args, **kwargs):
        return VoiceFeatures(
            duration_ms=900,
            rms=0.12,
            snr_db=18.0,
            embedding=values.pop(0),
            is_echo=False,
        )

    monkeypatch.setattr(routes, "_chat_audio_voice_features", fake_features, raising=False)


def _post_final(client: TestClient, person_id: str, chunk_id: int = 0):
    return client.post(
        "/api/chat/audio/chunk",
        data={"person_id": person_id, "chunk_id": str(chunk_id), "is_final": "true"},
        files={"file": (f"chunk_{chunk_id}.webm", b"fake-audio-bytes", "audio/webm")},
    )


def test_audio_chunk_speaker_gate_requires_wake_word(monkeypatch):
    client = TestClient(app)
    sid = "audio-gate-needs-wake"
    clear_audio_session(sid)
    monkeypatch.setattr(routes, "CHAT_AUDIO_SPEAKER_GATE_ENABLED", True, raising=False)
    _patch_audio_asr(monkeypatch, ["帮我查天气"])
    _patch_speaker_features(monkeypatch, [ACTIVE])

    def fail_stream(*args, **kwargs):
        raise AssertionError("unwoken audio should not enter chat graph")

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fail_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert [event["type"] for event in events] == ["speaker_reject"]
    assert events[0]["reason"] == "wake_not_detected"
    assert events[0]["person_id"] == resolve_session_id(sid)


def test_audio_chunk_speaker_gate_locks_wake_speaker_and_rejects_other(monkeypatch):
    client = TestClient(app)
    sid = "audio-gate-locks-speaker"
    clear_audio_session(sid)
    monkeypatch.setattr(routes, "CHAT_AUDIO_SPEAKER_GATE_ENABLED", True, raising=False)
    _patch_audio_asr(monkeypatch, ["小伴小伴帮我查天气", "帮我开灯"])
    _patch_speaker_features(monkeypatch, [ACTIVE, OTHER])
    seen = []

    def fake_stream(person_id, text, **kwargs):
        seen.append((person_id, text))
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "ok"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    first = _post_final(client, sid, chunk_id=1)
    first_events = _ndjson_events(first)

    assert first.status_code == 200
    assert first_events[0]["type"] == "speaker_pass"
    assert first_events[0]["reason"] == "wake_locked"
    assert any(event.get("type") == "transcript" and event.get("user_text") == "帮我查天气" for event in first_events)
    assert seen == [(resolve_session_id(sid), "帮我查天气")]

    second = _post_final(client, sid, chunk_id=2)
    second_events = _ndjson_events(second)

    assert second.status_code == 200
    assert [event["type"] for event in second_events] == ["speaker_reject"]
    assert second_events[0]["reason"] == "speaker_reject"
    assert seen == [(resolve_session_id(sid), "帮我查天气")]


def test_audio_chunk_wake_word_only_replies_when_speaker_features_unavailable(monkeypatch):
    client = TestClient(app)
    sid = "audio-gate-wake-only-feature-fail"
    clear_audio_session(sid)
    monkeypatch.setattr(routes, "CHAT_AUDIO_SPEAKER_GATE_ENABLED", True, raising=False)
    _patch_audio_asr(monkeypatch, ["小伴小伴"])

    def fail_features(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'funasr'")

    def fake_decide(*args, **kwargs):
        return {
            "status": "wait",
            "merged_text": "小伴小伴",
            "confidence": 0.8,
            "reason": "只有唤醒词，等待后续指令",
            "should_reply": False,
            "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": 0.0}],
        }

    fixed_replies = []

    def fake_fixed_reply(person_id, reply_text, **kwargs):
        fixed_replies.append((person_id, reply_text, kwargs.get("trace_source")))
        yield {"type": "token", "text": reply_text}
        yield {"type": "done", "person_id": person_id, "user_text": "", "response": reply_text}

    monkeypatch.setattr(routes, "_chat_audio_voice_features", fail_features, raising=False)
    monkeypatch.setattr(routes.utterance_aggregator, "decide", fake_decide)
    monkeypatch.setattr(routes.chat_graph, "iter_fixed_reply_events", fake_fixed_reply)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert any(event.get("type") == "wake_ack" and event.get("text") == "我在" for event in events)
    assert any(event.get("type") == "done" and event.get("response") == "我在" for event in events)
    assert fixed_replies == [(resolve_session_id(sid), "我在", "audio_chunk_wake_ack")]


def test_audio_chunk_partial_requests_final_when_target_speaker_stops(monkeypatch):
    client = TestClient(app)
    sid = "audio-gate-target-speaker-stop"
    resolved = resolve_session_id(sid)
    clear_audio_session(sid)
    monkeypatch.setattr(routes, "CHAT_AUDIO_SPEAKER_GATE_ENABLED", True, raising=False)

    gate = routes._chat_audio_gate_for_session(resolved)
    gate.reset()
    gate.on_wake(
        VoiceFeatures(duration_ms=900, rms=0.12, snr_db=18.0, embedding=ACTIVE),
        now_ms=0,
    )

    pcm_values = [b"\xe8\x03\x00\x00" * 4800, b"\xd0\x07\x00\x00" * 14400]

    def fake_upload_to_pcm16(*args, **kwargs):
        return pcm_values.pop(0)

    class FakeVerifier:
        def __init__(self):
            self.embeddings = [ACTIVE, OTHER]

        def extract_embedding(self, pcm):
            return self.embeddings.pop(0)

    monkeypatch.setattr(routes, "_chat_audio_upload_to_pcm16", fake_upload_to_pcm16)
    monkeypatch.setattr(routes, "_CHAT_AUDIO_SPEAKER_VERIFIER", FakeVerifier(), raising=False)

    first = client.post(
        "/api/chat/audio/chunk",
        data={
            "person_id": sid,
            "chunk_id": "1",
            "is_final": "false",
            "is_cumulative": "true",
            "input_stream_id": "stream-a",
        },
        files={"file": ("chunk_1.webm", b"owner-audio", "audio/webm")},
    )
    second = client.post(
        "/api/chat/audio/chunk",
        data={
            "person_id": sid,
            "chunk_id": "2",
            "is_final": "false",
            "is_cumulative": "true",
            "input_stream_id": "stream-a",
        },
        files={"file": ("chunk_2.webm", b"owner-plus-other-audio", "audio/webm")},
    )

    assert first.status_code == 200
    assert first.json()["force_final"] is False
    assert second.status_code == 200
    data = second.json()
    assert data["force_final"] is True
    assert data["target_speaker"]["reason"] == "target_speaker_timeout"
    assert data["target_speaker"]["target_absent_ms"] >= 900
