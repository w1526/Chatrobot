from fastapi.testclient import TestClient

from cognitive_module.device_audio.routes import DeviceAudioRuntime, DeviceCommandSubmitter
from cognitive_module.main import app


def test_device_audio_capabilities_exposes_ws_contract():
    client = TestClient(app)

    resp = client.get("/api/device/audio/capabilities")

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["websocket"] == "/ws/device/audio"
    assert data["audio"]["sample_rate"] == 16000
    assert data["audio"]["sample_format"] == "pcm_s16le"
    assert data["voice_gate"]["wake_speaker_lock"] is True


def test_device_audio_reset_returns_standby():
    client = TestClient(app)

    resp = client.post("/api/device/audio/reset", json={"person_id": "device-test"})

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["voice_state"] == "standby"


def test_fixed_reply_uses_fixed_reply_stream_not_chat_stream():
    import asyncio

    class FakeChatGraph:
        def __init__(self):
            self.chat_calls = []
            self.fixed_calls = []

        def iter_stream_events(self, *args, **kwargs):
            self.chat_calls.append((args, kwargs))
            yield {"type": "token", "text": "wrong"}

        def iter_fixed_reply_events(self, *args, **kwargs):
            self.fixed_calls.append((args, kwargs))
            yield {"type": "token", "text": "我在"}
            yield {"type": "tts_segment_start", "text": "我在"}

    chat_graph = FakeChatGraph()
    rt = DeviceAudioRuntime(
        chat_graph=chat_graph,
        resolve_person_id=lambda raw, *args, **kwargs: raw,
        resolve_ws_person_id=lambda raw, secret: raw,
        resolve_ws_persona=lambda person_id, persona_id="": {},
        begin_turn_context=lambda person_id, **kwargs: {
            "session_id": person_id,
            "turn_id": 1,
            "stream_id": "stream-test",
        },
        external_stream_event=lambda turn_context, event: {**event, "session_id": turn_context["session_id"]},
    )
    submitter = DeviceCommandSubmitter(rt, person_id="device-test", persona={})

    asyncio.run(submitter.submit_fixed_reply("我在", utterance_id="utt-1", reason="wake_word_only"))

    assert chat_graph.chat_calls == []
    assert len(chat_graph.fixed_calls) == 1
    assert chat_graph.fixed_calls[0][0][1] == "我在"
    events = []
    while not submitter.queue.empty():
        events.append(submitter.queue.get_nowait())
    assert events[0]["type"] == "fixed_reply"
    assert any(event["type"] == "tts_segment_start" for event in events)


def test_device_audio_reset_accepts_device_secret(monkeypatch):
    monkeypatch.setenv("DEVICE_SECRET_KEY", "test-device-secret")
    client = TestClient(app)

    resp = client.post(
        "/api/device/audio/reset",
        json={"person_id": "device-test", "secretKey": "test-device-secret"},
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["voice_state"] == "standby"
