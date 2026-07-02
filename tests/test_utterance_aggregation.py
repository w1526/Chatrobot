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


from cognitive_module.main import app, clear_audio_session, resolve_session_id  # noqa: E402
from cognitive_module.api import routes  # noqa: E402
from cognitive_module.utterance_aggregator import UtteranceAggregator  # noqa: E402


class FakeAggregator:
    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.calls = []
        self.cleared = []

    def decide(self, session_id, text, *, working_context=None, recent_turns=None):
        self.calls.append(
            {
                "session_id": session_id,
                "text": text,
                "working_context": working_context,
                "recent_turns": recent_turns,
            }
        )
        if self.decisions:
            return dict(self.decisions.pop(0))
        return {
            "status": "ready",
            "merged_text": text,
            "confidence": 1.0,
            "reason": "default",
            "should_reply": True,
            "elapsed_ms": 0.0,
            "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": 0.0}],
        }

    def clear(self, session_id):
        self.cleared.append(session_id)


class RaisingAggregator:
    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def decide(self, session_id, text, *, working_context=None, recent_turns=None):
        self.calls.append({"session_id": session_id, "text": text})
        raise self.exc

    def clear(self, session_id):
        pass


def _patch_audio_asr(monkeypatch, texts):
    values = list(texts)

    def fake_asr(*args, **kwargs):
        text = values.pop(0)
        return True, text, "", "neutral", [{"node": "asr.transcribe", "elapsed_ms": 1.0}]

    monkeypatch.setattr(routes, "run_asr_and_emotion_for_audio", fake_asr)


def _post_final(client: TestClient, person_id: str, chunk_id: int = 0):
    return client.post(
        "/api/chat/audio/chunk",
        data={"person_id": person_id, "chunk_id": str(chunk_id), "is_final": "true"},
        files={"file": (f"chunk_{chunk_id}.webm", b"fake-audio-bytes", "audio/webm")},
    )


def _ndjson_events(resp):
    return [json.loads(line) for line in resp.text.splitlines() if line.strip()]


def test_utterance_aggregator_default_timeout_is_two_seconds():
    aggregator = UtteranceAggregator(lambda *args, **kwargs: ("{}", ""))

    assert aggregator.llm_timeout_s == 2


def test_audio_chunk_pending_does_not_enter_chat_stream(monkeypatch):
    client = TestClient(app)
    sid = "utterance-pending"
    clear_audio_session(sid)
    aggregator = FakeAggregator(
        [
            {
                "status": "wait",
                "merged_text": "今天",
                "confidence": 0.34,
                "reason": "等待地点和询问目标",
                "should_reply": False,
                "elapsed_ms": 12.5,
                "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": 12.5}],
            }
        ]
    )
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["今天"])

    def fail_stream(*args, **kwargs):
        raise AssertionError("pending utterance should not enter chat graph")

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fail_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert [event["type"] for event in events] == ["utterance_pending"]
    assert events[0]["buffer_text"] == "今天"
    assert events[0]["reason"] == "等待地点和询问目标"
    assert events[0]["expires_in_ms"] > 0
    assert any(item["node"] == "utterance_aggregation.llm" for item in events[0]["node_timings"])
    assert aggregator.calls[0]["session_id"] == resolve_session_id(sid)


def test_audio_chunk_ready_uses_merged_text_for_transcript_and_graph(monkeypatch):
    client = TestClient(app)
    sid = "utterance-ready"
    clear_audio_session(sid)
    aggregator = FakeAggregator(
        [
            {
                "status": "ready",
                "merged_text": "今天上海天气怎么样",
                "confidence": 0.94,
                "reason": "已形成天气查询",
                "should_reply": True,
                "elapsed_ms": 10.0,
                "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": 10.0}],
            }
        ]
    )
    seen = []
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["上海天气怎么样"])

    def fake_stream(person_id, text, **kwargs):
        seen.append((person_id, text, kwargs))
        yield {"type": "token", "text": "上海今天多云。"}
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "上海今天多云。"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = _post_final(client, sid, chunk_id=1)
    events = _ndjson_events(resp)

    assert [event["type"] for event in events] == ["state", "transcript", "token", "done"]
    assert events[1]["user_text"] == "今天上海天气怎么样"
    assert seen[0][1] == "今天上海天气怎么样"
    assert any(item["node"] == "utterance_aggregation.llm" for item in seen[0][2]["extra_node_timings_prefix"])


def test_text_stream_events_include_isolation_context(monkeypatch):
    client = TestClient(app)
    sid = "isolation-text"
    seen = []

    def fake_stream(person_id, text, **kwargs):
        seen.append((person_id, text, kwargs))
        yield {"type": "token", "text": "收到"}
        yield {"type": "done", "session_id": person_id, "user_text": text, "response": "收到"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = client.post(
        "/api/chat/text/stream",
        json={"person_id": sid, "text": "你好", "client_turn_id": 77},
    )
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert [event["type"] for event in events] == ["token", "done"]
    stream_ids = {event.get("stream_id") for event in events}
    turn_ids = {event.get("turn_id") for event in events}
    client_turn_ids = {event.get("client_turn_id") for event in events}
    assert seen[0][2]["turn_context"]["session_id"] == resolve_session_id(sid)
    assert len(stream_ids) == 1
    assert next(iter(stream_ids))
    assert len(turn_ids) == 1
    assert next(iter(turn_ids)) >= 1
    assert client_turn_ids == {77}
    assert all(event.get("person_id") == resolve_session_id(sid) for event in events)


def test_audio_chunk_pending_event_includes_isolation_context(monkeypatch):
    client = TestClient(app)
    sid = "isolation-pending"
    clear_audio_session(sid)
    aggregator = FakeAggregator(
        [
            {
                "status": "wait",
                "merged_text": "今天",
                "confidence": 0.34,
                "reason": "等待地点",
                "should_reply": False,
                "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": 1.0}],
            }
        ]
    )
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["今天"])

    resp = client.post(
        "/api/chat/audio/chunk",
        data={
            "person_id": sid,
            "chunk_id": "9",
            "is_final": "true",
            "client_turn_id": "88",
            "input_stream_id": "input-a",
        },
        files={"file": ("chunk_9.webm", b"fake-audio-bytes", "audio/webm")},
    )
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert [event["type"] for event in events] == ["utterance_pending"]
    event = events[0]
    assert event["person_id"] == resolve_session_id(sid)
    assert event["client_turn_id"] == 88
    assert event["input_stream_id"] == "input-a"
    assert event["turn_id"] >= 1
    assert event["stream_id"]


def test_audio_chunk_fail_open_when_aggregator_returns_invalid(monkeypatch):
    client = TestClient(app)
    sid = "utterance-fail-open"
    clear_audio_session(sid)
    seen = []
    aggregator = FakeAggregator([{"status": "broken", "merged_text": "", "node_timings": []}])
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["今天天气怎么样"])

    def fake_stream(person_id, text, **kwargs):
        seen.append(text)
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "ok"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert any(event.get("type") == "transcript" and event.get("user_text") == "今天天气怎么样" for event in events)
    assert seen == ["今天天气怎么样"]


def test_audio_chunk_fail_open_when_aggregator_times_out(monkeypatch):
    client = TestClient(app)
    sid = "utterance-timeout-fail-open"
    clear_audio_session(sid)
    seen = []
    aggregator = RaisingAggregator(TimeoutError("utterance judge timeout"))
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["今天天气怎么样"])

    def fake_stream(person_id, text, **kwargs):
        seen.append((person_id, text, kwargs))
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "ok"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert resp.status_code == 200
    assert [event["type"] for event in events] == ["state", "transcript", "done"]
    assert events[1]["user_text"] == "今天天气怎么样"
    assert seen[0][1] == "今天天气怎么样"
    assert any(
        item["node"] == "utterance_aggregation.llm"
        and item["elapsed_ms"] == 0.0
        and item.get("status") == "fail_open"
        for item in seen[0][2]["extra_node_timings_prefix"]
    )


def test_audio_chunk_high_risk_bypasses_wait(monkeypatch):
    client = TestClient(app)
    sid = "utterance-risk"
    clear_audio_session(sid)
    seen = []
    aggregator = FakeAggregator([])
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["我胸口很痛"])

    def fake_stream(person_id, text, **kwargs):
        seen.append(text)
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "已进入高风险流程"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert aggregator.calls == []
    assert seen == ["我胸口很痛"]
    assert any(event.get("type") == "transcript" for event in events)


def test_audio_chunk_cancel_clears_buffer_and_enters_graph(monkeypatch):
    client = TestClient(app)
    sid = "utterance-cancel"
    resolved = resolve_session_id(sid)
    clear_audio_session(sid)
    seen = []
    aggregator = FakeAggregator([])
    monkeypatch.setattr(routes, "UTTERANCE_AGGREGATION_ENABLED", True, raising=False)
    monkeypatch.setattr(routes, "utterance_aggregator", aggregator, raising=False)
    _patch_audio_asr(monkeypatch, ["算了"])

    def fake_stream(person_id, text, **kwargs):
        seen.append(text)
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "好的，取消。"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_stream)

    resp = _post_final(client, sid)
    events = _ndjson_events(resp)

    assert aggregator.cleared == [resolved]
    assert aggregator.calls == []
    assert seen == ["算了"]
    assert any(event.get("type") == "transcript" and event.get("user_text") == "算了" for event in events)
