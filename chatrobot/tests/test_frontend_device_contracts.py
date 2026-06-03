from __future__ import annotations

import json


def test_frontend_state_event_redacts_sensitive_detail():
    from cognitive_module.frontend_state import frontend_state_event

    event = frontend_state_event(
        "alerting",
        phase="notification.high_risk",
        session_id="s1",
        detail={"phone": "13800138000", "note": "联系人 13800138000"},
    )

    assert event["type"] == "state"
    assert event["state"] == "alerting"
    assert event["detail"]["phone"] == "[redacted]"
    assert "13800138000" not in json.dumps(event, ensure_ascii=False)


def test_audio_final_transcript_replaces_partial_cache():
    from cognitive_module.main import clear_audio_session, merge_incremental_transcript

    sid = "final-merge-test"
    clear_audio_session(sid)
    assert merge_incremental_transcript(sid, "你好今天", is_final=False) == "你好今天"
    assert merge_incremental_transcript(sid, "今天天气怎么样", is_final=True) == "今天天气怎么样"
    clear_audio_session(sid)


def test_content_request_defaults_to_local_without_explicit_search():
    from cognitive_module.main import build_search_decision

    decision = build_search_decision(
        "content_request",
        {"content_type": "music", "mood": "舒缓"},
        "给我推荐一首舒缓音乐",
        "给我推荐一首舒缓音乐",
    )

    assert decision["need_external_search"] is False
    assert decision["reason"] == "content_request_local_default"


def test_units_quality_check_reports_missing_channels():
    from tools.units import UnitsAnomalyDetector

    detector = UnitsAnomalyDetector(model_path="/tmp/not-exist-units.pth")
    result = detector.detect({"heart_rate": 82}, session_id="quality-test")

    quality = result["sensor_risk_context"]["data_quality"]
    assert quality["ok"] is False
    assert any("missing_channels" in item for item in quality["issues"])


def test_chat_done_payload_contains_conversation_record_metrics():
    from cognitive_module.main import chat_graph

    payload = chat_graph._stream_response_payload(
        "10086:elder_001",
        "你好，帮我查天气",
        {
            "response": "要得，我帮你看看天气。",
            "intent": "weather_query",
            "llm_prompt_summary": "用户问天气",
            "node_timings": [{"node": "response_generator.llm", "elapsed_ms": 42.5}],
        },
        123.45,
    )

    assert payload["model_name"]
    assert isinstance(payload["prompt_tokens"], int)
    assert isinstance(payload["completion_tokens"], int)
    assert payload["prompt_tokens"] > 0
    assert payload["completion_tokens"] > 0
    assert payload["latency_ms"] == 123
    assert payload["token_usage_source"] == "estimated"


def test_notification_failure_retries_and_audits(tmp_path, monkeypatch):
    from cognitive_module.notification.gateway import send_message

    audit = tmp_path / "notification_events.jsonl"
    monkeypatch.setenv("NOTIFICATION_PROVIDER", "webhook_provider")
    monkeypatch.setenv("NOTIFICATION_WEBHOOK_URL", "http://127.0.0.1:9/unreachable")
    monkeypatch.setenv("NOTIFICATION_WEBHOOK_TIMEOUT_SEC", "1")
    monkeypatch.setenv("NOTIFICATION_MAX_RETRIES", "0")
    monkeypatch.setenv("NOTIFICATION_ESCALATION_ENABLED", "1")
    monkeypatch.setenv("NOTIFICATION_AUDIT_LOG_PATH", str(audit))

    result = send_message(channel="send_message", message="测试 13800138000", target="family")

    data = result.to_dict()
    assert data["ok"] is False
    assert data["escalation"]["status"] == "queued"
    assert audit.exists()
    assert "13800138000" not in audit.read_text(encoding="utf-8")
