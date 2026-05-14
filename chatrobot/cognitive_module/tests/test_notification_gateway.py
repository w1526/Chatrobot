import json

from cognitive_module.main import chat_graph
from cognitive_module.notification import NotificationResult, send_message


def test_send_message_returns_structured_result_and_writes_audit(monkeypatch, tmp_path):
    audit_path = tmp_path / "notification_events.jsonl"
    monkeypatch.setenv("NOTIFICATION_PROVIDER", "mock_provider")
    monkeypatch.setenv("NOTIFICATION_AUDIT_LOG_PATH", str(audit_path))

    result = send_message(
        channel="send_message",
        target="family_and_care_center",
        message="高风险通知测试",
        metadata={"session_id": "unit"},
    )

    assert isinstance(result, NotificationResult)
    data = result.to_dict()
    assert data["ok"] is True
    assert data["status"] == "sent"
    assert data["channel"] == "send_message"
    assert data["message_id"]
    assert data["sent_at"]
    assert data["error"] == ""
    assert "ack" in data and "confirm" in data and "escalation" in data

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event_type"] == "notification.send_message"
    assert event["result"]["message_id"] == data["message_id"]


def test_high_risk_action_node_calls_send_message_and_records_result(monkeypatch, tmp_path):
    audit_path = tmp_path / "notification_events.jsonl"
    monkeypatch.setenv("NOTIFICATION_PROVIDER", "mock_provider")
    monkeypatch.setenv("NOTIFICATION_AUDIT_LOG_PATH", str(audit_path))

    state = chat_graph._init_run_state("unit-session", "我胸口很痛，喘不上气", units=None)
    state["intent"] = "health_emergency"
    state["risk_level"] = "high"
    state["should_execute_action"] = True

    out = chat_graph._action_node(state)

    notification = out["notification_result"]
    assert out["high_risk_intervention"] is True
    assert notification["ok"] is True
    assert notification["status"] == "sent"
    assert notification["channel"] == "send_message"
    assert notification["message_id"]
    assert notification["sent_at"]
    assert notification["error"] == ""
    assert out["action_plan"]["notification_result"]["message_id"] == notification["message_id"]
    assert out["action_result"]["notification_result"]["message_id"] == notification["message_id"]

    lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["metadata"]["risk_level"] == "high"
    assert event["metadata"]["session_id"] == "unit-session"
    assert event["result"]["message_id"] == notification["message_id"]
