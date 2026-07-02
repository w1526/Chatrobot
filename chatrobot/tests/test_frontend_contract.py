from cognitive_module.api import routes


def test_frontend_contract_declares_webrtc_digital_human_without_removing_legacy_fields(monkeypatch):
    monkeypatch.setattr(routes, "ERROR_CODES", {}, raising=False)
    monkeypatch.setattr(routes, "FRONTEND_STATES", [], raising=False)
    monkeypatch.setattr(routes, "DIGITAL_HUMAN_STREAM_MODE", "webrtc", raising=False)
    monkeypatch.setattr(routes, "_digital_human_ice_servers", lambda: [{"urls": "stun:stun.example.com"}], raising=False)

    contract = routes.frontend_contract()

    assert contract["transport"]["audio_stream"] == "POST /api/chat/audio/stream multipart/form-data"
    assert contract["transport"]["audio_chunk"] == "POST /api/chat/audio/chunk multipart/form-data"
    assert "digital_human_start" in contract["stream_event_types"]
    assert "digital_human_segment" in contract["stream_event_types"]
    digital_human = contract["digital_human"]
    assert digital_human["preferred_stream_mode"] == "webrtc"
    assert digital_human["fallback_stream_mode"] == "flashhead_frames"
    assert digital_human["entry_stream_url"] == "/ws/avatar/{person_id}"
    assert digital_human["stream_modes"] == ["webrtc", "flashhead_frames"]
    assert "webrtc_offer" in digital_human["webrtc_signaling"]["message_types"]
    assert "webrtc_answer" in digital_human["webrtc_signaling"]["message_types"]
    assert digital_human["webrtc_signaling"]["url"] == "/ws/avatar/{person_id}"
    assert digital_human["webrtc_signaling"]["ice_servers"] == [{"urls": "stun:stun.example.com"}]
    assert digital_human["compatibility"]["digital_human_start_stream_url_unchanged"] is True
