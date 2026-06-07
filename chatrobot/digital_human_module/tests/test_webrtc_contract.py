import asyncio

import vision_server as vision


def test_component_status_exposes_livetalking_webrtc_readiness(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc")
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_BACKEND", "livetalking_musetalk")
    monkeypatch.setattr(vision, "LIVETALKING_URL", "http://livetalking_service:8010")
    monkeypatch.setattr(vision, "_livetalking_url_ready", lambda: True)

    status = vision._component_status()
    livetalking = status["models"]["livetalking_musetalk"]

    assert status["realtime_backend"] == "livetalking"
    assert status["webrtc_ready"] is True
    assert status["webrtc"]["offer_url"] == "/avatar/offer"
    assert status["webrtc"]["speak_url"] == "/avatar/speak"
    assert livetalking["livetalking_url_ready"] is True
    assert livetalking["webrtc_ready"] is True


def test_health_exposes_livetalking_webrtc_readiness(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc")
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_BACKEND", "livetalking_musetalk")
    monkeypatch.setattr(vision, "LIVETALKING_URL", "http://livetalking_service:8010")
    monkeypatch.setattr(vision, "_livetalking_url_ready", lambda: True)

    payload = asyncio.run(vision.health())

    assert payload["realtime_backend"] == "livetalking"
    assert payload["webrtc_ready"] is True
    assert payload["livetalking_url_ready"] is True
