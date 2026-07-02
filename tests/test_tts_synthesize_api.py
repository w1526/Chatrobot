from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_temp_stack(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret")
    monkeypatch.setenv("AUTH_ENABLED", "1")
    monkeypatch.setenv("AUTH_ALLOW_ANONYMOUS", "0")
    monkeypatch.setenv("DEVICE_SECRET_KEY", "device-secret")
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    monkeypatch.setenv("CHATROBOT_ENGINEERING_DB_PATH", str(tmp_path / "engineering.db"))
    monkeypatch.setenv("SCOPEMEM_PROFILE", "balanced")

    from cognitive_module.auth import AuthService
    import cognitive_module.api.routes as routes
    import cognitive_module.main as main
    from cognitive_module.services.engineering_store import EngineeringStore
    from cognitive_module.services.persona_asset_service import PersonaAssetService
    from cognitive_module.services.persona_service import PersonaService

    service = AuthService()
    service.enabled = True
    service.allow_anonymous = False
    persona_service = PersonaService(service.store)
    persona_asset_service = PersonaAssetService(service.store, persona_service)
    engineering_store = EngineeringStore(tmp_path / "engineering.db")

    for module in (routes, main):
        monkeypatch.setattr(module, "auth_service", service)
        monkeypatch.setattr(module, "persona_service", persona_service)
        monkeypatch.setattr(module, "persona_asset_service", persona_asset_service)
        monkeypatch.setattr(module, "ENGINEERING_STORE", engineering_store)
        monkeypatch.setattr(module, "SINGLE_USER_MODE", False)
    return TestClient(main.app)


def _register(client: TestClient, username: str = "tts_owner") -> dict:
    response = client.post(
        "/api/auth/register",
        json={"username": username, "password": "123456", "display_name": username},
    )
    assert response.status_code == 200
    return response.json()


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _fake_tts_payload(audio_url: str = "/audio/fake.wav") -> dict:
    return {
        "ok": True,
        "audio_url": audio_url,
        "sample_rate": 24000,
        "channels": 1,
        "format": "pcm_s16le",
        "pcm_b64": "AAABAA==",
        "voice_id_requested": "voice_son_001",
        "voice_provider_used": "qwen3_tts",
        "voice_fallback": False,
        "cache_hit": False,
    }


def test_tts_synthesize_rejects_empty_text(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "empty_text_owner")

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "   "},
        headers=_auth_headers(owner["access_token"]),
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "text_required"


def test_tts_synthesize_rejects_text_over_limit(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "too_long_owner")

    import cognitive_module.api.routes as routes

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "长" * (routes.TTS_SPEAK_MAX_CHARS + 1)},
        headers=_auth_headers(owner["access_token"]),
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "text_too_long"


def test_tts_synthesize_returns_resource_url_without_pcm(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "resource_url_owner")

    import cognitive_module.api.routes as routes

    calls = []

    def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
        calls.append(
            {
                "text": text,
                "emotion": emotion,
                "voice_profile": voice_profile,
                "persona_voice": persona_voice,
                "cache_enabled": cache_enabled,
            }
        )
        return _fake_tts_payload()

    monkeypatch.setattr(routes, "_post_tts_segment_pcm", fake_tts)

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "请播放这段提醒。"},
        headers=_auth_headers(owner["access_token"]),
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ok"] is True
    assert data["audio_url"].startswith("/api/resources/res_")
    assert data["tts_audio_url"] == data["audio_url"]
    assert data["audio_resource_id"].startswith("res_")
    assert data["sample_rate"] == 24000
    assert data["channels"] == 1
    assert "pcm_b64" not in data
    assert calls[0]["text"] == "请播放这段提醒。"
    assert calls[0]["emotion"] == "neutral"


def test_tts_synthesize_uses_role_bound_voice(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "role_voice_owner")
    headers = _auth_headers(owner["access_token"])

    persona_response = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样自然、亲近。",
            "is_default": True,
        },
        headers=headers,
    )
    assert persona_response.status_code == 200
    persona = persona_response.json()["persona"]
    bind_response = client.put(
        f"/api/personas/{persona['id']}/voice",
        json={"voice_id": "voice_son_001", "voice_provider": "qwen3_tts"},
        headers=headers,
    )
    assert bind_response.status_code == 200

    import cognitive_module.api.routes as routes

    calls = []

    def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
        calls.append({"voice_profile": voice_profile, "persona_voice": persona_voice})
        return _fake_tts_payload()

    monkeypatch.setattr(routes, "_post_tts_segment_pcm", fake_tts)

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "role_id": persona["id"], "text": "爸，记得吃药。"},
        headers=headers,
    )

    assert response.status_code == 200
    assert calls[0]["voice_profile"] is None
    assert calls[0]["persona_voice"]["voice_id"] == "voice_son_001"


def test_tts_synthesize_failure_does_not_register_resource(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "tts_failure_owner")

    import cognitive_module.api.routes as routes
    import cognitive_module.main as main

    def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
        return {"ok": False, "error": "speech_service_down"}

    monkeypatch.setattr(routes, "_post_tts_segment_pcm", fake_tts)

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "这次会失败。"},
        headers=_auth_headers(owner["access_token"]),
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "tts_synthesis_failed"
    assert main.ENGINEERING_STORE.db_path.exists()


def test_tts_synthesize_exception_returns_gateway_failure(monkeypatch, tmp_path):
    _install_temp_stack(monkeypatch, tmp_path)

    import cognitive_module.api.routes as routes
    import cognitive_module.main as main

    client = TestClient(main.app, raise_server_exceptions=False)
    owner = _register(client, "tts_exception_owner")

    def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
        raise RuntimeError("speech service timeout")

    monkeypatch.setattr(routes, "_post_tts_segment_pcm", fake_tts)

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "这次会抛异常。"},
        headers=_auth_headers(owner["access_token"]),
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "tts_synthesis_failed"


def test_secret_key_can_download_generated_audio_resource(monkeypatch, tmp_path):
    client = _install_temp_stack(monkeypatch, tmp_path)
    owner = _register(client, "device_download_owner")

    import cognitive_module.api.routes as routes

    monkeypatch.setattr(routes, "_post_tts_segment_pcm", lambda *args, **kwargs: _fake_tts_payload("/audio/device.wav"))

    response = client.post(
        "/api/tts/synthesize",
        json={"person_id": owner["user"]["id"], "text": "设备端播放。"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert response.status_code == 200
    audio_url = response.json()["audio_url"]

    class FakeUpstream:
        status_code = 200
        headers = {"content-type": "audio/wav"}

        def iter_content(self, chunk_size=8192):
            yield b"RIFF"
            yield b"WAVE"

    monkeypatch.setattr(routes.requests, "get", lambda *args, **kwargs: FakeUpstream())

    download = client.get(audio_url, headers={"secretKey": "device-secret"})

    assert download.status_code == 200
    assert download.headers["content-type"].startswith("audio/wav")
    assert download.content == b"RIFFWAVE"
