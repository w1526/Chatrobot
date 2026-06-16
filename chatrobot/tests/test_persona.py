from __future__ import annotations

import io
import sys
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _install_temp_auth(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "test-secret")
    monkeypatch.setenv("AUTH_ENABLED", "1")
    monkeypatch.setenv("AUTH_ALLOW_ANONYMOUS", "0")
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    monkeypatch.setenv("SCOPEMEM_PROFILE", "balanced")

    from cognitive_module.auth import AuthService
    import cognitive_module.api.routes as routes
    import cognitive_module.main as main
    from cognitive_module.services.persona_asset_service import PersonaAssetService
    from cognitive_module.services.persona_service import PersonaService

    service = AuthService()
    service.enabled = True
    service.allow_anonymous = False
    persona_service = PersonaService(service.store)
    persona_asset_service = PersonaAssetService(service.store, persona_service)
    monkeypatch.setattr(routes, "auth_service", service)
    monkeypatch.setattr(main, "auth_service", service)
    monkeypatch.setattr(routes, "persona_service", persona_service)
    monkeypatch.setattr(main, "persona_service", persona_service)
    monkeypatch.setattr(routes, "persona_asset_service", persona_asset_service)
    monkeypatch.setattr(main, "persona_asset_service", persona_asset_service)
    monkeypatch.setattr(routes, "SINGLE_USER_MODE", False)
    monkeypatch.setattr(main, "SINGLE_USER_MODE", False)
    return TestClient(main.app)


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _register(client: TestClient, username: str) -> dict:
    response = client.post(
        "/api/auth/register",
        json={"username": username, "password": "123456", "display_name": username},
    )
    assert response.status_code == 200
    return response.json()


def _wait_until_ready(client: TestClient, url: str, headers: dict[str, str], key: str = "asset", timeout_sec: float = 2.0) -> dict:
    started = time.time()
    last = {}
    while time.time() - started < timeout_sec:
        response = client.get(url, headers=headers)
        assert response.status_code == 200
        last = response.json()
        asset = last.get(key) or {}
        if asset.get("status") in {"ready", "failed"}:
            return last
        time.sleep(0.05)
    return last


def _tiny_wav_bytes(duration_sec: float = 0.05, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * int(sample_rate * duration_sec))
    return buf.getvalue()


def test_persona_crud_activate_and_owner_isolation(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "persona_owner")
    other = _register(client, "persona_other")

    created = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "self_call": "我",
            "user_call": "爸",
            "prompt_style": "像儿子一样亲切、自然、关心日常起居。",
            "is_default": True,
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert created.status_code == 200
    persona = created.json()["persona"]
    assert persona["user_id"] == owner["user"]["id"]
    assert persona["relation_type"] == "son"
    assert persona["is_default"] is True

    listed = client.get("/api/personas", headers=_auth_headers(owner["access_token"]))
    assert listed.status_code == 200
    assert listed.json()["default_persona_id"] == persona["id"]
    assert listed.json()["default_role_id"] == persona["id"]
    assert listed.json()["items"][0]["role_id"] == persona["id"]
    assert listed.json()["count"] == 1

    detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(owner["access_token"]))
    assert detail.status_code == 200
    assert detail.json()["persona"]["id"] == persona["id"]

    forbidden_detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(other["access_token"]))
    assert forbidden_detail.status_code == 404

    forbidden_update = client.put(
        f"/api/personas/{persona['id']}",
        json={"display_name": "别人的角色"},
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden_update.status_code == 404

    second = client.post(
        "/api/personas",
        json={
            "name": "孙子小李",
            "relation_type": "grandson",
            "display_name": "孙子",
            "user_call": "爷爷",
            "prompt_style": "像孙子一样亲近、活泼，但依然礼貌稳重。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert second.status_code == 200
    second_persona = second.json()["persona"]

    activated = client.post(
        f"/api/personas/{second_persona['id']}/activate",
        json={},
        headers=_auth_headers(owner["access_token"]),
    )
    assert activated.status_code == 200
    assert activated.json()["persona"]["id"] == second_persona["id"]

    relisted = client.get("/api/personas", headers=_auth_headers(owner["access_token"]))
    assert relisted.status_code == 200
    assert relisted.json()["default_persona_id"] == second_persona["id"]


def test_persona_voice_bind_clear_and_owner_isolation(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "voice_owner")
    other = _register(client, "voice_other")

    created = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样自然、亲近、会主动关心。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    persona = created.json()["persona"]

    bound = client.put(
        f"/api/personas/{persona['id']}/voice",
        json={
            "voice_id": "son_voice_001",
            "voice_name": "儿子音色",
            "voice_provider": "qwen3_tts",
            "voice_config": {},
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert bound.status_code == 200
    assert bound.json()["persona"]["voice_id"] == "son_voice_001"
    assert bound.json()["persona"]["voice_name"] == "儿子音色"
    assert bound.json()["persona"]["voice_provider"] == "qwen3_tts"

    detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(owner["access_token"]))
    assert detail.status_code == 200
    assert detail.json()["persona"]["voice_id"] == "son_voice_001"

    forbidden = client.put(
        f"/api/personas/{persona['id']}/voice",
        json={"voice_id": "hijack_voice", "voice_provider": "qwen3_tts"},
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden.status_code == 404

    cleared = client.delete(
        f"/api/personas/{persona['id']}/voice",
        headers=_auth_headers(owner["access_token"]),
    )
    assert cleared.status_code == 200
    assert cleared.json()["persona"]["voice_id"] == ""
    assert cleared.json()["persona"]["voice_provider"] == "default"


def test_persona_avatar_bind_clear_and_owner_isolation(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "avatar_owner")
    other = _register(client, "avatar_other")

    created = client.post(
        "/api/personas",
        json={
            "name": "孙子小李",
            "relation_type": "grandson",
            "display_name": "孙子",
            "user_call": "爷爷",
            "prompt_style": "像孙子一样亲近、自然、懂礼貌。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    persona = created.json()["persona"]

    bound = client.put(
        f"/api/personas/{persona['id']}/avatar",
        json={
            "avatar_id": "grandson_avatar_001",
            "avatar_name": "孙子形象",
            "avatar_provider": "musetalk",
            "avatar_config": {},
            "avatar_preview_url": "/static/personas/grandson_avatar_001/preview.png",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert bound.status_code == 200
    assert bound.json()["persona"]["avatar_id"] == "grandson_avatar_001"
    assert bound.json()["persona"]["avatar_name"] == "孙子形象"
    assert bound.json()["persona"]["avatar_provider"] == "musetalk"
    assert bound.json()["persona"]["avatar_preview_url"] == "/static/personas/grandson_avatar_001/preview.png"

    detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(owner["access_token"]))
    assert detail.status_code == 200
    assert detail.json()["persona"]["avatar_id"] == "grandson_avatar_001"

    forbidden = client.put(
        f"/api/personas/{persona['id']}/avatar",
        json={"avatar_id": "hijack_avatar", "avatar_provider": "flashhead"},
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden.status_code == 404

    cleared = client.delete(
        f"/api/personas/{persona['id']}/avatar",
        headers=_auth_headers(owner["access_token"]),
    )
    assert cleared.status_code == 200
    assert cleared.json()["persona"]["avatar_id"] == ""
    assert cleared.json()["persona"]["avatar_provider"] == "default"


def test_persona_asset_upload_status_and_auto_bind(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "asset_owner")
    other = _register(client, "asset_other")

    created = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样亲切、自然、关心日常起居。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    persona = created.json()["persona"]

    reject_voice = client.post(
        f"/api/personas/{persona['id']}/voice/upload",
        files={"file": ("sample.wav", _tiny_wav_bytes(), "audio/wav")},
        data={"voice_name": "儿子音色", "voice_provider": "qwen3_tts", "consent_confirmed": "false"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert reject_voice.status_code == 400
    assert "授权" in str(reject_voice.json()["detail"])

    voice_upload = client.post(
        f"/api/personas/{persona['id']}/voice/upload",
        files={"file": ("sample.wav", _tiny_wav_bytes(), "audio/wav")},
        data={"voice_name": "儿子音色", "voice_provider": "qwen3_tts", "consent_confirmed": "true"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert voice_upload.status_code == 200
    voice_data = voice_upload.json()
    voice_id = voice_data["voice_id"]
    assert voice_data["status"] in {"pending", "processing", "ready"}

    voice_status = _wait_until_ready(
        client,
        f"/api/personas/{persona['id']}/voice/{voice_id}/status",
        _auth_headers(owner["access_token"]),
    )
    assert voice_status["asset"]["status"] == "ready"
    assert voice_status["asset"]["bound_to_persona"] is True

    persona_detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(owner["access_token"]))
    assert persona_detail.status_code == 200
    assert persona_detail.json()["persona"]["voice_id"] == voice_id
    assert persona_detail.json()["persona"]["voice_config"]["source_audio_path"]

    rebound = client.put(
        f"/api/personas/{persona['id']}/voice",
        json={
            "voice_id": voice_id,
            "voice_name": voice_id,
            "voice_provider": "qwen3_tts",
            "voice_config": {},
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert rebound.status_code == 200
    assert rebound.json()["persona"]["voice_id"] == voice_id
    assert rebound.json()["persona"]["voice_config"]["source_audio_path"]

    reject_avatar = client.post(
        f"/api/personas/{persona['id']}/avatar/upload",
        files={"file": ("photo.jpg", b"\xff\xd8\xff\xe0avatar\xff\xd9", "image/jpeg")},
        data={"avatar_name": "儿子形象", "avatar_provider": "flashhead", "consent_confirmed": "false"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert reject_avatar.status_code == 400
    assert "授权" in str(reject_avatar.json()["detail"])

    avatar_upload = client.post(
        f"/api/personas/{persona['id']}/avatar/upload",
        files={"file": ("photo.jpg", b"\xff\xd8\xff\xe0avatar\xff\xd9", "image/jpeg")},
        data={"avatar_name": "儿子形象", "avatar_provider": "flashhead", "consent_confirmed": "true"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert avatar_upload.status_code == 200
    avatar_data = avatar_upload.json()
    avatar_id = avatar_data["avatar_id"]
    assert avatar_data["status"] in {"pending", "processing", "ready"}

    avatar_status = _wait_until_ready(
        client,
        f"/api/personas/{persona['id']}/avatar/{avatar_id}/status",
        _auth_headers(owner["access_token"]),
    )
    assert avatar_status["asset"]["status"] == "ready"
    assert avatar_status["asset"]["bound_to_persona"] is True
    assert avatar_status["asset"]["avatar_preview_url"].endswith(f"/api/personas/{persona['id']}/avatar/{avatar_id}/preview")

    persona_detail = client.get(f"/api/personas/{persona['id']}", headers=_auth_headers(owner["access_token"]))
    assert persona_detail.status_code == 200
    assert persona_detail.json()["persona"]["avatar_id"] == avatar_id
    assert persona_detail.json()["persona"]["avatar_config"]["source_image_path"]

    assets = client.get(f"/api/personas/{persona['id']}/assets", headers=_auth_headers(owner["access_token"]))
    assert assets.status_code == 200
    assert any(item["voice_id"] == voice_id for item in assets.json()["voices"])
    assert any(item["avatar_id"] == avatar_id for item in assets.json()["avatars"])

    preview = client.get(
        f"/api/personas/{persona['id']}/avatar/{avatar_id}/preview",
        headers=_auth_headers(owner["access_token"]),
    )
    assert preview.status_code == 200

    forbidden_assets = client.get(
        f"/api/personas/{persona['id']}/assets",
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden_assets.status_code == 404

    forbidden_voice_status = client.get(
        f"/api/personas/{persona['id']}/voice/{voice_id}/status",
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden_voice_status.status_code == 404

    forbidden_avatar_status = client.get(
        f"/api/personas/{persona['id']}/avatar/{avatar_id}/status",
        headers=_auth_headers(other["access_token"]),
    )
    assert forbidden_avatar_status.status_code == 404


def test_persona_asset_upload_accepts_device_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVICE_SECRET_KEY", "configured-secret-key")
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "asset_secret_owner")

    created = client.post(
        "/api/personas",
        json={
            "name": "女儿小王",
            "relation_type": "daughter",
            "display_name": "女儿",
            "user_call": "妈",
            "prompt_style": "像女儿一样温柔、自然、关心日常起居。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert created.status_code == 200
    persona = created.json()["persona"]
    person_id = owner["user"]["id"]

    voice_upload = client.post(
        f"/api/personas/{persona['id']}/voice/upload",
        files={"file": ("secret.wav", _tiny_wav_bytes(), "audio/wav")},
        data={
            "person_id": person_id,
            "secretKey": "configured-secret-key",
            "voice_name": "设备上传音色",
            "voice_provider": "qwen3_tts",
            "consent_confirmed": "true",
        },
    )
    assert voice_upload.status_code == 200
    voice_id = voice_upload.json()["voice_id"]
    voice_status = _wait_until_ready(
        client,
        f"/api/personas/{persona['id']}/voice/{voice_id}/status",
        _auth_headers(owner["access_token"]),
    )
    assert voice_status["asset"]["bound_to_persona"] is True

    avatar_upload = client.post(
        f"/api/personas/{persona['id']}/avatar/upload",
        files={"file": ("secret.jpg", b"\xff\xd8\xff\xe0avatar\xff\xd9", "image/jpeg")},
        data={
            "person_id": person_id,
            "secretKey": "configured-secret-key",
            "avatar_name": "设备上传形象",
            "avatar_provider": "flashhead",
            "consent_confirmed": "true",
        },
    )
    assert avatar_upload.status_code == 200
    avatar_id = avatar_upload.json()["avatar_id"]
    avatar_status = _wait_until_ready(
        client,
        f"/api/personas/{persona['id']}/avatar/{avatar_id}/status",
        _auth_headers(owner["access_token"]),
    )
    assert avatar_status["asset"]["bound_to_persona"] is True


def test_persona_list_returns_chat_relation_presets_without_self(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "preset_list_owner")

    listed = client.get("/api/personas?include_inactive=false", headers=_auth_headers(owner["access_token"]))

    assert listed.status_code == 200
    presets = listed.json()["relation_presets"]
    labels_by_code = {item["relation_code"]: item["label"] for item in presets}
    assert labels_by_code == {
        1: "儿子",
        2: "女儿",
        3: "配偶",
        4: "儿媳",
        5: "女婿",
        6: "孙辈",
        7: "侄甥辈",
        9: "其他",
        99: "未知",
    }
    assert all(item["chat_selectable"] is True for item in presets)
    assert 0 not in labels_by_code


def test_chat_relation_code_materializes_and_reuses_preset_persona(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "preset_chat_owner")

    import cognitive_module.api.routes as routes

    seen: list[dict] = []

    def fake_run(person_id, user_text, units=None, persona=None, emotion_preset=None):
        seen.append({"person_id": person_id, "user_text": user_text, "persona": persona or {}})
        return {
            "ok": True,
            "person_id": person_id,
            "user_text": user_text,
            "response": "我在。",
            "persona": persona or {},
            "persona_source": (persona or {}).get("persona_source", ""),
        }

    monkeypatch.setattr(routes.chat_graph, "run", fake_run)

    first = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "你好", "relation_code": 3},
        headers=_auth_headers(owner["access_token"]),
    )
    second = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "再聊聊", "relation_code": 3},
        headers=_auth_headers(owner["access_token"]),
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert seen[0]["persona"]["relation_code"] == 3
    assert seen[0]["persona"]["relation_type"] == "spouse"
    assert seen[0]["persona"]["display_name"] == "配偶"
    assert seen[0]["persona"]["persona_source"] == "relation_preset"
    assert seen[1]["persona"]["id"] == seen[0]["persona"]["id"]
    listed = client.get("/api/personas?include_inactive=false", headers=_auth_headers(owner["access_token"]))
    spouse_items = [item for item in listed.json()["items"] if item["relation_code"] == 3]
    assert len(spouse_items) == 1


def test_materialize_preset_then_uploads_assets_to_that_persona(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "preset_asset_owner")
    headers = _auth_headers(owner["access_token"])

    materialized = client.post("/api/personas/presets/1/materialize", headers=headers)

    assert materialized.status_code == 200
    persona = materialized.json()["persona"]
    assert persona["relation_code"] == 1
    assert persona["relation_type"] == "son"
    assert persona["display_name"] == "儿子"

    voice_upload = client.post(
        f"/api/personas/{persona['id']}/voice/upload",
        files={"file": ("son.wav", _tiny_wav_bytes(), "audio/wav")},
        data={"voice_name": "儿子音色", "voice_provider": "qwen3_tts", "consent_confirmed": "true"},
        headers=headers,
    )
    assert voice_upload.status_code == 200
    voice_id = voice_upload.json()["voice_id"]
    voice_status = _wait_until_ready(client, f"/api/personas/{persona['id']}/voice/{voice_id}/status", headers)
    assert voice_status["asset"]["bound_to_persona"] is True

    again = client.post("/api/personas/presets/1/materialize", headers=headers)
    assert again.status_code == 200
    assert again.json()["persona"]["id"] == persona["id"]


def test_persona_list_hydrates_default_avatar_from_legacy_face(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "legacy_face_owner")
    headers = _auth_headers(owner["access_token"])
    image_path = tmp_path / "legacy-face.jpg"
    image_path.write_bytes(b"\xff\xd8\xff\xe0legacy-face\xff\xd9")

    created = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样亲切、自然、关心日常起居。",
            "is_default": True,
        },
        headers=headers,
    )
    assert created.status_code == 200
    persona_id = created.json()["persona"]["id"]

    import cognitive_module.api.routes as routes

    monkeypatch.setattr(
        routes,
        "get_active_digital_human_face",
        lambda user_id: {
            "face_id": "legacy_face_001",
            "session_id": user_id,
            "reference_image_path": str(image_path),
            "filename": "legacy-face.jpg",
            "content_type": "image/jpeg",
            "size_bytes": image_path.stat().st_size,
            "image_url": "/api/digital-human/face/file/legacy_face_001",
        },
    )

    listed = client.get("/api/personas?include_inactive=false", headers=headers)

    assert listed.status_code == 200
    son = next(item for item in listed.json()["items"] if item["id"] == persona_id)
    assert son["avatar_id"].startswith("avatar_")
    assert son["avatar_preview_url"].endswith(f"/api/personas/{persona_id}/avatar/{son['avatar_id']}/preview")
    assert son["avatar_config"]["source_image_path"] == str(image_path)
    assert son["avatar_config"]["legacy_face_id"] == "legacy_face_001"


def test_chat_route_uses_builtin_or_explicit_persona_and_rejects_cross_user(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "chat_persona_owner")
    other = _register(client, "chat_persona_other")

    import cognitive_module.api.routes as routes

    seen: list[dict] = []

    def fake_run(person_id, user_text, units=None, persona=None, emotion_preset=None):
        seen.append({"person_id": person_id, "user_text": user_text, "persona": persona})
        return {
            "ok": True,
            "person_id": person_id,
            "user_text": user_text,
            "response": f"{(persona or {}).get('user_call', '您')}好，我在。",
            "persona": persona or {},
            "persona_source": (persona or {}).get("persona_source", ""),
        }

    monkeypatch.setattr(routes.chat_graph, "run", fake_run)

    fallback_chat = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "你好"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert fallback_chat.status_code == 200
    assert seen[-1]["persona"]["is_builtin"] is True
    assert seen[-1]["persona"]["relation_type"] == "family"
    assert "家属" in seen[-1]["persona"]["display_name"]
    assert "模拟" in seen[-1]["persona"]["prompt_style"]

    created = client.post(
        "/api/personas",
        json={
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样自然、亲近、会主动关心。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert created.status_code == 200
    persona = created.json()["persona"]

    explicit_chat = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "今天天气怎么样", "role_id": persona["id"]},
        headers=_auth_headers(owner["access_token"]),
    )
    assert explicit_chat.status_code == 200
    assert seen[-1]["persona"]["id"] == persona["id"]
    assert seen[-1]["persona"]["user_call"] == "爸"
    assert seen[-1]["persona"]["persona_source"] == "explicit"

    cross_user = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "你好", "role_id": persona["id"]},
        headers=_auth_headers(other["access_token"]),
    )
    assert cross_user.status_code == 404


def test_disabled_persona_falls_back_to_builtin_without_crash(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "disabled_persona_owner")

    created = client.post(
        "/api/personas",
        json={
            "name": "孙子小李",
            "relation_type": "grandson",
            "display_name": "孙子",
            "user_call": "爷爷",
            "prompt_style": "像孙子一样热情又有礼貌。",
        },
        headers=_auth_headers(owner["access_token"]),
    )
    assert created.status_code == 200
    persona = created.json()["persona"]

    disabled = client.delete(
        f"/api/personas/{persona['id']}",
        headers=_auth_headers(owner["access_token"]),
    )
    assert disabled.status_code == 200
    assert disabled.json()["persona"]["is_active"] is False

    import cognitive_module.api.routes as routes

    seen: dict[str, dict] = {}

    def fake_run(person_id, user_text, units=None, persona=None, emotion_preset=None):
        seen["persona"] = persona or {}
        return {"ok": True, "person_id": person_id, "user_text": user_text, "response": "好的", "persona": persona or {}}

    monkeypatch.setattr(routes.chat_graph, "run", fake_run)

    response = client.post(
        "/api/chat/text",
        json={"person_id": "spoofed", "text": "再聊聊"},
        headers=_auth_headers(owner["access_token"]),
    )
    assert response.status_code == 200
    assert seen["persona"]["is_builtin"] is True


def test_chat_graph_prompt_includes_persona_context(monkeypatch, tmp_path):
    _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.main as main

    persona = {
        "id": "persona_demo",
        "display_name": "儿子",
        "name": "儿子小王",
        "relation_type": "son",
        "user_call": "爸",
        "self_call": "我",
        "prompt_style": "像儿子一样亲切、自然、会主动关心日常起居。",
        "persona_source": "explicit",
    }
    state = {
        "person_id": "user_demo",
        "emotion": "neutral",
        "normalized_text": "今天天气怎么样",
        "memory_retrieved": {},
        "mcp_context": "",
        "tool_router_decision": {},
        "sensor_risk_context": {},
        "intent": "chat",
        "slots": {},
        "action_result": "",
        "persona": persona,
    }

    prompt = main.chat_graph._build_prompt(state, "2026-05-29 10:00", "无", "今天天气怎么样", "今天天气怎么样")

    assert "当前你需要模拟“儿子”这个家属角色" in prompt
    assert "你与用户的关系是“son”" in prompt
    assert "你对用户的称呼是“爸”" in prompt
    assert "不要声称自己就是现实中的亲属本人" in prompt


def test_chat_graph_tts_chain_receives_persona_voice(monkeypatch, tmp_path):
    _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.main as main

    seen: dict[str, object] = {}

    class FakeMemoryService:
        def search_memory(self, query, limit=5, user_id="default"):
            return []

        def write_memory(self, user_id, user_text, assistant_text, context=None):
            return {"ok": True, "written": 0, "errors": []}

        def list_memories(self, user_id, limit=50):
            return []

        def health_check(self):
            return {"ok": True, "mode": "fake", "degraded": False}

    def fake_tts(text, emotion, voice_profile, persona_voice=None, cache_enabled=True):
        seen["persona_voice"] = dict(persona_voice or {})
        seen["voice_profile"] = voice_profile
        return {
            "ok": True,
            "sample_rate": 24000,
            "channels": 1,
            "format": "pcm_s16le",
            "pcm_b64": "AAAAAA==",
            "pcm_bytes": 4,
            "audio_url": "/audio/persona-voice.wav",
            "voice_id_requested": str((persona_voice or {}).get("voice_id") or ""),
            "voice_provider_requested": str((persona_voice or {}).get("voice_provider") or ""),
            "voice_provider_used": str((persona_voice or {}).get("voice_provider") or "default"),
            "persona_voice_requested": bool(persona_voice),
            "persona_voice_used": bool(persona_voice),
            "voice_fallback": False,
            "voice_fallback_reason": "",
        }

    monkeypatch.setattr(main, "TTS_STREAM_ENABLED", True)
    monkeypatch.setattr(main, "TTS_REALTIME_STREAM_ENABLED", False)
    monkeypatch.setattr(main, "_generate_digital_human", lambda state: {"ok": True, "mode": "test"})
    def fake_llm(prompt, **kwargs):
        if "JSON 字段" in prompt or "action(str)" in prompt:
            return ('{"action":"respond","reason":"test","is_complete":true,"response_plan":"直接回应"}', "test-decision")
        return ("好的，我在。", "test-llm")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    monkeypatch.setattr(main, "_post_tts_segment_pcm", fake_tts)
    monkeypatch.setattr(main, "get_active_voice_profile", lambda person_id: None)
    main.chat_graph._mem0 = FakeMemoryService()
    main.chat_graph._memory_backend_mode = "fake"
    main.chat_graph._memory_backend_degraded = False
    main.chat_graph._memory_backend_reason = ""
    main.chat_graph._pending_clarifications.clear()
    main.chat_graph._session_memory.clear()
    main.chat_graph._session_turns.clear()

    persona = {
        "id": "persona_son",
        "persona_id": "persona_son",
        "user_id": "user_demo",
        "display_name": "儿子",
        "name": "儿子小王",
        "relation_type": "son",
        "user_call": "爸",
        "self_call": "我",
        "prompt_style": "像儿子一样亲切。",
        "voice_id": "son_voice_001",
        "voice_name": "儿子音色",
        "voice_provider": "qwen3_tts",
        "voice_config": {},
    }

    result = main.chat_graph.run("user_demo", "你好", persona=persona)

    assert seen["voice_profile"] is None
    assert seen["persona_voice"]["voice_id"] == "son_voice_001"
    assert result["tts_voice_id"] == "son_voice_001"
    assert result["tts_voice_provider"] == "qwen3_tts"
    assert result["tts_mode"] == "persona_voice"


def test_persona_voice_invalid_falls_back_to_default_without_crash(monkeypatch, tmp_path):
    _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.main as main

    calls: list[dict[str, object]] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._payload

    def fake_post(url, json=None, timeout=None, **kwargs):
        calls.append({"url": url, "json": dict(json or {})})
        if len(calls) == 1:
            return FakeResponse(500, {"detail": "voice_not_found"})
        return FakeResponse(200, {
            "ok": True,
            "sample_rate": 24000,
            "channels": 1,
            "format": "pcm_s16le",
            "pcm_b64": "AAAAAA==",
            "pcm_bytes": 4,
            "audio_url": "/audio/default.wav",
            "voice_provider_used": "default",
        })

    monkeypatch.setattr(main.requests, "post", fake_post)

    payload = main._post_tts_segment_pcm(
        "你好",
        "neutral",
        None,
        {"user_id": "user_demo", "persona_id": "persona_demo", "voice_id": "bad_voice", "voice_provider": "qwen3_tts", "voice_config": {}},
    )

    assert payload["ok"] is True
    assert payload["voice_fallback"] is True
    assert payload["voice_provider_used"] == "default"
    assert calls[0]["json"]["voice_id"] == "bad_voice"
    assert "voice_id" not in calls[1]["json"]


def test_chat_graph_digital_human_chain_receives_persona_avatar(monkeypatch, tmp_path):
    _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.main as main

    seen: dict[str, object] = {}

    class FakeMemoryService:
        def search_memory(self, query, limit=5, user_id="default"):
            return []

        def write_memory(self, user_id, user_text, assistant_text, context=None):
            return {"ok": True, "written": 0, "errors": []}

        def list_memories(self, user_id, limit=50):
            return []

        def health_check(self):
            return {"ok": True, "mode": "fake", "degraded": False}

    monkeypatch.setattr(main, "TTS_STREAM_ENABLED", False)
    monkeypatch.setattr(main, "call_llm_with_retry", lambda prompt: ("好的，我在。", "test-llm"))

    def fake_generate_digital_human(state):
        seen["persona"] = dict(state.get("persona") or {})
        return {
            "ok": True,
            "mode": "flashhead_2d",
            "avatar_id": str((state.get("persona") or {}).get("avatar_id") or ""),
            "avatar_provider": str((state.get("persona") or {}).get("avatar_provider") or "default"),
            "video_url": "/outputs/test.mp4",
        }

    monkeypatch.setattr(main, "_generate_digital_human", fake_generate_digital_human)
    main.chat_graph._mem0 = FakeMemoryService()
    main.chat_graph._memory_backend_mode = "fake"
    main.chat_graph._memory_backend_degraded = False
    main.chat_graph._memory_backend_reason = ""
    main.chat_graph._pending_clarifications.clear()
    main.chat_graph._session_memory.clear()
    main.chat_graph._session_turns.clear()

    persona = {
        "id": "persona_son",
        "persona_id": "persona_son",
        "user_id": "user_demo",
        "display_name": "儿子",
        "name": "儿子小王",
        "relation_type": "son",
        "user_call": "爸",
        "self_call": "我",
        "prompt_style": "像儿子一样亲切。",
        "avatar_id": "son_avatar_001",
        "avatar_name": "儿子形象",
        "avatar_provider": "flashhead",
        "avatar_config": {},
        "avatar_preview_url": "/static/personas/son/preview.png",
    }

    result = main.chat_graph.run("user_demo", "你好", persona=persona)

    assert seen["persona"]["avatar_id"] == "son_avatar_001"
    assert result["digital_human_avatar_id"] == "son_avatar_001"
    assert result["digital_human_avatar_provider"] == "flashhead"
