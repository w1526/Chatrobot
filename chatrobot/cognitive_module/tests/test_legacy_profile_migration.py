from __future__ import annotations

import io
import json
import sys
import time
import wave
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _tiny_wav_bytes(duration_sec: float = 0.05, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * int(sample_rate * duration_sec))
    return buf.getvalue()


def _jpeg_bytes() -> bytes:
    return b"\xff\xd8\xff\xe0legacy-face\xff\xd9"


def _service_stack(tmp_path):
    from cognitive_module.auth.store import AuthStore
    from cognitive_module.services.persona_asset_service import PersonaAssetService
    from cognitive_module.services.persona_service import PersonaService

    store = AuthStore(tmp_path / "auth.db")
    persona_service = PersonaService(store)
    persona_asset_service = PersonaAssetService(store, persona_service)
    return store, persona_service, persona_asset_service


def _create_user_with_default_persona(store, persona_service, username: str = "u1"):
    user = store.create_user(username, "hash", username)
    persona = persona_service.create_persona(
        user["id"],
        {
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样自然、亲近。",
            "is_default": True,
        },
    )
    return user, persona


def _write_legacy_voice_json(path: Path, session_id: str, voice_id: str, audio_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "profiles": {
            voice_id: {
                "voice_id": voice_id,
                "session_id": session_id,
                "reference_audio_path": str(audio_path),
                "filename": "legacy.wav",
                "content_type": "audio/wav",
                "size_bytes": audio_path.stat().st_size if audio_path.exists() else 0,
                "ref_text": "你好",
            }
        },
        "sessions": {session_id: voice_id},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_legacy_face_json(path: Path, session_id: str, face_id: str, image_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "profiles": {
            face_id: {
                "face_id": face_id,
                "session_id": session_id,
                "reference_image_path": str(image_path),
                "filename": "legacy.jpg",
                "content_type": "image/jpeg",
                "size_bytes": image_path.stat().st_size if image_path.exists() else 0,
            }
        },
        "sessions": {session_id: face_id},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_migrates_legacy_voice_and_face_to_default_persona(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    store, persona_service, persona_asset_service = _service_stack(tmp_path)
    user, persona = _create_user_with_default_persona(store, persona_service, "legacy_owner")
    audio_path = tmp_path / "legacy.wav"
    image_path = tmp_path / "legacy.jpg"
    audio_path.write_bytes(_tiny_wav_bytes())
    image_path.write_bytes(_jpeg_bytes())
    voice_json = tmp_path / "voice_clone" / "voice_profiles.json"
    face_json = tmp_path / "faces" / "face_profiles.json"
    _write_legacy_voice_json(voice_json, user["id"], "legacy_voice_1", audio_path)
    _write_legacy_face_json(face_json, user["id"], "legacy_face_1", image_path)

    from cognitive_module.services.legacy_profile_migration import migrate_legacy_profiles

    report = migrate_legacy_profiles(
        store,
        persona_service,
        persona_asset_service,
        voice_profiles_path=voice_json,
        face_profiles_path=face_json,
    )

    assert report["voice"]["migrated"] == 1
    assert report["face"]["migrated"] == 1
    updated = persona_service.get_persona(user["id"], persona["id"])
    assert updated["voice_id"].startswith("voice_")
    assert updated["avatar_id"].startswith("avatar_")
    assert updated["voice_config"]["source_audio_path"] == str(audio_path)
    assert updated["voice_config"]["legacy_voice_id"] == "legacy_voice_1"
    assert updated["avatar_config"]["source_image_path"] == str(image_path)
    assert updated["avatar_config"]["legacy_face_id"] == "legacy_face_1"


def test_legacy_migration_reports_missing_files_without_crashing(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    store, persona_service, persona_asset_service = _service_stack(tmp_path)
    user, _ = _create_user_with_default_persona(store, persona_service, "missing_owner")
    voice_json = tmp_path / "voice_clone" / "voice_profiles.json"
    _write_legacy_voice_json(voice_json, user["id"], "missing_voice", tmp_path / "missing.wav")

    from cognitive_module.services.legacy_profile_migration import migrate_legacy_profiles

    report = migrate_legacy_profiles(
        store,
        persona_service,
        persona_asset_service,
        voice_profiles_path=voice_json,
        face_profiles_path=tmp_path / "missing_faces.json",
    )

    assert report["voice"]["skipped_missing_file"] == 1
    assert report["voice"]["migrated"] == 0


def test_legacy_migration_does_not_override_existing_persona_binding(tmp_path, monkeypatch):
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    store, persona_service, persona_asset_service = _service_stack(tmp_path)
    user, persona = _create_user_with_default_persona(store, persona_service, "conflict_owner")
    persona_service.bind_persona_voice(
        user["id"],
        persona["id"],
        {"voice_id": "existing_voice", "voice_name": "已有音色", "voice_provider": "qwen3_tts", "voice_config": {}},
    )
    audio_path = tmp_path / "legacy.wav"
    audio_path.write_bytes(_tiny_wav_bytes())
    voice_json = tmp_path / "voice_clone" / "voice_profiles.json"
    _write_legacy_voice_json(voice_json, user["id"], "legacy_voice_conflict", audio_path)

    from cognitive_module.services.legacy_profile_migration import migrate_legacy_profiles

    report = migrate_legacy_profiles(
        store,
        persona_service,
        persona_asset_service,
        voice_profiles_path=voice_json,
        face_profiles_path=tmp_path / "missing_faces.json",
    )

    assert report["voice"]["conflict_existing_binding"] == 1
    updated = persona_service.get_persona(user["id"], persona["id"])
    assert updated["voice_id"] == "existing_voice"
    assets = persona_asset_service.list_assets(user["id"], persona["id"])
    migrated_assets = [asset for asset in assets["voices"] if asset["voice_config"].get("legacy_voice_id") == "legacy_voice_conflict"]
    assert len(migrated_assets) == 1
    assert migrated_assets[0]["voice_config"]["migration_conflict"] is True


def test_legacy_migration_cli_outputs_json_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PERSONA_ASSET_ROOT", str(tmp_path / "asset_data"))
    store, persona_service, _ = _service_stack(tmp_path)
    user, _ = _create_user_with_default_persona(store, persona_service, "cli_owner")
    audio_path = tmp_path / "legacy.wav"
    audio_path.write_bytes(_tiny_wav_bytes())
    voice_json = tmp_path / "voice_clone" / "voice_profiles.json"
    _write_legacy_voice_json(voice_json, user["id"], "legacy_voice_cli", audio_path)

    from cognitive_module.services.legacy_profile_migration import main as migration_main

    code = migration_main([
        "--auth-db",
        str(tmp_path / "auth.db"),
        "--voice-profiles",
        str(voice_json),
        "--face-profiles",
        str(tmp_path / "missing_faces.json"),
    ])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["voice"]["migrated"] == 1
    assert report["face"]["migrated"] == 0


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


def test_legacy_upload_apis_write_persona_assets_and_keep_compat_fields(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    owner = _register(client, "legacy_api_owner")
    headers = _auth_headers(owner["access_token"])
    persona_response = client.post(
        "/api/personas",
        json={
            "name": "女儿小张",
            "relation_type": "daughter",
            "display_name": "女儿",
            "user_call": "妈",
            "prompt_style": "像女儿一样温柔自然。",
            "is_default": True,
        },
        headers=headers,
    )
    assert persona_response.status_code == 200
    persona = persona_response.json()["persona"]

    voice_response = client.post(
        "/api/tts/voice/upload",
        files={"file": ("legacy.wav", _tiny_wav_bytes(), "audio/wav")},
        data={"person_id": "spoofed", "ref_text": "你好"},
        headers=headers,
    )
    assert voice_response.status_code == 200
    voice_data = voice_response.json()
    assert voice_data["voice_clone_enabled"] is True
    assert voice_data["voice_id"].startswith("voice_")
    assert voice_data["legacy_compat"] is True
    time.sleep(0.05)

    assets = client.get(f"/api/personas/{persona['id']}/assets", headers=headers)
    assert assets.status_code == 200
    assert any(item["voice_id"] == voice_data["voice_id"] for item in assets.json()["voices"])

    face_response = client.post(
        "/api/digital-human/face/upload",
        files={"file": ("legacy.jpg", _jpeg_bytes(), "image/jpeg")},
        data={"person_id": "spoofed"},
        headers=headers,
    )
    assert face_response.status_code == 200
    face_data = face_response.json()
    assert face_data["custom_face_enabled"] is True
    assert face_data["face_id"].startswith("avatar_")
    assert face_data["legacy_compat"] is True

    face_status = client.get("/api/digital-human/face/status?person_id=spoofed", headers=headers)
    assert face_status.status_code == 200
    assert face_status.json()["custom_face_enabled"] is True
    assert face_status.json()["face_id"] == face_data["face_id"]
