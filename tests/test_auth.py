from __future__ import annotations

import sys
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


def test_auth_defaults_require_login_and_env_secret(monkeypatch, tmp_path):
    from cognitive_module.auth import AuthService

    monkeypatch.delenv("AUTH_ENABLED", raising=False)
    monkeypatch.delenv("AUTH_ALLOW_ANONYMOUS", raising=False)
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "unit-test-secret")

    service = AuthService()

    assert service.enabled is True
    assert service.allow_anonymous is False


def test_auth_rejects_missing_or_development_secret(monkeypatch, tmp_path):
    from cognitive_module.auth import AuthService

    monkeypatch.setenv("AUTH_ENABLED", "1")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.delenv("AUTH_TOKEN_SECRET", raising=False)

    try:
        AuthService()
        assert False, "missing AUTH_TOKEN_SECRET should fail"
    except RuntimeError as exc:
        assert "AUTH_TOKEN_SECRET is required" in str(exc)

    for unsafe_secret in ("chatrobot-dev-secret-change-me", "change-me-before-production"):
        monkeypatch.setenv("AUTH_TOKEN_SECRET", unsafe_secret)
        try:
            AuthService()
            assert False, "development AUTH_TOKEN_SECRET should fail"
        except RuntimeError as exc:
            assert "cannot use a development default" in str(exc)


def test_production_startup_rejects_unsafe_auth_config(monkeypatch, tmp_path):
    from cognitive_module.auth import AuthService

    monkeypatch.setenv("CHATROBOT_ENV", "production")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_ENABLED", "0")
    monkeypatch.setenv("AUTH_ALLOW_ANONYMOUS", "1")
    monkeypatch.setenv("SINGLE_USER_MODE", "true")
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "chatrobot-dev-secret-change-me")

    try:
        AuthService()
        assert False, "unsafe production auth config should fail startup"
    except RuntimeError as exc:
        message = str(exc)
        assert "Unsafe production auth configuration" in message
        assert "AUTH_ENABLED=0" in message
        assert "AUTH_ALLOW_ANONYMOUS=1" in message
        assert "SINGLE_USER_MODE=true" in message
        assert "development default" in message


def test_production_startup_accepts_strict_auth_config(monkeypatch, tmp_path):
    from cognitive_module.auth import AuthService

    monkeypatch.setenv("CHATROBOT_ENV", "production")
    monkeypatch.setenv("AUTH_DB_PATH", str(tmp_path / "auth.db"))
    monkeypatch.setenv("AUTH_ENABLED", "1")
    monkeypatch.setenv("AUTH_ALLOW_ANONYMOUS", "0")
    monkeypatch.setenv("SINGLE_USER_MODE", "false")
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "prod-secret-with-enough-entropy-for-tests-123456")

    service = AuthService()

    assert service.enabled is True
    assert service.allow_anonymous is False


def test_register_login_me_and_minimum_password(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    short = client.post("/api/auth/register", json={"username": "alice", "password": "12345"})
    assert short.status_code == 400
    assert short.json()["detail"] == "password_too_short: minimum length is 6"

    created = client.post(
        "/api/auth/register",
        json={"username": "alice", "password": "123456", "display_name": "Alice"},
    )
    assert created.status_code == 200
    data = created.json()
    assert data["ok"] is True
    assert data["user"]["username"] == "alice"
    assert data["access_token"]

    duplicate = client.post("/api/auth/register", json={"username": "ALICE", "password": "123456"})
    assert duplicate.status_code == 409

    token = data["access_token"]
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["user"]["id"] == data["user"]["id"]

    login = client.post("/api/auth/login", json={"username": "alice", "password": "123456"})
    assert login.status_code == 200
    assert login.json()["user"]["id"] == data["user"]["id"]


def test_explicit_digital_human_transport_overrides_device_binding(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)
    monkeypatch.setenv("DEVICE_SECRET_KEY", "device-secret")

    init = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "DEV-WSAV-001",
            "secretKey": "device-secret",
            "person_id": "elder_transport_001",
            "elderInfo": {"digital_human_transport": "ws_av_clocked"},
        },
    )
    assert init.status_code == 200
    assert init.json()["digital_human_transport"] == "ws_av_clocked"

    import cognitive_module.api.routes as routes

    assert routes._device_transport_for_request(None, {"digital_human_transport": "legacy"}) == "legacy"
    assert routes._device_transport_for_request(None, {"digital_human_transport": "ws_av_clocked"}) == "ws_av_clocked"
    assert routes._device_transport_for_request(None, {"deviceSn": "DEV-WSAV-001", "digital_human_transport": "bad"}) == "ws_av_clocked"


def test_auth_required_and_business_routes_use_authenticated_user(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    unauthorized = client.get("/api/reminders/list?person_id=spoofed")
    assert unauthorized.status_code == 401
    unauthorized_chat = client.post("/api/chat/text", json={"person_id": "spoofed", "text": "你好"})
    assert unauthorized_chat.status_code == 401
    unauthorized_diagnose = client.post("/api/graph/diagnose", json={"person_id": "spoofed", "text": "你好"})
    assert unauthorized_diagnose.status_code == 401

    first = client.post("/api/auth/register", json={"username": "first", "password": "123456"}).json()
    second = client.post("/api/auth/register", json={"username": "second", "password": "123456"}).json()

    first_reminders = client.get(
        f"/api/reminders/list?person_id={first['user']['id']}",
        headers={"Authorization": f"Bearer {first['access_token']}"},
    )
    second_reminders = client.get(
        f"/api/reminders/list?person_id={second['user']['id']}",
        headers={"Authorization": f"Bearer {second['access_token']}"},
    )

    assert first_reminders.status_code == 200
    assert second_reminders.status_code == 200
    assert first_reminders.json()["user_id"] == first["user"]["id"]
    assert second_reminders.json()["user_id"] == second["user"]["id"]
    assert first_reminders.json()["user_id"] != second_reminders.json()["user_id"]


def test_session_token_binds_business_person_id_to_runtime_owner(monkeypatch, tmp_path):
    monkeypatch.setenv("CHATROBOT_SERVICE_TOKEN", "service-secret")
    client = _install_temp_auth(monkeypatch, tmp_path)

    issued = client.post(
        "/api/auth/person-token",
        headers={"X-ChatRobot-Service-Token": "service-secret"},
        json={"person_id": "10086:elder_001", "display_name": "张阿姨", "ttl_seconds": 3600},
    )

    assert issued.status_code == 200
    data = issued.json()
    assert data["ok"] is True
    assert data["user"]["id"] == "10086:elder_001"
    assert data["user"]["username"] == "10086:elder_001"
    assert data["access_token"]

    token = data["access_token"]
    sensor = client.post(
        "/api/sensors/units/ingest",
        headers={"Authorization": f"Bearer {token}"},
        json={"person_id": "spoofed", "units": {"heart_rate": 80, "respiration": 16}},
    )
    assert sensor.status_code == 200
    assert sensor.json()["person_id"] == "10086:elder_001"

    import cognitive_module.api.routes as routes

    def fake_iter_stream_events(person_id, text, units=None, persona=None, **kwargs):
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "ok"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_iter_stream_events)
    chat = client.post(
        "/api/chat/text/stream",
        headers={"Authorization": f"Bearer {token}"},
        json={"person_id": "spoofed", "text": "你好"},
    )
    assert chat.status_code == 200
    done = [line for line in chat.text.splitlines() if '"type": "done"' in line][-1]
    assert '"person_id": "10086:elder_001"' in done


def test_person_id_login_issues_token_for_elder_id(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    login = client.post(
        "/api/auth/person-login",
        json={"person_id": "10086:elder_001", "display_name": "张阿姨"},
    )

    assert login.status_code == 200
    data = login.json()
    assert data["ok"] is True
    assert data["user"]["id"] == "10086:elder_001"
    assert data["user"]["username"] == "10086:elder_001"
    assert data["user"]["display_name"] == "张阿姨"
    assert data["access_token"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {data['access_token']}"})
    assert me.status_code == 200
    assert me.json()["user"]["id"] == "10086:elder_001"


def test_session_token_rejects_missing_or_invalid_service_secret(monkeypatch, tmp_path):
    monkeypatch.setenv("CHATROBOT_SERVICE_TOKEN", "service-secret")
    client = _install_temp_auth(monkeypatch, tmp_path)

    missing = client.post("/api/auth/person-token", json={"person_id": "10086:elder_001"})
    assert missing.status_code == 401
    assert missing.json()["detail"] == "chatrobot_service_token_invalid"

    invalid_session = client.post(
        "/api/auth/person-token",
        headers={"X-ChatRobot-Service-Token": "service-secret"},
        json={"person_id": "tenant/elder"},
    )
    assert invalid_session.status_code == 400
    assert invalid_session.json()["detail"] == "person_id_invalid"

    invalid_ttl = client.post(
        "/api/auth/person-token",
        headers={"X-ChatRobot-Service-Token": "service-secret"},
        json={"person_id": "10086:elder_001", "ttl_seconds": "soon"},
    )
    assert invalid_ttl.status_code == 400
    assert invalid_ttl.json()["detail"] == "ttl_seconds_invalid"


def test_device_session_init_validates_secret_person_id_and_rebinds_active_device(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    not_configured = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-000001",
            "secretKey": "configured-secret-key",
            "person_id": "10086:elder_001",
        },
    )
    assert not_configured.status_code == 500
    assert not_configured.json()["detail"] == "device_secret_not_configured"

    monkeypatch.setenv("DEVICE_SECRET_KEY", "configured-secret-key")

    invalid_secret = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-000001",
            "secretKey": "wrong",
            "person_id": "10086:elder_001",
        },
    )
    assert invalid_secret.status_code == 401
    assert invalid_secret.json()["detail"] == "invalid_secret_key"

    created = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-000001",
            "secretKey": "configured-secret-key",
            "person_id": "10086:elder_001",
            "elderInfo": {"name": "张三", "age": 78, "gender": "male"},
        },
    )
    assert created.status_code == 200
    data = created.json()
    assert data["success"] is True
    assert data["deviceSn"] == "LXZB-SPEAKER-000001"
    assert data["person_id"] == "10086:elder_001"
    assert data["session_id"] == "10086:elder_001"
    assert data["token_type"] == "bearer"
    assert data["access_token"] == "configured-secret-key"
    assert data["expires_at"] == 0

    header_created = client.post(
        "/api/device/session/init",
        headers={"secretKey": "configured-secret-key"},
        json={
            "deviceSn": "LXZB-SPEAKER-000001-H",
            "person_id": "10086:elder_001",
        },
    )
    assert header_created.status_code == 200
    assert header_created.json()["access_token"] == "configured-secret-key"

    sensor = client.post(
        "/api/sensors/units/ingest",
        headers={"secretKey": data["access_token"], "X-Device-Sn": "LXZB-SPEAKER-000001"},
        json={"person_id": "10086:elder_001", "units": {"heart_rate": 80}},
    )
    assert sensor.status_code == 200
    assert sensor.json()["person_id"] == "10086:elder_001"

    body_secret_sensor = client.post(
        "/api/sensors/units/ingest",
        json={"secretKey": data["access_token"], "deviceSn": "LXZB-SPEAKER-000001", "person_id": "10086:elder_001", "units": {"heart_rate": 80}},
    )
    assert body_secret_sensor.status_code == 200
    assert body_secret_sensor.json()["person_id"] == "10086:elder_001"

    import cognitive_module.api.routes as routes

    def fake_iter_stream_events(person_id, text, units=None, persona=None, **kwargs):
        yield {"type": "done", "person_id": person_id, "user_text": text, "response": "ok"}

    monkeypatch.setattr(routes.chat_graph, "iter_stream_events", fake_iter_stream_events)
    chat = client.post(
        "/api/chat/text/stream",
        json={"secretKey": data["access_token"], "deviceSn": "LXZB-SPEAKER-000001", "person_id": "10086:elder_001", "text": "你好"},
    )
    assert chat.status_code == 200
    assert '"person_id": "10086:elder_001"' in chat.text

    spoofed_sensor = client.post(
        "/api/sensors/units/ingest",
        headers={"secretKey": data["access_token"], "X-Device-Sn": "LXZB-SPEAKER-000001"},
        json={"person_id": "10086:elder_999", "units": {"heart_rate": 80}},
    )
    assert spoofed_sensor.status_code == 200
    assert spoofed_sensor.json()["person_id"] == "10086:elder_999"

    invalid_secret_sensor = client.post(
        "/api/sensors/units/ingest",
        json={"secretKey": "wrong", "person_id": "10086:elder_001", "units": {"heart_rate": 80}},
    )
    assert invalid_secret_sensor.status_code == 401
    assert invalid_secret_sensor.json()["detail"] == "authentication_required"

    bearer_only_sensor = client.post(
        "/api/sensors/units/ingest",
        headers={"Authorization": f"Bearer {data['access_token']}", "X-Device-Sn": "LXZB-SPEAKER-000001"},
        json={"person_id": "10086:elder_001", "units": {"heart_rate": 81}},
    )
    assert bearer_only_sensor.status_code == 401
    assert bearer_only_sensor.json()["detail"] == "authentication_required"

    missing_device = client.post(
        "/api/device/session/init",
        json={"deviceSn": " ", "secretKey": "configured-secret-key", "person_id": "10086:elder_001"},
    )
    assert missing_device.status_code == 400
    assert missing_device.json()["detail"] == "device_sn_required"

    missing_person = client.post(
        "/api/device/session/init",
        json={"deviceSn": "LXZB-SPEAKER-000002", "secretKey": "configured-secret-key"},
    )
    assert missing_person.status_code == 400
    assert missing_person.json()["detail"] == "person_id_required"

    invalid_person = client.post(
        "/api/device/session/init",
        json={"deviceSn": "LXZB-SPEAKER-000002", "secretKey": "configured-secret-key", "person_id": "tenant/elder"},
    )
    assert invalid_person.status_code == 400
    assert invalid_person.json()["detail"] == "person_id_invalid"

    repeated = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-000001",
            "secretKey": "configured-secret-key",
            "person_id": "10086:elder_001",
            "elderInfo": {"name": "张三"},
        },
    )
    assert repeated.status_code == 200
    assert repeated.json()["person_id"] == data["person_id"]
    assert repeated.json()["access_token"] == "configured-secret-key"

    rebound = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-000001",
            "secretKey": "configured-secret-key",
            "person_id": "10086:elder_002",
            "elderInfo": {"name": "李四"},
        },
    )
    assert rebound.status_code == 200
    assert rebound.json()["person_id"] == "10086:elder_002"
    assert rebound.json()["session_id"] == "10086:elder_002"
    assert rebound.json()["token_type"] == "bearer"
    assert rebound.json()["access_token"] == "configured-secret-key"

    user = routes.auth_service.store.get_user("10086:elder_001")
    assert user["display_name"] == "张三"
    rebound_user = routes.auth_service.store.get_user("10086:elder_002")
    assert rebound_user["display_name"] == "李四"
    binding = routes.auth_service.store.get_device_binding("LXZB-SPEAKER-000001")
    assert binding["person_id"] == "10086:elder_002"


def test_device_session_init_persists_digital_human_transport(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVICE_SECRET_KEY", "configured-secret-key")
    client = _install_temp_auth(monkeypatch, tmp_path)

    created = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-AV-000001",
            "secretKey": "configured-secret-key",
            "person_id": "10086:elder_003",
            "digital_human_transport": "ws_av_clocked",
        },
    )

    assert created.status_code == 200
    data = created.json()
    assert data["success"] is True
    assert data["digital_human_transport"] == "ws_av_clocked"

    import cognitive_module.api.routes as routes

    binding = routes.auth_service.store.get_device_binding("LXZB-SPEAKER-AV-000001")
    assert binding["digital_human_transport"] == "ws_av_clocked"


def test_device_session_init_accepts_default_role_id_for_device_chat(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVICE_SECRET_KEY", "configured-secret-key")
    client = _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.api.routes as routes

    owner_id = "10086:elder_role_001"
    routes.auth_service.issue_person_token(owner_id, display_name="张三")
    persona = routes.persona_service.create_persona(
        owner_id,
        {
            "name": "儿子小王",
            "relation_type": "son",
            "display_name": "儿子",
            "user_call": "爸",
            "prompt_style": "像儿子一样自然、亲近、会主动关心。",
        },
    )

    created = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-ROLE-000001",
            "secretKey": "configured-secret-key",
            "person_id": owner_id,
            "role_id": persona["id"],
        },
    )

    assert created.status_code == 200
    assert created.json()["active_role_id"] == persona["id"]
    binding = routes.auth_service.store.get_device_binding("LXZB-SPEAKER-ROLE-000001")
    assert binding["role_id"] == persona["id"]

    seen: list[dict] = []

    def fake_run(person_id, user_text, units=None, persona=None, emotion_preset=None):
        seen.append({"person_id": person_id, "persona": persona})
        return {
            "ok": True,
            "person_id": person_id,
            "user_text": user_text,
            "response": "好的，爸。",
            "persona": persona or {},
            "persona_source": (persona or {}).get("persona_source", ""),
        }

    monkeypatch.setattr(routes.chat_graph, "run", fake_run)

    chat = client.post(
        "/api/chat/text",
        json={
            "deviceSn": "LXZB-SPEAKER-ROLE-000001",
            "secretKey": "configured-secret-key",
            "person_id": owner_id,
            "text": "你好",
        },
    )

    assert chat.status_code == 200
    assert seen[-1]["persona"]["id"] == persona["id"]
    assert seen[-1]["persona"]["persona_source"] == "device_default"


def test_device_session_init_rejects_role_id_outside_person(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVICE_SECRET_KEY", "configured-secret-key")
    client = _install_temp_auth(monkeypatch, tmp_path)

    import cognitive_module.api.routes as routes

    owner_id = "10086:elder_role_002"
    other_id = "10086:elder_role_other"
    routes.auth_service.issue_person_token(owner_id, display_name="张三")
    routes.auth_service.issue_person_token(other_id, display_name="李四")
    other_persona = routes.persona_service.create_persona(
        other_id,
        {
            "name": "女儿小李",
            "relation_type": "daughter",
            "display_name": "女儿",
            "user_call": "妈",
            "prompt_style": "像女儿一样温柔、自然、会主动关心。",
        },
    )

    created = client.post(
        "/api/device/session/init",
        json={
            "deviceSn": "LXZB-SPEAKER-ROLE-000002",
            "secretKey": "configured-secret-key",
            "person_id": owner_id,
            "role_id": other_persona["id"],
        },
    )

    assert created.status_code == 404
    assert created.json()["detail"] == "persona_not_found"


def test_session_token_allows_long_business_person_id(monkeypatch, tmp_path):
    monkeypatch.setenv("CHATROBOT_SERVICE_TOKEN", "service-secret")
    client = _install_temp_auth(monkeypatch, tmp_path)
    person_id = "10086:" + ("elder_" * 20) + "01"
    assert len(person_id) == 128

    issued = client.post(
        "/api/auth/person-token",
        headers={"X-ChatRobot-Service-Token": "service-secret"},
        json={"person_id": person_id},
    )

    assert issued.status_code == 200
    assert issued.json()["user"]["id"] == person_id


def test_memory_viewer_can_list_and_select_registered_users(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    first = client.post("/api/auth/register", json={"username": "first", "password": "123456"}).json()
    second = client.post("/api/auth/register", json={"username": "second", "password": "123456"}).json()
    token = first["access_token"]

    grant = client.post(
        "/api/access/grants",
        json={"grantee_user_id": first["user"]["id"], "resource_scope": "memory"},
        headers={"Authorization": f"Bearer {second['access_token']}"},
    )
    assert grant.status_code == 200

    users = client.get("/api/memory/users", headers={"Authorization": f"Bearer {token}"})
    assert users.status_code == 200
    user_ids = {item["id"] for item in users.json()["users"]}
    assert first["user"]["id"] in user_ids
    assert second["user"]["id"] in user_ids

    selected = client.get(
        f"/api/memory/list?user_id={second['user']['id']}",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert selected.status_code == 200
    assert selected.json()["user_id"] == second["user"]["id"]


def test_memory_viewer_can_select_registered_user_reminders(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    first = client.post("/api/auth/register", json={"username": "first", "password": "123456"}).json()
    second = client.post("/api/auth/register", json={"username": "second", "password": "123456"}).json()
    grant = client.post(
        "/api/access/grants",
        json={"grantee_user_id": first["user"]["id"], "resource_scope": "reminder"},
        headers={"Authorization": f"Bearer {second['access_token']}"},
    )
    assert grant.status_code == 200

    import cognitive_module.api.routes as routes

    seen_user_ids = []

    def fake_list_reminders(user_id):
        seen_user_ids.append(user_id)
        return {"ok": True, "user_id": user_id, "person_id": user_id, "items": [], "count": 0}

    monkeypatch.setattr(routes.chat_graph, "list_reminders", fake_list_reminders)

    own = client.get(
        f"/api/reminders/list?person_id={first['user']['id']}",
        headers={"Authorization": f"Bearer {first['access_token']}"},
    )
    selected = client.get(
        f"/api/reminders/list?person_id={second['user']['id']}",
        headers={"Authorization": f"Bearer {first['access_token']}"},
    )

    assert own.status_code == 200
    assert selected.status_code == 200
    assert own.json()["user_id"] == first["user"]["id"]
    assert selected.json()["user_id"] == second["user"]["id"]
    assert seen_user_ids == [first["user"]["id"], second["user"]["id"]]
