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

    from cognitive_module.auth import AuthService
    import cognitive_module.api.routes as routes
    import cognitive_module.main as main

    service = AuthService()
    service.enabled = True
    service.allow_anonymous = False
    monkeypatch.setattr(routes, "auth_service", service)
    monkeypatch.setattr(main, "auth_service", service)
    monkeypatch.setattr(routes, "SINGLE_USER_MODE", False)
    monkeypatch.setattr(main, "SINGLE_USER_MODE", False)
    return TestClient(main.app)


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


def test_auth_required_and_business_routes_use_authenticated_user(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    unauthorized = client.get("/api/reminders/list?session_id=spoofed")
    assert unauthorized.status_code == 401

    first = client.post("/api/auth/register", json={"username": "first", "password": "123456"}).json()
    second = client.post("/api/auth/register", json={"username": "second", "password": "123456"}).json()

    first_reminders = client.get(
        "/api/reminders/list?session_id=spoofed",
        headers={"Authorization": f"Bearer {first['access_token']}"},
    )
    second_reminders = client.get(
        "/api/reminders/list?session_id=spoofed",
        headers={"Authorization": f"Bearer {second['access_token']}"},
    )

    assert first_reminders.status_code == 200
    assert second_reminders.status_code == 200
    assert first_reminders.json()["user_id"] == first["user"]["id"]
    assert second_reminders.json()["user_id"] == second["user"]["id"]
    assert first_reminders.json()["user_id"] != second_reminders.json()["user_id"]


def test_memory_viewer_can_list_and_select_registered_users(monkeypatch, tmp_path):
    client = _install_temp_auth(monkeypatch, tmp_path)

    first = client.post("/api/auth/register", json={"username": "first", "password": "123456"}).json()
    second = client.post("/api/auth/register", json={"username": "second", "password": "123456"}).json()
    token = first["access_token"]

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
