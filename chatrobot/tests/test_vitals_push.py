from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _device_secret(monkeypatch) -> str:
    secret = "configured-secret-key"
    monkeypatch.setenv("AUTH_ENABLED", "1")
    monkeypatch.setenv("AUTH_ALLOW_ANONYMOUS", "0")
    monkeypatch.setenv("AUTH_TOKEN_SECRET", "unit-test-secret")
    monkeypatch.setenv("DEVICE_SECRET_KEY", secret)
    monkeypatch.setenv("SCOPEMEM_PROFILE", "balanced")
    return secret


def _install_store(monkeypatch, tmp_path):
    import cognitive_module.api.routes as routes
    import cognitive_module.main as main
    from cognitive_module.services.vitals_store import VitalsStore

    store = VitalsStore(tmp_path / "vitals.db")
    monkeypatch.setattr(routes, "VITALS_STORE", store)
    monkeypatch.setattr(main, "VITALS_STORE", store)
    monkeypatch.setattr(routes, "SINGLE_USER_MODE", False)
    monkeypatch.setattr(main, "SINGLE_USER_MODE", False)
    return store


def test_vitals_push_with_header_secret_persists_and_history_filters(monkeypatch, tmp_path):
    secret = _device_secret(monkeypatch)
    _install_store(monkeypatch, tmp_path)

    import cognitive_module.main as main

    client = TestClient(main.app)
    first = client.post(
        "/api/vitals/push",
        headers={"secretKey": secret},
        json={
            "elder_id": "10086:elder_001",
            "device_sn": "LXZB-SPEAKER-000001",
            "measured_at": "2026-06-23T08:30:00Z",
            "heart_rate": 80,
            "systolic_pressure": 128,
            "diastolic_pressure": 76,
            "blood_oxygen": 97,
            "body_temperature": 36.6,
            "respiratory_rate": 18,
            "metadata": {"source": "unit"},
        },
    )
    assert first.status_code == 200
    first_body = first.json()
    assert first_body["ok"] is True
    assert first_body["person_id"] == "10086:elder_001"
    assert first_body["vital_record_id"].startswith("vital_")
    assert first_body["stored"] is True
    assert first_body["risk_level"]
    assert first_body["units_result"]["model"]

    other = client.post(
        "/api/vitals/push",
        headers={"secretKey": secret},
        json={
            "elder_id": "10086:elder_002",
            "measured_at": "2026-06-23T09:00:00Z",
            "heart_rate": 90,
        },
    )
    assert other.status_code == 200

    history = client.get(
        "/api/vitals/history",
        headers={"secretKey": secret},
        params={
            "elder_id": "10086:elder_001",
            "start_time": "2026-06-23T00:00:00Z",
            "end_time": "2026-06-23T23:59:59Z",
            "order": "asc",
        },
    )
    assert history.status_code == 200
    payload = history.json()
    assert payload["ok"] is True
    assert payload["person_id"] == "10086:elder_001"
    assert payload["count"] == 1
    item = payload["items"][0]
    assert item["vital_record_id"] == first_body["vital_record_id"]
    assert item["heart_rate"] == 80
    assert item["blood_oxygen"] == 97
    assert item["systolic_pressure"] == 128
    assert item["diastolic_pressure"] == 76


def test_vitals_push_accepts_body_secret(monkeypatch, tmp_path):
    secret = _device_secret(monkeypatch)
    _install_store(monkeypatch, tmp_path)

    import cognitive_module.main as main

    client = TestClient(main.app)
    response = client.post(
        "/api/vitals/push",
        json={
            "secretKey": secret,
            "elder_id": "10086:elder_001",
            "device_sn": "LXZB-SPEAKER-000001",
            "heart_rate": 82,
        },
    )

    assert response.status_code == 200
    assert response.json()["stored"] is True


def test_vitals_push_validation_and_auth(monkeypatch, tmp_path):
    secret = _device_secret(monkeypatch)
    _install_store(monkeypatch, tmp_path)

    import cognitive_module.main as main

    client = TestClient(main.app)
    missing_elder = client.post(
        "/api/vitals/push",
        headers={"secretKey": secret},
        json={"heart_rate": 80},
    )
    assert missing_elder.status_code == 400
    assert missing_elder.json()["detail"] in {"person_id_required", "elder_id_required"}

    missing_vitals = client.post(
        "/api/vitals/push",
        headers={"secretKey": secret},
        json={"elder_id": "10086:elder_001"},
    )
    assert missing_vitals.status_code == 400
    assert missing_vitals.json()["detail"] == "vitals_required"

    bad_secret = client.post(
        "/api/vitals/push",
        headers={"secretKey": "wrong"},
        json={"elder_id": "10086:elder_001", "heart_rate": 80},
    )
    assert bad_secret.status_code == 401
    assert bad_secret.json()["detail"] == "authentication_required"


def test_frontend_contract_exposes_vitals_endpoints():
    import cognitive_module.main as main

    client = TestClient(main.app)
    response = client.get("/api/frontend/contract")
    assert response.status_code == 200
    transport = response.json()["transport"]
    assert transport["vitals_push"] == "POST /api/vitals/push application/json"
    assert transport["vitals_history"] == "GET /api/vitals/history"
