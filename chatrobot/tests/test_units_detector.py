from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from tools.units import UnitsAnomalyDetector  # noqa: E402
from cognitive_module.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def test_units_detector_outputs_structured_sensor_risk_context():
    detector = UnitsAnomalyDetector(model_path="/tmp/not-found-units.pth", window_seconds=120)
    base = 1000.0

    for idx in range(10):
        detector.detect(
            {
                "timestamp": base + idx,
                "heart_rate": 78 + idx,
                "respiration": 16,
                "body_temp": 36.7,
            },
            session_id="u1",
        )

    result = detector.detect(
        {
            "timestamp": base + 11,
            "heart_rate": 142,
            "respiration": 33,
            "body_temp": 39.2,
        },
        session_id="u1",
    )

    ctx = result["sensor_risk_context"]
    assert ctx["current"]["heart_rate"] == 142
    assert ctx["rule_detection"]["triggered"] is True
    assert ctx["rule_detection"]["risk_level"] == "high"
    assert "anomaly_score" in ctx["units_detection"]
    assert "abnormal_channels" in ctx["units_detection"]
    assert ctx["final_sensor_risk"]["risk_level"] in {"high", "emergency"}
    assert ctx["final_sensor_risk"]["confidence"] > 0
    assert result["model"]["loaded"] is False


def test_units_detector_accepts_series_and_fills_missing_values():
    detector = UnitsAnomalyDetector(model_path="/tmp/not-found-units.pth", window_seconds=300)
    result = detector.detect(
        {
            "series": [
                {"timestamp": 1, "hr": 72, "rr": 15, "temp": 36.6},
                {"timestamp": 2, "hr": "", "rr": 16, "temp": None},
                {"timestamp": 3, "hr": 75, "rr": 16, "temp": 36.8},
            ]
        },
        session_id="series-user",
    )

    ctx = result["sensor_risk_context"]
    assert ctx["window"]["points_clean"] == 3
    assert ctx["current"]["heart_rate"] == 75
    assert ctx["mean"]["body_temp"] is not None


def test_units_ingest_api_exposes_sensor_context():
    client = TestClient(app)
    resp = client.post(
        "/api/sensors/units/ingest",
        json={
            "session_id": "sensor-api-user",
            "units": {
                "heart_rate": 142,
                "respiration": 33,
                "body_temp": 39.2,
            },
            "metadata": {"device_id": "edge-001"},
        },
    )
    data = resp.json()

    assert resp.status_code == 200
    assert data["ok"] is True
    assert data["node"] == "units"
    assert data["metadata"]["device_id"] == "edge-001"
    assert data["sensor_risk_context"]["final_sensor_risk"]["risk_level"] == "high"
