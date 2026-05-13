"""UniTS anomaly detector facade with stable mock fallback."""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping


UNITS_MODEL_PATH = os.getenv("UNITS_MODEL_PATH", "").strip()


class UnitsAnomalyDetector:
    """Detect vital-sign anomalies.

    Real UniTS inference is intentionally not loaded in this rebuild step. The
    heuristic fallback keeps the graph contract stable and flags clear risks.
    """

    def __init__(self) -> None:
        self.model_path = UNITS_MODEL_PATH
        self.backend = "heuristic_stub"

    def detect(self, signals: Mapping[str, Any] | None) -> Dict[str, Any]:
        data = dict(signals or {})
        alerts = []
        risk = "low"

        heart_rate = _num(data.get("heart_rate") or data.get("hr"))
        respiration = _num(data.get("respiration") or data.get("breathing_rate") or data.get("rr"))
        temperature = _num(data.get("temperature") or data.get("temp"))

        if heart_rate is not None and (heart_rate < 45 or heart_rate > 130):
            alerts.append({"metric": "heart_rate", "value": heart_rate, "severity": "high"})
            risk = "high"
        elif heart_rate is not None and (heart_rate < 55 or heart_rate > 110):
            alerts.append({"metric": "heart_rate", "value": heart_rate, "severity": "medium"})
            risk = _max_risk(risk, "medium")

        if respiration is not None and (respiration < 8 or respiration > 30):
            alerts.append({"metric": "respiration", "value": respiration, "severity": "high"})
            risk = "high"
        elif respiration is not None and (respiration < 10 or respiration > 24):
            alerts.append({"metric": "respiration", "value": respiration, "severity": "medium"})
            risk = _max_risk(risk, "medium")

        if temperature is not None and (temperature < 35.0 or temperature >= 39.0):
            alerts.append({"metric": "temperature", "value": temperature, "severity": "high"})
            risk = "high"
        elif temperature is not None and temperature >= 37.5:
            alerts.append({"metric": "temperature", "value": temperature, "severity": "medium"})
            risk = _max_risk(risk, "medium")

        return {
            "ok": True,
            "risk_level": risk,
            "alerts": alerts,
            "model": {
                "name": "UniTS",
                "backend": self.backend,
                "model_path": self.model_path,
                "loaded": False,
                "note": "Real UniTS model is not loaded in rebuild step; heuristic fallback only.",
            },
            "input": data,
        }


def _num(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _max_risk(a: str, b: str) -> str:
    rank = {"low": 0, "medium": 1, "high": 2}
    return a if rank.get(a, 0) >= rank.get(b, 0) else b

