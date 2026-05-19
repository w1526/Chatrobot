"""UniTS anomaly detection node: rules fallback + optional model + risk fusion."""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Tuple


DEFAULT_UNITS_MODEL_PATH = "models/units/units_finetune_few_shot_anomaly_detection.pth"
UNITS_MODEL_PATH = os.getenv("UNITS_MODEL_PATH", DEFAULT_UNITS_MODEL_PATH).strip() or DEFAULT_UNITS_MODEL_PATH
UNITS_WINDOW_SECONDS = max(10.0, float(os.getenv("UNITS_WINDOW_SECONDS", "120")))
UNITS_MIN_MODEL_POINTS = max(4, int(os.getenv("UNITS_MIN_MODEL_POINTS", "8")))
UNITS_ANOMALY_SCORE_THRESHOLD = max(0.0, min(1.0, float(os.getenv("UNITS_ANOMALY_SCORE_THRESHOLD", "0.72"))))

CHANNELS = ("heart_rate", "respiration", "body_temp")
ALIASES = {
    "heart_rate": ("heart_rate", "hr", "pulse", "bpm"),
    "respiration": ("respiration", "respiratory_rate", "breathing_rate", "rr"),
    "body_temp": ("body_temp", "temperature", "temp", "body_temperature"),
}
RISK_RANK = {"normal": 0, "low": 1, "medium": 2, "high": 3, "emergency": 4}


class UnitsAnomalyDetector:
    """Background sensor-risk detector for LangGraph.

    The node accepts edge-sensor vitals, keeps a per-session sliding window,
    cleans and normalizes multivariate time-series data, runs rule fallback
    first, then optional UniTS inference when local weights are available. If
    the concrete UniTS runtime is absent, a deterministic statistical detector
    supplies the same structured contract without breaking the graph.
    """

    def __init__(
        self,
        model_path: str | Path = UNITS_MODEL_PATH,
        window_seconds: float = UNITS_WINDOW_SECONDS,
        anomaly_threshold: float = UNITS_ANOMALY_SCORE_THRESHOLD,
    ) -> None:
        self.model_path = str(model_path)
        self.window_seconds = float(window_seconds)
        self.anomaly_threshold = float(anomaly_threshold)
        self._windows: Dict[str, Deque[Dict[str, Any]]] = defaultdict(deque)
        self._model = None
        self._model_error = ""
        self._model_loaded = False
        self._try_load_units_model()

    def detect(self, signals: Mapping[str, Any] | None, session_id: str = "default") -> Dict[str, Any]:
        requested_now = _num((signals or {}).get("timestamp"))
        fallback_now = requested_now or time.time()
        samples = self._coerce_samples(signals, fallback_now)
        quality = _quality_check(signals or {}, samples)
        now = requested_now or max((float(s.get("timestamp") or fallback_now) for s in samples), default=fallback_now)
        window = self._append_window(str(session_id or "default"), samples, now)
        cleaned = _clean_window(window)
        stats = _window_stats(cleaned)
        latest = stats["latest"]

        rule_result = _rule_detect(cleaned, stats)
        units_result = self._run_units_anomaly(cleaned, stats)
        final = _fuse_risk(rule_result, units_result, stats)

        alerts = _alerts_from_results(rule_result, units_result)
        return {
            "ok": True,
            "risk_level": final["risk_level"],
            "alerts": alerts,
            "sensor_risk_context": {
                "data_quality": quality,
                "window": {
                    "seconds": self.window_seconds,
                    "points_raw": len(window),
                    "points_clean": len(cleaned),
                    "channels": list(CHANNELS),
                },
                "current": latest,
                "mean": stats["mean"],
                "rule_detection": rule_result,
                "units_detection": units_result,
                "final_sensor_risk": final,
            },
            "units_result": units_result,
            "rule_result": rule_result,
            "model": units_result["model"],
            "input": dict(signals or {}),
        }

    def _try_load_units_model(self) -> None:
        path = Path(self.model_path)
        if not path.exists():
            self._model_error = f"model_not_found: {path}"
            return
        try:
            import torch  # type: ignore

            self._model = torch.load(str(path), map_location="cpu")
            if hasattr(self._model, "eval"):
                self._model.eval()
            self._model_loaded = True
        except Exception as exc:  # pragma: no cover - depends on local UniTS artifact
            self._model = None
            self._model_loaded = False
            self._model_error = f"{type(exc).__name__}: {exc}"

    def _coerce_samples(self, signals: Mapping[str, Any] | None, now: float) -> List[Dict[str, Any]]:
        data = dict(signals or {})
        series = data.get("series") or data.get("samples") or data.get("window")
        if isinstance(series, list):
            samples = []
            for idx, item in enumerate(series):
                if isinstance(item, Mapping):
                    samples.append(_coerce_sample(item, _num(item.get("timestamp")) or now - max(0, len(series) - idx - 1)))
            if samples:
                return samples
        sample = _coerce_sample(data, now)
        return [sample] if any(sample.get(ch) is not None for ch in CHANNELS) else []

    def _append_window(self, session_id: str, samples: Iterable[Dict[str, Any]], now: float) -> List[Dict[str, Any]]:
        window = self._windows[session_id]
        for sample in samples:
            window.append(sample)
        cutoff = now - self.window_seconds
        while window and float(window[0].get("timestamp") or 0) < cutoff:
            window.popleft()
        return list(window)

    def _run_units_anomaly(self, cleaned: List[Dict[str, Any]], stats: Dict[str, Any]) -> Dict[str, Any]:
        model_meta = {
            "name": "UniTS",
            "model_path": self.model_path,
            "loaded": self._model_loaded,
            "backend": "units_local" if self._model_loaded else "statistical_fallback",
            "error": self._model_error,
        }
        if len(cleaned) < UNITS_MIN_MODEL_POINTS:
            return {
                "anomaly_score": 0.0,
                "anomaly_detected": False,
                "abnormal_channels": [],
                "confidence": 0.35,
                "model": model_meta,
                "note": "insufficient_window_points",
            }

        if self._model_loaded:
            model_out = self._infer_with_units_model(cleaned)
            if model_out is not None:
                model_out["model"] = model_meta
                return model_out

        return _statistical_units_fallback(cleaned, stats, self.anomaly_threshold, model_meta)

    def _infer_with_units_model(self, cleaned: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Best-effort adapter for local UniTS artifacts.

        Different UniTS checkpoints expose different wrappers. This adapter
        supports callable modules returning a scalar, dict, tuple, or tensor.
        If the artifact cannot be called safely, the statistical fallback keeps
        the node operational.
        """
        try:
            import torch  # type: ignore

            matrix = [[float(row.get(ch) or 0.0) for ch in CHANNELS] for row in cleaned]
            tensor = torch.tensor([matrix], dtype=torch.float32)
            with torch.no_grad():
                out = self._model(tensor) if callable(self._model) else None
            parsed = _parse_units_model_output(out)
            if parsed is not None:
                return parsed
        except Exception as exc:  # pragma: no cover - depends on local UniTS artifact
            self._model_error = f"inference_failed: {type(exc).__name__}: {exc}"
        return None


def _coerce_sample(data: Mapping[str, Any], timestamp: float) -> Dict[str, Any]:
    sample: Dict[str, Any] = {"timestamp": float(timestamp)}
    for channel, names in ALIASES.items():
        sample[channel] = None
        for name in names:
            value = _num(data.get(name))
            if value is not None:
                sample[channel] = value
                break
    return sample


def _clean_window(window: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not window:
        return []
    ordered = sorted(window, key=lambda row: float(row.get("timestamp") or 0))
    cleaned: List[Dict[str, Any]] = []
    last_valid: Dict[str, Optional[float]] = {ch: None for ch in CHANNELS}

    for row in ordered:
        out: Dict[str, Any] = {"timestamp": float(row.get("timestamp") or time.time())}
        for ch in CHANNELS:
            value = _num(row.get(ch))
            if value is not None and not _in_physical_range(ch, value):
                value = None
            if value is None:
                value = last_valid[ch]
            elif _is_spike(ch, last_valid[ch], value):
                value = last_valid[ch]
            else:
                last_valid[ch] = value
            out[ch] = value
        cleaned.append(out)

    for ch in CHANNELS:
        values = [row[ch] for row in cleaned if row.get(ch) is not None]
        fill = mean(values) if values else None
        for row in cleaned:
            if row.get(ch) is None:
                row[ch] = fill
    return cleaned


def _quality_check(raw: Mapping[str, Any], samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    issues: List[str] = []
    if not samples:
        issues.append("empty_or_unrecognized_sensor_payload")
    present_counts = {ch: 0 for ch in CHANNELS}
    out_of_range = {ch: 0 for ch in CHANNELS}
    for sample in samples:
        for ch in CHANNELS:
            value = _num(sample.get(ch))
            if value is None:
                continue
            present_counts[ch] += 1
            if not _in_physical_range(ch, value):
                out_of_range[ch] += 1
    missing_channels = [ch for ch, count in present_counts.items() if count == 0]
    if missing_channels:
        issues.append("missing_channels:" + ",".join(missing_channels))
    bad_channels = [ch for ch, count in out_of_range.items() if count]
    if bad_channels:
        issues.append("out_of_physical_range:" + ",".join(bad_channels))
    timestamps = [float(s.get("timestamp") or 0) for s in samples if s.get("timestamp") is not None]
    if len(timestamps) >= 2 and timestamps != sorted(timestamps):
        issues.append("timestamps_not_monotonic")
    return {
        "ok": not issues,
        "issues": issues,
        "points": len(samples),
        "channels_present": [ch for ch, count in present_counts.items() if count > 0],
        "raw_keys": sorted(str(k) for k in raw.keys())[:30],
    }


def _window_stats(cleaned: List[Dict[str, Any]]) -> Dict[str, Any]:
    latest = {ch: None for ch in CHANNELS}
    means = {ch: None for ch in CHANNELS}
    stdevs = {ch: 0.0 for ch in CHANNELS}
    deltas = {ch: 0.0 for ch in CHANNELS}
    normalized_latest = {ch: 0.0 for ch in CHANNELS}

    if cleaned:
        latest = {ch: cleaned[-1].get(ch) for ch in CHANNELS}
    for ch in CHANNELS:
        vals = [float(row[ch]) for row in cleaned if row.get(ch) is not None]
        if vals:
            means[ch] = round(mean(vals), 3)
            stdevs[ch] = round(pstdev(vals), 3) if len(vals) > 1 else 0.0
            deltas[ch] = round(max(vals) - min(vals), 3)
            denom = _normal_range_width(ch)
            normalized_latest[ch] = round((float(vals[-1]) - _normal_center(ch)) / denom, 4)
    return {
        "latest": {k: _round_or_none(v) for k, v in latest.items()},
        "mean": means,
        "stdev": stdevs,
        "delta": deltas,
        "normalized_latest": normalized_latest,
    }


def _rule_detect(cleaned: List[Dict[str, Any]], stats: Dict[str, Any]) -> Dict[str, Any]:
    latest = stats["latest"]
    delta = stats["delta"]
    reasons: List[Dict[str, Any]] = []
    risk = "normal"

    def add(metric: str, value: Any, severity: str, reason: str) -> None:
        nonlocal risk
        reasons.append({"metric": metric, "value": value, "severity": severity, "reason": reason})
        risk = _max_risk(risk, severity)

    hr = _num(latest.get("heart_rate"))
    rr = _num(latest.get("respiration"))
    temp = _num(latest.get("body_temp"))

    if hr is not None:
        if hr < 38 or hr > 155:
            add("heart_rate", hr, "emergency", "heart_rate_extreme")
        elif hr < 45 or hr > 130:
            add("heart_rate", hr, "high", "heart_rate_out_of_safe_range")
        elif hr < 55 or hr > 110:
            add("heart_rate", hr, "medium", "heart_rate_out_of_comfort_range")
    if rr is not None:
        if rr < 6 or rr > 36:
            add("respiration", rr, "emergency", "respiration_extreme")
        elif rr < 8 or rr > 30:
            add("respiration", rr, "high", "respiration_out_of_safe_range")
        elif rr < 10 or rr > 24:
            add("respiration", rr, "medium", "respiration_out_of_comfort_range")
    if temp is not None:
        if temp >= 40.0 or temp < 34.5:
            add("body_temp", temp, "emergency", "temperature_extreme")
        elif temp >= 39.0 or temp < 35.0:
            add("body_temp", temp, "high", "temperature_out_of_safe_range")
        elif temp >= 37.5:
            add("body_temp", temp, "medium", "temperature_elevated")

    if len(cleaned) >= 3:
        if delta.get("heart_rate", 0.0) >= 35:
            add("heart_rate", delta["heart_rate"], "medium", "heart_rate_short_window_jump")
        if delta.get("respiration", 0.0) >= 10:
            add("respiration", delta["respiration"], "medium", "respiration_short_window_jump")
        if delta.get("body_temp", 0.0) >= 1.2:
            add("body_temp", delta["body_temp"], "medium", "temperature_short_window_jump")

    return {
        "triggered": bool(reasons),
        "reasons": reasons,
        "risk_level": risk,
    }


def _statistical_units_fallback(
    cleaned: List[Dict[str, Any]],
    stats: Dict[str, Any],
    threshold: float,
    model_meta: Dict[str, Any],
) -> Dict[str, Any]:
    abnormal: List[str] = []
    channel_scores: Dict[str, float] = {}
    for ch in CHANNELS:
        latest = _num(stats["latest"].get(ch))
        mu = _num(stats["mean"].get(ch))
        sigma = max(_num(stats["stdev"].get(ch)) or 0.0, _normal_range_width(ch) * 0.18)
        if latest is None or mu is None:
            score = 0.0
        else:
            z = abs(latest - mu) / sigma
            range_score = abs(latest - _normal_center(ch)) / _normal_range_width(ch)
            volatility_score = (_num(stats["delta"].get(ch)) or 0.0) / _volatility_width(ch)
            score = max(_sigmoid(z - 1.8), min(1.0, range_score), min(1.0, volatility_score))
        channel_scores[ch] = round(float(score), 4)
        if score >= threshold:
            abnormal.append(ch)

    anomaly_score = max(channel_scores.values() or [0.0])
    return {
        "anomaly_score": round(anomaly_score, 4),
        "anomaly_detected": anomaly_score >= threshold,
        "abnormal_channels": abnormal,
        "channel_scores": channel_scores,
        "confidence": 0.62 if abnormal else 0.55,
        "model": model_meta,
    }


def _fuse_risk(rule_result: Dict[str, Any], units_result: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    rule_risk = str(rule_result.get("risk_level") or "normal")
    model_score = float(units_result.get("anomaly_score") or 0.0)
    model_risk = "normal"
    if units_result.get("anomaly_detected"):
        model_risk = "medium" if model_score < 0.86 else "high"
    risk = _max_risk(rule_risk, model_risk)
    confidence = 0.45
    if rule_result.get("triggered"):
        confidence += 0.25
    if units_result.get("anomaly_detected"):
        confidence += 0.2
    if rule_risk in {"high", "emergency"}:
        confidence += 0.1
    confidence = round(min(0.98, confidence), 3)

    summary = _risk_summary(risk, rule_result, units_result, stats)
    return {
        "risk_level": risk,
        "confidence": confidence,
        "summary": summary,
        "source": "rules+units" if units_result.get("anomaly_detected") else "rules_fallback",
    }


def _risk_summary(risk: str, rule_result: Dict[str, Any], units_result: Dict[str, Any], stats: Dict[str, Any]) -> str:
    latest = stats.get("latest") or {}
    pieces = [
        f"最新心率{latest.get('heart_rate') if latest.get('heart_rate') is not None else '未知'}",
        f"呼吸{latest.get('respiration') if latest.get('respiration') is not None else '未知'}",
        f"体温{latest.get('body_temp') if latest.get('body_temp') is not None else '未知'}",
    ]
    abnormal = units_result.get("abnormal_channels") or []
    rule_reasons = [r.get("reason") for r in rule_result.get("reasons", []) if isinstance(r, Mapping)]
    details = []
    if rule_reasons:
        details.append("规则触发: " + ",".join(map(str, rule_reasons[:3])))
    if abnormal:
        details.append("UniTS异常通道: " + ",".join(map(str, abnormal)))
    return f"传感器风险{risk}；" + "，".join(pieces) + ("；" + "；".join(details) if details else "；未见明显异常")


def _alerts_from_results(rule_result: Dict[str, Any], units_result: Dict[str, Any]) -> List[str]:
    alerts = []
    for item in rule_result.get("reasons", []) or []:
        if isinstance(item, Mapping):
            alerts.append(f"{item.get('metric')}:{item.get('reason')}({item.get('value')})")
    for ch in units_result.get("abnormal_channels", []) or []:
        alerts.append(f"units_anomaly:{ch}")
    return alerts


def _parse_units_model_output(out: Any) -> Optional[Dict[str, Any]]:
    if out is None:
        return None
    if isinstance(out, Mapping):
        score = _num(out.get("anomaly_score") or out.get("score"))
        detected = bool(out.get("anomaly_detected") if "anomaly_detected" in out else (score or 0) >= UNITS_ANOMALY_SCORE_THRESHOLD)
        channels = out.get("abnormal_channels") or []
        return {
            "anomaly_score": round(float(score or 0.0), 4),
            "anomaly_detected": detected,
            "abnormal_channels": list(channels) if isinstance(channels, (list, tuple)) else [],
            "confidence": float(out.get("confidence") or 0.75),
        }
    try:
        import torch  # type: ignore

        if isinstance(out, torch.Tensor):
            score = float(out.detach().float().mean().item())
            return {
                "anomaly_score": round(score, 4),
                "anomaly_detected": score >= UNITS_ANOMALY_SCORE_THRESHOLD,
                "abnormal_channels": [],
                "confidence": 0.72,
            }
    except Exception:
        pass
    if isinstance(out, (list, tuple)) and out:
        score = _num(out[0])
        if score is not None:
            return {
                "anomaly_score": round(score, 4),
                "anomaly_detected": score >= UNITS_ANOMALY_SCORE_THRESHOLD,
                "abnormal_channels": [],
                "confidence": 0.7,
            }
    return None


def _num(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _round_or_none(value: Any) -> Optional[float]:
    number = _num(value)
    return round(number, 3) if number is not None else None


def _in_physical_range(channel: str, value: float) -> bool:
    ranges = {
        "heart_rate": (25.0, 230.0),
        "respiration": (3.0, 60.0),
        "body_temp": (30.0, 43.0),
    }
    lo, hi = ranges[channel]
    return lo <= value <= hi


def _is_spike(channel: str, previous: Optional[float], value: float) -> bool:
    if previous is None:
        return False
    max_jump = {"heart_rate": 55.0, "respiration": 20.0, "body_temp": 2.0}[channel]
    return abs(value - previous) > max_jump


def _normal_center(channel: str) -> float:
    return {"heart_rate": 80.0, "respiration": 16.0, "body_temp": 36.8}[channel]


def _normal_range_width(channel: str) -> float:
    return {"heart_rate": 50.0, "respiration": 12.0, "body_temp": 1.2}[channel]


def _volatility_width(channel: str) -> float:
    return {"heart_rate": 45.0, "respiration": 14.0, "body_temp": 1.5}[channel]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _max_risk(a: str, b: str) -> str:
    return a if RISK_RANK.get(a, 0) >= RISK_RANK.get(b, 0) else b
