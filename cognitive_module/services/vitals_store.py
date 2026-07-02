"""Persistent vital-sign records for external elder vitals ingestion."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VITALS_DB_PATH = PROJECT_ROOT / "runtime" / "vitals.db"
FALLBACK_VITALS_DB_PATH = Path("/tmp/chatrobot/vitals.db")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _json_text(payload: Any) -> str:
    if payload is None:
        return ""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


def _parse_json_text(value: Any) -> Any:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def normalize_vitals_time(value: Any, *, end_of_day: bool = False) -> str:
    raw = str(value or "").strip()
    if not raw:
        return _utc_now_iso()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        suffix = "23:59:59" if end_of_day else "00:00:00"
        raw = f"{raw}T{suffix}Z"
    normalized = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        raise ValueError("invalid_time")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class VitalsStore:
    def __init__(self, db_path: str | os.PathLike[str] | None = None) -> None:
        configured = str(db_path or os.getenv("CHATROBOT_VITALS_DB_PATH", "")).strip()
        self.db_path = Path(configured) if configured else DEFAULT_VITALS_DB_PATH
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        last_error: Exception | None = None
        for candidate in (self.db_path, FALLBACK_VITALS_DB_PATH):
            try:
                candidate.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(candidate), timeout=30, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA foreign_keys=ON")
                self.db_path = candidate
                return conn
            except Exception as exc:
                last_error = exc
                continue
        if last_error is not None:
            raise last_error
        raise RuntimeError("unable_to_open_vitals_store")

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vital_sign_records (
                    vital_record_id TEXT PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    device_sn TEXT NOT NULL DEFAULT '',
                    measured_at TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    heart_rate REAL,
                    systolic_pressure REAL,
                    diastolic_pressure REAL,
                    blood_oxygen REAL,
                    body_temperature REAL,
                    respiratory_rate REAL,
                    risk_level TEXT NOT NULL DEFAULT '',
                    alerts_json TEXT NOT NULL DEFAULT '',
                    units_result_json TEXT NOT NULL DEFAULT '',
                    sensor_risk_context_json TEXT NOT NULL DEFAULT '',
                    raw_payload_json TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_vital_sign_person_measured
                    ON vital_sign_records(person_id, measured_at);
                """
            )
            conn.commit()

    def create_record(
        self,
        *,
        person_id: str,
        device_sn: str = "",
        measured_at: str = "",
        received_at: str = "",
        heart_rate: Any = None,
        systolic_pressure: Any = None,
        diastolic_pressure: Any = None,
        blood_oxygen: Any = None,
        body_temperature: Any = None,
        respiratory_rate: Any = None,
        risk_level: str = "",
        alerts: Any = None,
        units_result: Any = None,
        sensor_risk_context: Any = None,
        raw_payload: Any = None,
        metadata: Any = None,
        vital_record_id: str = "",
    ) -> dict[str, Any]:
        owner = str(person_id or "").strip()
        if not owner:
            raise ValueError("person_id_required")
        received = normalize_vitals_time(received_at) if received_at else _utc_now_iso()
        measured = normalize_vitals_time(measured_at) if measured_at else received
        rid = str(vital_record_id or f"vital_{uuid4().hex}").strip()
        record = {
            "vital_record_id": rid,
            "person_id": owner,
            "device_sn": str(device_sn or "").strip(),
            "measured_at": measured,
            "received_at": received,
            "heart_rate": _float_or_none(heart_rate),
            "systolic_pressure": _float_or_none(systolic_pressure),
            "diastolic_pressure": _float_or_none(diastolic_pressure),
            "blood_oxygen": _float_or_none(blood_oxygen),
            "body_temperature": _float_or_none(body_temperature),
            "respiratory_rate": _float_or_none(respiratory_rate),
            "risk_level": str(risk_level or "").strip(),
            "alerts_json": _json_text(alerts or []),
            "units_result_json": _json_text(units_result or {}),
            "sensor_risk_context_json": _json_text(sensor_risk_context or {}),
            "raw_payload_json": _json_text(raw_payload or {}),
            "metadata_json": _json_text(metadata or {}),
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vital_sign_records (
                    vital_record_id, person_id, device_sn, measured_at, received_at,
                    heart_rate, systolic_pressure, diastolic_pressure, blood_oxygen,
                    body_temperature, respiratory_rate, risk_level, alerts_json,
                    units_result_json, sensor_risk_context_json, raw_payload_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["vital_record_id"],
                    record["person_id"],
                    record["device_sn"],
                    record["measured_at"],
                    record["received_at"],
                    record["heart_rate"],
                    record["systolic_pressure"],
                    record["diastolic_pressure"],
                    record["blood_oxygen"],
                    record["body_temperature"],
                    record["respiratory_rate"],
                    record["risk_level"],
                    record["alerts_json"],
                    record["units_result_json"],
                    record["sensor_risk_context_json"],
                    record["raw_payload_json"],
                    record["metadata_json"],
                ),
            )
            conn.commit()
        return self.get_record(rid) or {}

    def get_record(self, vital_record_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM vital_sign_records WHERE vital_record_id = ?",
                (str(vital_record_id or "").strip(),),
            ).fetchone()
        return self._record_from_row(row)

    def list_records(
        self,
        *,
        person_id: str,
        start_time: str = "",
        end_time: str = "",
        limit: int = 100,
        offset: int = 0,
        order: str = "desc",
    ) -> list[dict[str, Any]]:
        owner = str(person_id or "").strip()
        if not owner:
            raise ValueError("person_id_required")
        capped_limit = min(max(int(limit or 100), 1), 500)
        safe_offset = max(int(offset or 0), 0)
        sort = "ASC" if str(order or "").lower() == "asc" else "DESC"
        clauses = ["person_id = ?"]
        params: list[Any] = [owner]
        if start_time:
            clauses.append("measured_at >= ?")
            params.append(normalize_vitals_time(start_time))
        if end_time:
            clauses.append("measured_at <= ?")
            params.append(normalize_vitals_time(end_time, end_of_day=True))
        params.extend([capped_limit, safe_offset])
        query = f"""
            SELECT * FROM vital_sign_records
            WHERE {' AND '.join(clauses)}
            ORDER BY measured_at {sort}, vital_record_id {sort}
            LIMIT ? OFFSET ?
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [record for row in rows if (record := self._record_from_row(row))]

    @staticmethod
    def _record_from_row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        data = _row_to_dict(row)
        if not data:
            return None
        data["alerts"] = _parse_json_text(data.pop("alerts_json", "")) or []
        data["units_result"] = _parse_json_text(data.pop("units_result_json", "")) or {}
        data["sensor_risk_context"] = _parse_json_text(data.pop("sensor_risk_context_json", "")) or {}
        data["raw_payload"] = _parse_json_text(data.pop("raw_payload_json", "")) or {}
        data["metadata"] = _parse_json_text(data.pop("metadata_json", "")) or {}
        return data


_DEFAULT_STORE: Optional[VitalsStore] = None


def get_vitals_store() -> VitalsStore:
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = VitalsStore()
    return _DEFAULT_STORE
