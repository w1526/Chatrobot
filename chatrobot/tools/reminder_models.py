"""Data model for the MCP Reminder Tool MVP store."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Mapping, Optional


REMINDER_STATUSES = frozenset({"pending", "triggered", "done", "cancelled"})
REMINDER_PRIORITIES = frozenset({"low", "normal", "high"})


@dataclass(frozen=True)
class Reminder:
    id: str
    user_id: str
    title: str
    content: str
    raw_user_input: str
    remind_at: str
    timezone: str
    priority: str
    status: str
    created_at: str
    updated_at: str
    last_triggered_at: Optional[str] = None
    completed_at: Optional[str] = None
    startup_notified_at: Optional[str] = None
    source: str = "text"
    confirm_required: bool = False

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "Reminder":
        return cls(
            id=str(row["id"]),
            user_id=str(row["user_id"]),
            title=str(row["title"] or ""),
            content=str(row["content"] or ""),
            raw_user_input=str(row["raw_user_input"] or ""),
            remind_at=str(row["remind_at"] or ""),
            timezone=str(row["timezone"] or "Asia/Shanghai"),
            priority=str(row["priority"] or "normal"),
            status=str(row["status"] or "pending"),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
            last_triggered_at=row["last_triggered_at"],
            completed_at=row["completed_at"],
            startup_notified_at=row["startup_notified_at"],
            source=str(row["source"] or "text"),
            confirm_required=bool(row["confirm_required"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_valid_status(status: str) -> str:
    value = str(status or "").strip()
    if value not in REMINDER_STATUSES:
        raise ValueError(f"invalid reminder status: {status!r}")
    return value


def ensure_valid_priority(priority: str) -> str:
    value = str(priority or "").strip()
    if value not in REMINDER_PRIORITIES:
        raise ValueError(f"invalid reminder priority: {priority!r}")
    return value


def normalize_datetime_value(value: datetime | str) -> str:
    if isinstance(value, datetime):
        return value.replace(microsecond=0).isoformat()
    text = str(value or "").strip()
    if not text:
        raise ValueError("remind_at is required")
    return text
