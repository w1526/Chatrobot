"""Memory data structures."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MemoryItem:
    user_id: str
    content: str
    memory_type: str = "other"
    memory_id: str = field(default_factory=lambda: uuid4().hex)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    importance: float = 0.0
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["metadata"] = dict(self.metadata or {})
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryItem":
        return cls(
            user_id=str(data.get("user_id") or data.get("session_id") or "default"),
            content=str(data.get("content") or ""),
            memory_type=str(data.get("memory_type") or "other"),
            memory_id=str(data.get("memory_id") or data.get("id") or uuid4().hex),
            metadata=dict(data.get("metadata") or {}),
            created_at=str(data.get("created_at") or utc_now_iso()),
            updated_at=str(data.get("updated_at") or data.get("created_at") or utc_now_iso()),
            importance=float(data.get("importance") or 0.0),
            score=float(data.get("score") or 0.0),
        )


@dataclass
class MemoryExtraction:
    should_write: bool
    content: str = ""
    memory_type: str = "other"
    importance: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_write": self.should_write,
            "content": self.content,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "metadata": dict(self.metadata or {}),
            "reason": self.reason,
        }
