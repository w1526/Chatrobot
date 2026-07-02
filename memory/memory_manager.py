"""Compatibility facade for long-term memory."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .mem0_memory import Mem0MemoryService
from .scopemem_memory import ScopeMemMemoryService
from .memory_extractor import is_low_value_text, MemoryExtractor
from .memory_schema import MemoryItem


class MemoryManager:
    def __init__(self) -> None:
        self.extractor = MemoryExtractor()
        self.service = build_configured_memory_service()
        self.available = True

    def add_memory(
        self,
        user_id: str,
        content: str,
        memory_type: str = "other",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[MemoryItem]:
        if is_low_value_text(content):
            return None
        result = self.service.add_memory(content, metadata={**(metadata or {}), "memory_type": memory_type}, user_id=user_id)
        if not result.get("ok"):
            return None
        memories = self.list_memories(user_id, limit=1)
        return MemoryItem.from_dict(memories[0]) if memories else None

    def add_from_dialogue(self, user_id: str, user_text: str, assistant_text: str = "") -> List[MemoryItem]:
        result = self.service.write_memory(user_id, user_text, assistant_text)
        items = result.get("written_memories") or []
        return [MemoryItem.from_dict(item) for item in items]

    def retrieve_memory(self, user_id: str, query: str, top_k: int = 5) -> List[MemoryItem]:
        return [MemoryItem.from_dict(item) for item in self.service.retrieve_memory(user_id, query, top_k=top_k)]

    def search_relevant_memories(self, user_id: str, query: str, top_k: int = 5) -> List[MemoryItem]:
        return self.retrieve_memory(user_id, query, top_k=top_k)

    def build_memory_context(self, user_id: str, query: str, top_k: int = 5) -> str:
        items = self.retrieve_memory(user_id, query, top_k=top_k)
        if not items:
            return ""
        return "\n".join([f"{i}. [{item.memory_type}] {item.content}" for i, item in enumerate(items, 1)])

    def cleanup_low_value_memories(self, user_id: str) -> Dict[str, Any]:
        items = self.list_memories(user_id)
        candidates = [item for item in items if is_low_value_text(item.content)]
        return {
            "mode": "dry_run",
            "candidate_count": len(candidates),
            "candidates": [item.to_dict() for item in candidates],
        }

    def list_memories(self, user_id: str, limit: int = 100) -> List[MemoryItem]:
        return [MemoryItem.from_dict(item) for item in self.service.list_memories(user_id, limit=limit)]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        return bool(self.service.delete_memory(user_id, memory_id).get("ok"))

    def health_check(self) -> Dict[str, Any]:
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "mode": self.service.health_check().get("mode", "mem0"),
            "degraded": self.service.health_check().get("degraded", False),
            "redis": self.service.health_check().get("redis", {}),
            "embedding": self.service.health_check().get("embedding", {}),
        }


def selected_memory_backend_name() -> str:
    # Switch the long-term memory algorithm from .env / process environment.
    # - MEMORY_BACKEND=mem0: use the legacy Mem0-style service.
    # - MEMORY_BACKEND=scopemem: use the new ScopeMem adapter.
    # Any other value falls back to `scopemem` so new deployments keep using the new backend.
    backend = (os.getenv("MEMORY_BACKEND", "scopemem").strip().lower() or "scopemem")
    return backend if backend in {"mem0", "scopemem"} else "scopemem"


def build_configured_memory_service(*, user_id: str = "default"):
    backend = selected_memory_backend_name()
    if backend == "mem0":
        return Mem0MemoryService(user_id=user_id)
    return ScopeMemMemoryService(user_id=user_id)
