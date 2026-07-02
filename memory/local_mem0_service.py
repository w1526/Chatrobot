"""Backward-compatible import for the Mem0 long-term memory service."""
from __future__ import annotations

from .mem0_memory import Mem0MemoryService


class LocalMem0Service(Mem0MemoryService):
    """Compatibility alias kept for older imports and tests."""

