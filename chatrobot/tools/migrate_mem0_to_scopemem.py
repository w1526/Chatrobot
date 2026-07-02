"""One-off migration from legacy Mem0/Redis memories to ScopeMem records."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory.mem0_memory import Mem0MemoryService  # noqa: E402
from memory.scopemem_memory import ScopeMemMemoryService  # noqa: E402


_TYPE_TO_SCOPE_KIND = {
    "identity": "profile",
    "profile": "profile",
    "preference": "preference",
    "family": "relation",
    "relation": "relation",
    "place": "profile",
    "health_state": "profile",
    "routine": "plan",
    "habit": "plan",
    "schedule_preference": "plan",
}


def _content(item: Dict[str, Any]) -> str:
    return str(item.get("content") or item.get("memory") or item.get("text") or "").strip()


def convert_mem0_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Convert one ChatRobot Mem0-compatible row into a ScopeMem repository row."""
    content = _content(item)
    metadata = dict(item.get("metadata") or {})
    memory_type = str(item.get("memory_type") or metadata.get("memory_type") or metadata.get("type") or "other")
    fact_key = str(metadata.get("fact_key") or item.get("fact_key") or "")
    return {
        "user_id": str(item.get("user_id") or metadata.get("user_id") or ""),
        "memory": content,
        "metadata": {
            **metadata,
            "memory_source": "migrated_mem0_atomic",
            "memory_kind": _TYPE_TO_SCOPE_KIND.get(memory_type, "episode"),
            "memory_topic": memory_type,
            "memory_type": memory_type,
            "legacy_backend": "mem0",
            "legacy_memory_id": str(item.get("id") or item.get("memory_id") or ""),
            "fact_key": fact_key,
            "importance": float(item.get("importance") or metadata.get("importance") or 0.0),
            "evidence_line": content,
        },
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
    }


def migrate_user(user_id: str, *, limit: int = 1000, dry_run: bool = False) -> Dict[str, Any]:
    source = Mem0MemoryService(user_id=user_id)
    try:
        items = source.list_memories(user_id, limit=limit)
    finally:
        close = getattr(source, "close", None)
        if callable(close):
            close()

    converted: List[Dict[str, Any]] = [
        row for row in (convert_mem0_item(item) for item in items) if row.get("user_id") and row.get("memory")
    ]
    if dry_run:
        return {"ok": True, "dry_run": True, "user_id": user_id, "source_count": len(items), "converted_count": len(converted)}

    target = ScopeMemMemoryService(user_id=user_id)
    try:
        written = target.import_records(converted)
    finally:
        target.close()
    return {
        "ok": True,
        "dry_run": False,
        "user_id": user_id,
        "source_count": len(items),
        "converted_count": len(converted),
        "written_count": len(written),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate ChatRobot Mem0 memories to ScopeMem.")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = migrate_user(args.user_id, limit=max(1, args.limit), dry_run=bool(args.dry_run))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
