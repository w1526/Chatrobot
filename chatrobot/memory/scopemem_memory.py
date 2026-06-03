"""ScopeMem-backed long-term memory service for ChatRobot.

This adapter keeps the project-facing Mem0-like interface, but uses ScopeMem's
storage/index components underneath so the chatbot can switch algorithms
through `MEMORY_BACKEND=scopemem` without rewriting the rest of the system.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4

from .embedding_service import EmbeddingService
from .memory_extractor import MemoryExtractor, is_low_value_text, is_question_like_text, normalize_memory_text
from .memory_schema import MemoryItem


def _cosine(left: List[float], right: List[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    dot = sum(left[index] * right[index] for index in range(size))
    left_norm = sum(value * value for value in left[:size]) ** 0.5
    right_norm = sum(value * value for value in right[:size]) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _filter_matches(payload: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    for key, value in (filters or {}).items():
        if payload.get(key) != value:
            return False
    return True


class JsonlMemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def extend(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not records:
            return []
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return records

    def replace_all(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return records

    def all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with self._lock:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def list(self, *, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        records = self.all()
        if user_id is None:
            return records
        return [record for record in records if record.get("user_id") == user_id]

    def reset(self) -> None:
        with self._lock:
            if self.path.exists():
                self.path.unlink()


class QdrantVectorIndex:
    """ScopeMem-style vector index with an in-process fallback implementation."""

    def __init__(self, *, path: str | Path, collection_name: str, embedding_dims: int, embedder: Any):
        self.path = Path(path)
        self.collection_name = collection_name
        self.embedding_dims = embedding_dims
        self.embedder = embedder
        self.path.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, Dict[str, Any]] = {}
        self._vectors: Dict[str, List[float]] = {}

    def upsert(self, records: Iterable[Dict[str, Any]]) -> None:
        for record in records:
            record_id = str(record.get("id") or "")
            if not record_id:
                continue
            self._records[record_id] = dict(record)
            self._vectors[record_id] = self.embedder.embed(str(record.get("memory") or ""))

    def search(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        query_vector = self.embedder.embed(query)
        rows: List[Dict[str, Any]] = []
        search_filters = {"user_id": user_id, **(filters or {})}
        for record_id, record in self._records.items():
            payload = {"user_id": record.get("user_id"), **(record.get("metadata", {}) or {})}
            if not _filter_matches(payload, search_filters):
                continue
            item = dict(record)
            item["score"] = float(_cosine(query_vector, self._vectors.get(record_id, [])))
            rows.append(item)
        rows.sort(key=lambda item: item.get("score", 0.0), reverse=True)
        return rows[:top_k]

    def reset(self) -> None:
        self._records.clear()
        self._vectors.clear()

    def close(self) -> None:
        return None


class ScopeMemoryRepository:
    def __init__(self, *, store: JsonlMemoryStore, index: QdrantVectorIndex):
        self.store = store
        self.index = index
        existing = self.store.all()
        if existing:
            self.index.upsert(existing)

    def add_memories(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for record in records:
            memory = " ".join(str(record.get("memory") or "").split()).strip()
            user_id = str(record.get("user_id") or "")
            if not memory or not user_id:
                continue
            normalized.append(
                {
                    "id": str(record.get("id") or uuid4().hex),
                    "user_id": user_id,
                    "memory": memory,
                    "hash": str(record.get("hash") or hashlib.md5(memory.encode("utf-8")).hexdigest()),
                    "metadata": dict(record.get("metadata") or {}),
                    "created_at": record.get("created_at") or _now_iso(),
                    "updated_at": record.get("updated_at"),
                }
            )
        self.store.extend(normalized)
        self.index.upsert(normalized)
        return normalized

    def list_memories(
        self,
        *,
        user_id: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        records = self.store.list(user_id=user_id)
        for key, value in (filters or {}).items():
            records = [
                record
                for record in records
                if (record.get("metadata", {}) or {}).get(key) == value or record.get(key) == value
            ]
        return records

    def search(self, *, user_id: str, query: str, top_k: int, filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return self.index.search(user_id=user_id, query=query, top_k=top_k, filters=filters)

    def reset(self) -> None:
        self.store.reset()
        self.index.reset()

    def close(self) -> None:
        self.index.close()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fact_key(memory_type: str, content: str) -> str:
    payload = f"{memory_type}|{content}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:24]


def _preference_subject(content: str) -> str:
    raw = str(content or "").strip()
    prefixes = (
        "用户最喜欢",
        "用户平时喜欢",
        "用户比较喜欢",
        "用户很喜欢",
        "用户挺喜欢",
        "用户蛮喜欢",
        "用户特别喜欢",
        "用户不太喜欢",
        "用户不喜欢",
        "用户很不喜欢",
        "用户特别不喜欢",
        "用户讨厌",
        "用户很讨厌",
        "用户特别讨厌",
        "我最喜欢",
        "我平时喜欢",
        "我比较喜欢",
        "我喜欢",
        "我不喜欢",
        "我讨厌",
    )
    for prefix in prefixes:
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break
    for leading in ("吃", "喝", "听", "看", "用", "玩"):
        if raw.startswith(leading):
            raw = raw[len(leading) :]
            break
    return raw.strip(" ，。；,.!?！？\n")


def _preference_polarity(content: str) -> str:
    text = str(content or "")
    if any(token in text for token in ("不喜欢", "不太喜欢", "讨厌")):
        return "negative"
    if "喜欢" in text or "爱" in text:
        return "positive"
    return "unknown"


class _ScopeMemEmbedderAdapter:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    def embed(self, text: str) -> List[float]:
        return self.embedding_service.embed_text(text or "")


class ScopeMemMemoryService:
    """Compatibility-oriented adapter that exposes the old memory service shape."""

    def __init__(self, user_id: str = "default") -> None:
        self.default_user_id = str(user_id or "default")
        self.mode = "scopemem"
        self.extractor = MemoryExtractor()
        self.embedding = EmbeddingService()
        self.degraded = bool(self.embedding.degraded)
        self.reason = str(self.embedding.reason or "")
        self._recent_user_texts: Dict[str, List[str]] = {}

        store_dir = Path(__file__).resolve().parents[1] / "runs" / "scopemem_memory" / "store"
        self.repository = ScopeMemoryRepository(
            store=JsonlMemoryStore(store_dir / "memories.jsonl"),
            index=QdrantVectorIndex(
                path=store_dir / "qdrant",
                collection_name="chatrobot_scopemem",
                embedding_dims=self.embedding.vector_dim,
                embedder=_ScopeMemEmbedderAdapter(self.embedding),
            ),
        )

    def _uid(self, user_id: Optional[str]) -> str:
        return str(user_id or self.default_user_id or "default")

    def _remember_recent(self, user_id: str, user_text: str) -> None:
        text = str(user_text or "").strip()
        if not text:
            return
        bucket = self._recent_user_texts.setdefault(user_id, [])
        bucket.append(text)
        self._recent_user_texts[user_id] = bucket[-40:]

    def _base_metadata(self, user_id: str, metadata: Dict[str, Any], *, content: str) -> Dict[str, Any]:
        meta = dict(metadata or {})
        memory_type = str(meta.get("memory_type") or meta.get("type") or "other")
        meta.update(
            {
                "user_id": user_id,
                "source": meta.get("source") or "user_input",
                "memory_type": memory_type,
                "confidence": float(meta.get("confidence") or 0.9),
                "created_from": meta.get("created_from") or "original_user_text",
                "language": meta.get("language") or "zh",
                "is_question": bool(meta.get("is_question", False)),
                "memory_backend": "scopemem",
                "fact_key": str(meta.get("fact_key") or _fact_key(memory_type, content)),
            }
        )
        return meta

    def _metadata_from_extraction(
        self,
        user_id: str,
        original_text: str,
        extraction: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        raw_meta = dict(extraction.get("metadata") or {})
        memory_type = str(extraction.get("memory_type") or raw_meta.get("memory_type") or "other")
        raw_meta.update(
            {
                "user_id": user_id,
                "source": "user_input",
                "memory_type": memory_type,
                "intent": str(context.get("intent") or ""),
                "confidence": float(raw_meta.get("confidence") or 0.85),
                "created_from": "original_user_text",
                "original_user_text": str(original_text or "")[:180],
                "language": "zh",
                "is_question": False,
                "memory_backend": "scopemem",
                "fact_key": str(raw_meta.get("fact_key") or _fact_key(memory_type, str(extraction.get("content") or ""))),
            }
        )
        return raw_meta

    def _reject_reason(self, text: str, context: Dict[str, Any]) -> str:
        normalized = normalize_memory_text(text)
        if not normalized:
            return "empty_text"
        if context.get("intent") == "memory_query":
            return "memory_query_not_write"
        if is_question_like_text(normalized):
            return "question_not_write"
        if is_low_value_text(normalized):
            return "low_value_text"
        recent = self._recent_user_texts.get(str(context.get("user_id") or ""), [])
        if normalized and recent.count(text) >= 2:
            return "duplicate_recent_user_text"
        return ""

    def _skip_result(self, reason: str) -> Dict[str, Any]:
        return {
            "ok": True,
            "backend": self.mode,
            "degraded": self.degraded,
            "extracted_memories": [],
            "written_memories": [],
            "written": 0,
            "errors": [],
            "skipped": True,
            "reason": reason,
        }

    def _convert_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(record.get("metadata") or {})
        return {
            "id": str(record.get("id") or record.get("memory_id") or ""),
            "memory_id": str(record.get("memory_id") or record.get("id") or ""),
            "user_id": str(record.get("user_id") or self.default_user_id),
            "content": str(record.get("memory") or record.get("content") or ""),
            "memory_type": str(metadata.get("memory_type") or metadata.get("memory_kind") or "other"),
            "score": float(record.get("score") or 0.0),
            "metadata": metadata,
            "created_at": str(record.get("created_at") or ""),
            "updated_at": str(record.get("updated_at") or record.get("created_at") or ""),
            "importance": float(record.get("importance") or 0.0),
        }

    def _mark_conflicts(self, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        result = [dict(row) for row in rows]
        by_subject: Dict[str, Dict[str, List[int]]] = {}
        for idx, row in enumerate(result):
            if str(row.get("memory_type") or "") != "preference":
                continue
            content = str(row.get("content") or "")
            subject = _preference_subject(content)
            polarity = _preference_polarity(content)
            if not subject or polarity == "unknown":
                continue
            by_subject.setdefault(subject, {}).setdefault(polarity, []).append(idx)

        for subject, bucket in by_subject.items():
            if not (bucket.get("positive") and bucket.get("negative")):
                continue
            for idx in bucket.get("positive", []) + bucket.get("negative", []):
                meta = dict(result[idx].get("metadata") or {})
                meta["conflict"] = True
                meta["conflict_type"] = "preference_polarity"
                meta["conflict_subject"] = subject
                result[idx]["metadata"] = meta
                result[idx]["conflict"] = True
        return result

    def _rewrite_all(self, records: List[Dict[str, Any]]) -> None:
        self.repository.reset()
        if records:
            self.repository.add_memories(records)

    def add_memory(self, text: str, metadata: Optional[Dict[str, Any]] = None, user_id: Optional[str] = None) -> Dict[str, Any]:
        uid = self._uid(user_id)
        content = str(text or "").strip()
        if not content:
            return {"ok": True, "backend": self.mode, "written": 0, "written_memories": [], "skipped": True}
        now = _now_iso()
        meta = self._base_metadata(uid, metadata or {}, content=content)
        record = {
            "id": uuid4().hex,
            "user_id": uid,
            "memory": content,
            "metadata": meta,
            "created_at": now,
            "updated_at": now,
        }
        self.repository.add_memories([record])
        return {"ok": True, "backend": self.mode, "written": 1, "written_memories": [self._convert_record(record)]}

    def write_memory(
        self,
        user_id: str,
        user_text: str,
        assistant_text: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        uid = self._uid(user_id)
        text = str(user_text or "").strip()
        self._remember_recent(uid, text)
        ctx = dict(context or {})
        ctx["user_id"] = uid
        reject_reason = self._reject_reason(text, ctx)
        if reject_reason:
            return self._skip_result(reject_reason)

        extractions = list(self.extractor.extract(text, assistant_text) or [])
        if not extractions:
            return self._skip_result("no_stable_memory")

        existing_rows = self.list_memories(uid, limit=500)
        existing_by_fact = {
            str((row.get("metadata") or {}).get("fact_key") or ""): row
            for row in existing_rows
            if str((row.get("metadata") or {}).get("fact_key") or "")
        }

        now = _now_iso()
        new_records: List[Dict[str, Any]] = []
        written_rows: List[Dict[str, Any]] = []
        for extraction in extractions:
            content = str(extraction.get("content") or "").strip()
            if not content:
                continue
            metadata = self._metadata_from_extraction(uid, text, extraction, ctx)
            fact_key = str(metadata.get("fact_key") or "")
            if fact_key and fact_key in existing_by_fact:
                written_rows.append(existing_by_fact[fact_key])
                continue
            record = {
                "id": uuid4().hex,
                "user_id": uid,
                "memory": content,
                "metadata": metadata,
                "created_at": now,
                "updated_at": now,
            }
            new_records.append(record)
            written_rows.append(self._convert_record(record))

        if new_records:
            self.repository.add_memories(new_records)

        return {
            "ok": True,
            "backend": self.mode,
            "degraded": self.degraded,
            "extracted_memories": extractions,
            "written_memories": written_rows,
            "written": len(new_records),
            "errors": [],
            "skipped": not bool(new_records),
        }

    def search_memory(self, query: str, limit: int = 5, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._uid(user_id)
        rows = self.repository.search(user_id=uid, query=str(query or ""), top_k=max(1, int(limit or 5)))
        return self._mark_conflicts([self._convert_record(row) for row in rows])

    def retrieve_memory(self, user_id: str, query: str, top_k: int = 5, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.search_memory(query, limit=max(1, int(limit or top_k or 5)), user_id=user_id)

    def list_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        uid = self._uid(user_id)
        rows = self.repository.list_memories(user_id=uid)[: max(1, int(limit or 50))]
        return [self._convert_record(row) for row in rows]

    def get_all_memories(self, user_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.list_memories(self._uid(user_id), limit=limit)

    def clear_memories(self, user_id: str) -> Dict[str, Any]:
        uid = self._uid(user_id)
        all_rows = self.repository.list_memories()
        deleted = len([row for row in all_rows if str(row.get("user_id") or "") == uid])
        remaining = [row for row in all_rows if str(row.get("user_id") or "") != uid]
        self._rewrite_all(remaining)
        self._recent_user_texts.pop(uid, None)
        return {"ok": True, "deleted": deleted}

    def clear_user_memories(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        return self.clear_memories(self._uid(user_id))

    def delete_memory(self, user_id: str, memory_id: str) -> Dict[str, Any]:
        uid = self._uid(user_id)
        all_rows = self.repository.list_memories()
        before = len(all_rows)
        remaining = [
            row
            for row in all_rows
            if not (str(row.get("user_id") or "") == uid and str(row.get("id") or "") == str(memory_id or ""))
        ]
        deleted = len(remaining) < before
        if deleted:
            self._rewrite_all(remaining)
        return {"ok": deleted, "memory_id": str(memory_id)}

    def get_recent_user_texts(self, user_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(self._uid(user_id), [])[-max(1, int(limit)) :]

    def health_check(self) -> Dict[str, Any]:
        total = len(self.repository.list_memories())
        return {
            "ok": True,
            "mode": self.mode,
            "backend": self.mode,
            "degraded": self.degraded,
            "reason": self.reason,
            "last_error": self.reason,
            "write_enabled": True,
            "retrieve_enabled": True,
            "redis": {
                "connected": False,
                "index_exists": True,
                "index_name": "chatrobot_scopemem",
                "memory_count": total,
                "distance_metric": "COSINE",
                "redis_url": "",
            },
            "embedding": self.embedding.health_check(),
        }

    def close(self) -> None:
        self.repository.close()
