"""Mem0-style long-term memory service backed by local BGE embeddings and Redis."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, List, Optional

from . import memory_config
from .embedding_service import EmbeddingService
from .memory_extractor import (
    MemoryExtractor,
    is_low_value_text,
    is_question_like_text,
    normalize_memory_text,
)
from .memory_schema import MemoryItem
from .redis_vector_store import RedisVectorStore
try:
    from cognitive_module.frontend_state import redact_text
except Exception:  # pragma: no cover
    def redact_text(value: Any, max_chars: int = 240) -> str:
        return str(value or "")[:max_chars]

logger = logging.getLogger(__name__)


_ASSISTANT_REPLY_PREFIXES = (
    "根据我记住的信息",
    "我记得你",
    "好的，我记住",
    "我已经记住",
    "你喜欢",
    "你不喜欢",
)

_SHORT_TERM_ACTION_HINTS = (
    "天气",
    "新闻",
    "股价",
    "汇率",
    "播放",
    "放一首",
    "讲个故事",
    "讲个笑话",
    "提醒我",
)

_MEMORY_TYPE_MAP = {
    "profile": "identity",
    "routine": "habit",
    "health": "health_state",
    "reminder_preference": "schedule_preference",
    "style_preference": "preference",
}


def _bool_env(name: str, default: bool = False) -> bool:
    import os

    raw = os.getenv(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _preference_subject(content: str) -> str:
    raw = str(content or "").strip()
    raw = re.sub(r"^(?:用户|我)(?:最|平时|比较|很|挺|蛮|特别)?(?:不太|不|很不|特别不)?喜欢", "", raw)
    raw = re.sub(r"^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)", "", raw)
    raw = re.sub(r"^(?:听|吃|喝|看|用|玩)", "", raw)
    return raw.strip(" ，。；,.!?！？\n")


def _preference_polarity(content: str) -> str:
    text = str(content or "")
    if re.search(r"^(?:用户|我)(?:不太|不|很不|特别不)喜欢", text):
        return "negative"
    if re.search(r"^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)", text):
        return "negative"
    if "不喜欢" in text or "讨厌" in text:
        return "negative"
    if "喜欢" in text or "爱" in text:
        return "positive"
    return "unknown"


class Mem0MemoryService:
    """Single entry point for long-term memory.

    This class implements the project-facing Mem0 algorithm boundary: extract stable
    user facts from the original user utterance, embed them with the local BGE model,
    persist them in Redis vector storage, and retrieve top-k relevant memories with
    conflict metadata for downstream LLM decision and response generation.
    """

    def __init__(self, user_id: str = "default") -> None:
        self.default_user_id = str(user_id or "default")
        self.mode = "mem0"
        self.degraded = False
        self.reason = ""
        self.last_error = ""
        self.top_k = memory_config.MEMORY_TOP_K
        self.min_score = memory_config.MEMORY_MIN_SCORE
        self.redis_url = memory_config.REDIS_URL
        self.index_name = memory_config.MEMORY_INDEX_NAME
        self.distance_metric = memory_config.MEMORY_DISTANCE_METRIC
        self.extractor = MemoryExtractor()
        self.embedding = EmbeddingService(
            provider=memory_config.EMBEDDING_PROVIDER,
            model_path=memory_config.EMBEDDING_MODEL_PATH,
            vector_dim=memory_config.MEMORY_VECTOR_DIM,
        )
        self.store = RedisVectorStore(
            redis_url=self.redis_url,
            index_name=self.index_name,
            vector_dim=self.embedding.vector_dim,
            distance_metric=self.distance_metric,
        )
        self._recent_user_texts: Dict[str, List[str]] = {}
        if not self.store.connect():
            self.last_error = self.store.error or "redis connect failed"
            raise RuntimeError(self.last_error)
        if not self.store.ensure_index():
            self.last_error = self.store.error or "redis index init failed"
            raise RuntimeError(self.last_error)
        if self.embedding.degraded:
            self.degraded = True
            self.reason = self.embedding.reason
        logger.info(
            "mem0 memory ready backend=%s redis=%s index=%s embedding_provider=%s dim=%s degraded=%s model_path=%s",
            self.mode,
            self.redis_url,
            self.index_name,
            self.embedding.provider,
            self.embedding.vector_dim,
            self.degraded,
            memory_config.EMBEDDING_MODEL_PATH,
        )

    def add_memory(self, text: str, metadata: Optional[Dict[str, Any]] = None, user_id: Optional[str] = None) -> Dict[str, Any]:
        uid = self._uid(user_id)
        content = str(text or "").strip()
        if not content:
            return {"ok": True, "backend": self.mode, "written": 0, "skipped": True, "reason": "empty_text"}
        meta = self._base_metadata(uid, metadata or {})
        memory_type = str(meta.get("memory_type") or "other")
        item = MemoryItem(user_id=uid, content=content, memory_type=memory_type, metadata=meta)
        stored = self._upsert_item(item)
        logger.info("mem0 add_memory user_id=%s memory_id=%s type=%s text=%s", uid, stored.get("id"), memory_type, content[:300])
        return {
            "ok": True,
            "backend": self.mode,
            "degraded": self.degraded,
            "written": 1,
            "written_memories": [stored],
            "extracted_memories": [{"content": content, "memory_type": memory_type, "metadata": meta}],
            "errors": [],
        }

    def search_memory(self, query: str, limit: int = 5, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._uid(user_id)
        q = str(query or "").strip()
        if not q:
            return []
        logger.info("mem0 retrieve query user_id=%s top_k=%s min_score=%s query=%s", uid, limit, self.min_score, q[:500])
        vector = self.embedding.embed_text(q)
        results = self.store.search(vector, uid, top_k=max(1, int(limit or self.top_k)), min_score=self.min_score)
        results = self._mark_conflicts(results)
        logger.info(
            "mem0 retrieve done user_id=%s hit_count=%s hits=%s",
            uid,
            len(results),
            [
                {
                    "id": row.get("id"),
                    "type": row.get("memory_type"),
                    "score": row.get("score"),
                    "conflict": bool((row.get("metadata") or {}).get("conflict")),
                    "content": str(row.get("content") or "")[:120],
                }
                for row in results
            ],
        )
        return results

    def get_all_memories(self, user_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.store.list_user_memories(self._uid(user_id), limit=max(1, int(limit)))

    def delete_memory(self, user_id_or_memory_id: str, memory_id: Optional[str] = None, user_id: Optional[str] = None) -> Dict[str, Any]:
        if memory_id is None:
            uid = self._uid(user_id)
            mid = str(user_id_or_memory_id or "")
        else:
            uid = self._uid(user_id_or_memory_id)
            mid = str(memory_id or "")
        ok = self.store.delete_memory(uid, mid)
        return {"ok": ok, "memory_id": mid}

    def clear_user_memories(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        uid = self._uid(user_id)
        result = self.store.clear_user_memories(uid)
        logger.info("mem0 clear user_id=%s deleted=%s", uid, result.get("deleted", 0))
        return result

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
        logger.info(
            "mem0 writer triggered user_id=%s intent=%s candidate=%s text=%s",
            uid,
            ctx.get("intent"),
            ctx.get("memory_candidate"),
            text[:500],
        )
        if reject_reason:
            logger.info("mem0 writer rejected user_id=%s reason=%s text=%s", uid, reject_reason, text[:300])
            return self._skip_result(reject_reason)

        extractions = self.extractor.extract(text, assistant_text)
        if not extractions:
            logger.info("mem0 writer rejected user_id=%s reason=no_stable_memory text=%s", uid, text[:300])
            return self._skip_result("no_stable_memory")

        existing = self.store.list_user_memories(uid, limit=500)
        existing_by_fact = {
            str((row.get("metadata") or {}).get("fact_key") or row.get("fact_key") or ""): row
            for row in existing
            if str((row.get("metadata") or {}).get("fact_key") or row.get("fact_key") or "")
        }
        written: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []

        for extraction in extractions:
            content = str(extraction.get("content") or "").strip()
            if not content:
                continue
            metadata = self._metadata_from_extraction(uid, text, extraction, ctx)
            fact_key = str(metadata.get("fact_key") or "")
            existing_row = existing_by_fact.get(fact_key)
            existing_item = MemoryItem.from_dict(existing_row) if existing_row else None
            memory_type = str(metadata.get("memory_type") or extraction.get("memory_type") or "other")
            base_item = MemoryItem(user_id=uid, content=content, memory_type=memory_type, metadata=metadata)
            item = MemoryItem(
                user_id=uid,
                content=content,
                memory_type=memory_type,
                memory_id=existing_item.memory_id if existing_item else base_item.memory_id,
                metadata=metadata,
                created_at=existing_item.created_at if existing_item else base_item.created_at,
                updated_at=base_item.updated_at,
                importance=float(extraction.get("importance") or 0.0),
            )
            try:
                stored = self._upsert_item(item)
                written.append(stored)
                if fact_key:
                    existing_by_fact[fact_key] = stored
                logger.info(
                    "mem0 writer stored user_id=%s memory_id=%s type=%s fact_key=%s text=%s",
                    uid,
                    stored.get("id") or stored.get("memory_id"),
                    memory_type,
                    fact_key,
                    content[:300],
                )
            except Exception as exc:
                self.last_error = str(exc)
                errors.append({"content": content, "memory_type": memory_type, "error": str(exc)})
                logger.exception("mem0 writer failed user_id=%s fact_key=%s: %s", uid, fact_key, exc)

        return {
            "ok": bool(written) or not errors,
            "backend": self.mode,
            "degraded": self.degraded,
            "extracted_memories": list(extractions),
            "written_memories": written,
            "written": len(written),
            "errors": errors,
            "skipped": not bool(written),
        }

    def retrieve_memory(self, user_id: str, query: str, top_k: int = 5, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.search_memory(query, limit=max(1, int(limit or top_k or self.top_k)), user_id=user_id)

    def list_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return self.get_all_memories(user_id=user_id, limit=limit)

    def clear_memories(self, user_id: str) -> Dict[str, Any]:
        return self.clear_user_memories(user_id=user_id)

    def health_check(self) -> Dict[str, Any]:
        redis_status = self.store.health_check()
        embedding_status = self.embedding.health_check()
        last_error = self.last_error or self.store.error or self.reason or embedding_status.get("reason", "")
        return {
            "ok": bool(redis_status.get("ok")),
            "mode": self.mode,
            "backend": self.mode,
            "degraded": self.degraded or bool(embedding_status.get("degraded")),
            "reason": last_error,
            "last_error": last_error,
            "config": memory_config.as_dict(),
            "user_id_strategy": "single_user_mode" if _bool_env("SINGLE_USER_MODE", True) else "session_based",
            "write_enabled": bool(redis_status.get("ok")),
            "retrieve_enabled": bool(redis_status.get("ok")),
            "redis": {
                "connected": bool(redis_status.get("redis_connected")),
                "index_exists": bool(redis_status.get("index_exists")),
                "index_name": redis_status.get("index_name"),
                "memory_count": redis_status.get("memory_count", 0),
                "distance_metric": redis_status.get("distance_metric"),
                "redis_url": redis_status.get("redis_url"),
            },
            "embedding": embedding_status,
        }

    def get_recent_user_texts(self, user_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(self._uid(user_id), [])[-max(1, int(limit)) :]

    def _uid(self, user_id: Optional[str]) -> str:
        return str(user_id or self.default_user_id or "default")

    def _upsert_item(self, item: MemoryItem) -> Dict[str, Any]:
        vector = self.embedding.embed_text(item.content)
        stored = self.store.upsert_memory(
            {
                "id": item.memory_id,
                "user_id": item.user_id,
                "content": item.content,
                "memory_type": item.memory_type,
                "importance": item.importance,
                "metadata": item.metadata,
                "embedding": vector,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
            }
        )
        stored.setdefault("memory_id", stored.get("id") or item.memory_id)
        return stored

    def _base_metadata(self, user_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        meta = dict(metadata or {})
        memory_type = str(meta.get("memory_type") or meta.get("type") or "other")
        memory_type = _MEMORY_TYPE_MAP.get(memory_type, memory_type)
        meta.update(
            {
                "user_id": user_id,
                "source": meta.get("source") or "user_input",
                "memory_type": memory_type,
                "confidence": float(meta.get("confidence") or 0.9),
                "created_from": meta.get("created_from") or "original_user_text",
                "language": meta.get("language") or "zh",
                "is_question": bool(meta.get("is_question", False)),
                "memory_backend": "mem0",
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
        raw_type = str(extraction.get("memory_type") or raw_meta.get("memory_type") or "other")
        memory_type = _MEMORY_TYPE_MAP.get(raw_type, raw_type)
        raw_meta.update(
            {
                "user_id": user_id,
                "source": "user_input",
                "memory_type": memory_type,
                "intent": str(context.get("intent") or ""),
                "confidence": float(raw_meta.get("confidence") or 0.85),
                "created_from": "original_user_text",
                "original_user_text": redact_text(original_text, max_chars=180),
                "language": "zh",
                "is_question": False,
                "memory_backend": "mem0",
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
        if normalized.startswith(_ASSISTANT_REPLY_PREFIXES):
            return "assistant_reply_not_write"
        if normalized.startswith(("ASR接口异常", "未检测到有效语音", "我这边暂时没有听清")):
            return "asr_error_not_write"
        recent = self._recent_user_texts.get(str(context.get("user_id") or ""), [])
        if normalized and recent.count(text) >= 2:
            return "duplicate_recent_user_text"
        intent = str(context.get("intent") or "")
        if intent in {"weather_query", "reminder_create", "content_request", "news_query", "music_play", "story_request"}:
            return "short_term_action_not_write"
        if any(hint in normalized for hint in _SHORT_TERM_ACTION_HINTS) and not any(
            stable in normalized for stable in ("我喜欢", "我不喜欢", "我叫", "我是", "我每天", "我平时", "我最近")
        ):
            return "short_term_query_not_write"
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

    def _remember_recent(self, user_id: str, user_text: str) -> None:
        text = str(user_text or "").strip()
        if not text:
            return
        bucket = self._recent_user_texts.setdefault(user_id, [])
        bucket.append(text)
        self._recent_user_texts[user_id] = bucket[-40:]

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
