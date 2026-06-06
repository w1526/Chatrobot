"""ScopeMem-backed long-term memory service for ChatRobot.

The public surface intentionally stays Mem0-like because the rest of
ChatRobot already calls `write_memory/search_memory/list_memories`. Internally
this adapter delegates construction and retrieval to ScopeMem's native
`ScopeMemory` API: session-grounded construction, episodic chunks, local
contracts, query variants, and hybrid reranking.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .embedding_service import EmbeddingService
from .memory_extractor import MemoryExtractor, is_low_value_text, is_question_like_text, normalize_memory_text
from .query_classifier import classify_memory_query, memory_matches_query_spec

try:  # Exposed at module level so tests can monkeypatch the native API.
    import scopemem as _scopemem_package
    from scopemem import ScopeMemConfig, ScopeMemory
    _SCOPEMEM_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only if the native package is missing.
    _scopemem_package = None  # type: ignore
    ScopeMemConfig = None  # type: ignore
    ScopeMemory = None  # type: ignore
    _SCOPEMEM_IMPORT_ERROR = str(exc)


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

_MEMORY_TYPE_TO_SCOPE_KIND = {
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

_SCOPE_KIND_TO_MEMORY_TYPE = {
    "profile": "identity",
    "preference": "preference",
    "relation": "family",
    "episode": "other",
    "plan": "routine",
    "artifact": "other",
}

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fact_key(memory_type: str, content: str) -> str:
    payload = f"{memory_type}|{content}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:24]


def _preference_subject(content: str) -> str:
    raw = str(content or "").strip()
    raw = re.sub(r"^(?:用户|我)(?:最|平时|比较|很|挺|蛮|特别)?(?:不太|不|很不|特别不)?喜欢", "", raw)
    raw = re.sub(r"^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)", "", raw)
    raw = re.sub(r"^(?:听|吃|喝|看|用|玩|做)", "", raw)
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


def _scope_profile() -> str:
    return os.getenv("SCOPEMEM_PROFILE", "balanced").strip().replace("-", "_").lower() or "balanced"


def _scope_run_dir() -> Path:
    configured = os.getenv("SCOPEMEM_RUN_DIR", "").strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[1] / "runtime" / "scopemem"


def _strip_scope_speaker_prefix(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"^(?:User|Assistant|用户|助手)\s+said:\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^(?:User|Assistant|用户|助手)\s*(?:说|说道)[：:]\s*", "", value, flags=re.IGNORECASE)
    for prefix in ("User ", "Assistant ", "用户 ", "助手 "):
        if value.startswith(prefix):
            return value[len(prefix) :].strip()
    return value


class _ScopeMemEmbedderAdapter:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    def embed(self, text: str) -> List[float]:
        return self.embedding_service.embed_text(text or "")


class ChatRobotScopeMemLLM:
    """Local construction/reflection adapter for ScopeMem.

    ScopeMem's native default LLM client targets Ollama/OpenAI. ChatRobot already
    has a memory extractor and its own LLM service, so this adapter keeps memory
    construction available even when external construction calls fail.
    """

    def __init__(self, extractor: MemoryExtractor):
        self.extractor = extractor
        self.call_counts: Dict[str, int] = {}
        self.token_counts: Dict[str, Dict[str, int]] = {}

    def _count(self, stage: str) -> None:
        self.call_counts[stage] = self.call_counts.get(stage, 0) + 1

    def extract_session_memories(self, *, speaker_a, speaker_b, timestamp, session_key, chats):
        self._count("joint_session_extract")
        memories: List[Dict[str, Any]] = []
        for chat in chats or []:
            role = str(chat.get("role") or "").strip().lower()
            speaker = str(chat.get("speaker") or speaker_a or "User").strip() or "User"
            if role == "assistant" or speaker == speaker_b:
                continue
            text = str(chat.get("text") or chat.get("content") or "").strip()
            if not text:
                continue
            dia_id = str(chat.get("dia_id") or chat.get("id") or "").strip()
            evidence_line = f"{speaker} said: {text}"
            for item in self.extractor.extract(text, ""):
                content = str(item.get("content") or "").strip()
                memory_type = str(item.get("memory_type") or "other")
                metadata = dict(item.get("metadata") or {})
                memories.append(
                    {
                        "speaker": speaker,
                        "text": content,
                        "kind": _MEMORY_TYPE_TO_SCOPE_KIND.get(memory_type, "episode"),
                        "topic": memory_type,
                        "time_anchor": timestamp,
                        "dia_ids": [dia_id] if dia_id else [],
                        "confidence": float(metadata.get("confidence") or 0.85),
                        "evidence_turns": [evidence_line],
                        "evidence_line": evidence_line,
                        "dimension": "preference" if memory_type == "preference" else memory_type,
                        "intent_tags": [memory_type],
                    }
                )
        return memories

    def reflect(self, *, stage, speaker_a, speaker_b, source_memories):
        self._count(str(stage or "reflection"))
        # Deterministic safe default: keep reflection optional. ScopeMem still
        # builds episodic chunks and local contracts around extracted memories.
        return []

    def answer(self, *, question, speaker_1_memories, speaker_2_memories, context=None):
        self._count("answer")
        memories = list(speaker_1_memories or []) + list(speaker_2_memories or [])
        for memory in memories:
            text = _strip_scope_speaker_prefix(str(memory.get("memory") or memory.get("content") or ""))
            if text:
                return text
        return "N/A"

    def review(self, *, question, draft_answer, speaker_1_memories, speaker_2_memories):
        self._count("review")
        return draft_answer, "local_review_passthrough"


class ScopeMemMemoryService:
    """Compatibility adapter that exposes the previous memory service shape."""

    def __init__(self, user_id: str = "default") -> None:
        if ScopeMemConfig is None or ScopeMemory is None:
            detail = f": {_SCOPEMEM_IMPORT_ERROR}" if _SCOPEMEM_IMPORT_ERROR else ""
            raise RuntimeError(
                "native ScopeMem package is not importable"
                f"{detail}. Set HOST_SCOPEMEM_DIR/PYTHONPATH so memory/ScopeMem/src is importable."
            )
        self.default_user_id = str(user_id or "default")
        self.mode = "scopemem"
        self.extractor = MemoryExtractor()
        self.embedding = EmbeddingService()
        self.degraded = bool(self.embedding.degraded)
        self.reason = str(self.embedding.reason or "")
        self.last_error = ""
        self._recent_user_texts: Dict[str, List[str]] = {}
        self._lock = threading.RLock()
        embedding_status = self.embedding.health_check()
        if bool(embedding_status.get("degraded")) or not bool(embedding_status.get("ok")):
            reason = str(embedding_status.get("reason") or "embedding backend unavailable")
            raise RuntimeError(f"ScopeMem embedding backend is not healthy: {reason}")

        self.config = ScopeMemConfig.for_sample(
            "chatrobot",
            run_dir=_scope_run_dir(),
            profile=_scope_profile(),
            top_k=max(1, int(os.getenv("MEMORY_TOP_K", "5"))),
            collection_prefix="chatrobot_scopemem",
            embedding_provider="chatrobot_bge",
            embedding_model=str(getattr(self.embedding, "provider", "") or "chatrobot_bge"),
            embedding_dims=int(getattr(self.embedding, "vector_dim", 512) or 512),
            replace_similar_on_add=True,
            replace_similarity_threshold=float(os.getenv("SCOPEMEM_REPLACE_SIMILARITY", "0.95")),
        )
        self._scope = ScopeMemory(
            self.config,
            llm=ChatRobotScopeMemLLM(self.extractor),
            embedder=_ScopeMemEmbedderAdapter(self.embedding),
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

    def _dialogue_messages(self, user_id: str, user_text: str, assistant_text: str, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        timestamp = str(context.get("timestamp") or _now_iso())
        session_key = str(context.get("session_id") or user_id or "default")
        turn_id = str(context.get("turn_id") or hashlib.sha1(f"{user_id}|{timestamp}|{user_text}".encode("utf-8")).hexdigest()[:12])
        messages = [
            {
                "speaker": "User",
                "role": "user",
                "text": str(user_text or ""),
                "timestamp": timestamp,
                "session_key": session_key,
                "dia_id": f"{turn_id}_user",
                "user_id": user_id,
            }
        ]
        if str(assistant_text or "").strip():
            messages.append(
                {
                    "speaker": "Assistant",
                    "role": "assistant",
                    "text": str(assistant_text or ""),
                    "timestamp": timestamp,
                    "session_key": session_key,
                    "dia_id": f"{turn_id}_assistant",
                    "user_id": f"assistant_{user_id}",
                }
            )
        return messages

    def _all_records(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._uid(user_id) if user_id is not None else None
        repository = getattr(self._scope, "repository", None)
        if repository is not None and hasattr(repository, "list_memories"):
            if uid is None:
                return list(repository.list_memories())
            return list(repository.list_memories(user_id=uid))
        records = list(getattr(self._scope, "records", []) or [])
        if uid is None:
            return records
        return [record for record in records if str(record.get("user_id") or "") == uid]

    def _rewrite_records(self, records: List[Dict[str, Any]]) -> None:
        repository = getattr(self._scope, "repository", None)
        if repository is None:
            return
        store = getattr(repository, "store", None)
        index = getattr(repository, "index", None)
        if store is not None and hasattr(store, "replace_all"):
            store.replace_all(records)
        if index is not None:
            if hasattr(index, "reset"):
                index.reset()
            if records and hasattr(index, "upsert"):
                index.upsert(records)

    def _is_public_record(self, record: Dict[str, Any]) -> bool:
        metadata = dict(record.get("metadata") or {})
        if str(metadata.get("memory_source") or "") == "episodic_chunk":
            return False
        content = _strip_scope_speaker_prefix(str(record.get("memory") or record.get("content") or ""))
        return bool(content)

    def _convert_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(record.get("metadata") or {})
        content = _strip_scope_speaker_prefix(str(record.get("memory") or record.get("content") or ""))
        memory_type = str(
            metadata.get("memory_type")
            or _SCOPE_KIND_TO_MEMORY_TYPE.get(str(metadata.get("memory_kind") or ""), "")
            or metadata.get("memory_kind")
            or "other"
        )
        return {
            "id": str(record.get("id") or record.get("memory_id") or ""),
            "memory_id": str(record.get("memory_id") or record.get("id") or ""),
            "user_id": str(record.get("user_id") or self.default_user_id),
            "content": content,
            "memory_type": memory_type,
            "score": float(record.get("score") or 0.0),
            "metadata": metadata,
            "created_at": str(record.get("created_at") or ""),
            "updated_at": str(record.get("updated_at") or record.get("created_at") or ""),
            "importance": float(record.get("importance") or metadata.get("importance") or 0.0),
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

    def add_memory(self, text: str, metadata: Optional[Dict[str, Any]] = None, user_id: Optional[str] = None) -> Dict[str, Any]:
        uid = self._uid(user_id)
        content = str(text or "").strip()
        if not content:
            return {"ok": True, "backend": self.mode, "written": 0, "written_memories": [], "skipped": True}
        memory_type = str((metadata or {}).get("memory_type") or (metadata or {}).get("type") or "other")
        record = {
            "user_id": uid,
            "memory": content,
            "metadata": {
                **dict(metadata or {}),
                "memory_type": memory_type,
                "memory_kind": _MEMORY_TYPE_TO_SCOPE_KIND.get(memory_type, "episode"),
                "memory_topic": memory_type,
                "memory_source": (metadata or {}).get("memory_source") or "chatrobot_direct_add",
                "fact_key": (metadata or {}).get("fact_key") or _fact_key(memory_type, content),
            },
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
        }
        written = self.import_records([record])
        return {"ok": True, "backend": self.mode, "written": len(written), "written_memories": [self._convert_record(row) for row in written]}

    def import_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        repository = getattr(self._scope, "repository", None)
        if repository is None or not hasattr(repository, "add_memories"):
            return []
        with self._lock:
            return list(
                repository.add_memories(
                    records,
                    replace_similar=True,
                    similarity_threshold=float(os.getenv("SCOPEMEM_REPLACE_SIMILARITY", "0.95")),
                )
            )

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

        before_ids = {str(row.get("id") or "") for row in self._all_records(uid)}
        messages = self._dialogue_messages(uid, text, assistant_text, ctx)
        metadata = {
            "speaker_a": "User",
            "speaker_b": "Assistant",
            "source": "chatrobot_dialogue",
            "intent": str(ctx.get("intent") or ""),
            "timestamp": messages[0]["timestamp"],
        }
        try:
            self._scope.add(messages, user_id=uid, metadata=metadata, parallel=False)
            after = self._all_records(uid)
            written = [
                self._convert_record(row)
                for row in after
                if str(row.get("id") or "") not in before_ids and self._is_public_record(row)
            ]
            return {
                "ok": True,
                "backend": self.mode,
                "degraded": self.degraded,
                "extracted_memories": extractions,
                "written_memories": written,
                "written": len(written),
                "errors": [],
                "skipped": not bool(written),
            }
        except Exception as exc:
            self.last_error = str(exc)
            return {
                "ok": False,
                "backend": self.mode,
                "degraded": True,
                "extracted_memories": extractions,
                "written_memories": [],
                "written": 0,
                "errors": [{"error": str(exc)}],
                "skipped": True,
            }

    def search_memory(self, query: str, limit: int = 5, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = self._uid(user_id)
        q = str(query or "").strip()
        if not q:
            return []
        final_limit = max(1, int(limit or 5))
        search_limit = max(final_limit, min(50, final_limit * 3), 12)
        spec = classify_memory_query(q)
        search_query = spec.expanded_query or q
        result = self._scope.search(search_query, user_id=uid, top_k=search_limit)
        rows = result.get("results", []) if isinstance(result, dict) else []
        converted = [self._convert_record(row) for row in rows]
        filtered = [row for row in converted if memory_matches_query_spec(spec, row)]
        return self._mark_conflicts(filtered[:final_limit])

    def retrieve_memory(self, user_id: str, query: str, top_k: int = 5, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.search_memory(query, limit=max(1, int(limit or top_k or 5)), user_id=user_id)

    def list_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        rows = [row for row in self._all_records(self._uid(user_id)) if self._is_public_record(row)][: max(1, int(limit or 50))]
        return [self._convert_record(row) for row in rows]

    def get_all_memories(self, user_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        return self.list_memories(self._uid(user_id), limit=limit)

    def clear_memories(self, user_id: str) -> Dict[str, Any]:
        uid = self._uid(user_id)
        all_rows = self._all_records()
        deleted = len([row for row in all_rows if str(row.get("user_id") or "") == uid])
        remaining = [row for row in all_rows if str(row.get("user_id") or "") != uid]
        self._rewrite_records(remaining)
        self._recent_user_texts.pop(uid, None)
        return {"ok": True, "deleted": deleted}

    def clear_user_memories(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        return self.clear_memories(self._uid(user_id))

    def delete_memory(self, user_id: str, memory_id: str) -> Dict[str, Any]:
        uid = self._uid(user_id)
        all_rows = self._all_records()
        before = len(all_rows)
        remaining = [
            row
            for row in all_rows
            if not (str(row.get("user_id") or "") == uid and str(row.get("id") or "") == str(memory_id or ""))
        ]
        deleted = len(remaining) < before
        if deleted:
            self._rewrite_records(remaining)
        return {"ok": deleted, "memory_id": str(memory_id)}

    def get_recent_user_texts(self, user_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(self._uid(user_id), [])[-max(1, int(limit)) :]

    def health_check(self) -> Dict[str, Any]:
        stats = self._scope.stats() if hasattr(self._scope, "stats") else {}
        config = stats.get("config") if isinstance(stats, dict) else {}
        total = int((stats or {}).get("num_memories") or len(self._all_records()))
        return {
            "ok": True,
            "mode": self.mode,
            "backend": self.mode,
            "degraded": self.degraded,
            "reason": self.reason or self.last_error,
            "last_error": self.last_error or self.reason,
            "write_enabled": True,
            "retrieve_enabled": True,
            "profile": getattr(self.config, "profile", _scope_profile()),
            "features": {
                "store_episodic_chunks": bool(getattr(self.config, "store_episodic_chunks", True)),
                "enable_contract_injection": bool(getattr(self.config, "enable_contract_injection", True)),
                "enable_query_variants": bool(getattr(self.config, "enable_query_variants", True)),
                "enable_hybrid_rerank": bool(getattr(self.config, "enable_hybrid_rerank", True)),
                "replace_similar_on_add": bool(getattr(self.config, "replace_similar_on_add", True)),
            },
            "redis": {
                "connected": False,
                "index_exists": True,
                "index_name": getattr(self.config, "collection_name", "chatrobot_scopemem"),
                "memory_count": total,
                "distance_metric": "COSINE",
                "redis_url": "",
            },
            "embedding": self.embedding.health_check(),
            "scopemem": {
                "package_file": str(getattr(_scopemem_package, "__file__", "") or ""),
                "config": config,
                "llm_call_counts": dict((stats or {}).get("llm_call_counts") or {}),
                "llm_token_counts": dict((stats or {}).get("llm_token_counts") or {}),
            },
        }

    def close(self) -> None:
        if hasattr(self._scope, "close"):
            self._scope.close()
