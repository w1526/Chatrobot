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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

from .embedding_service import EmbeddingService
from .memory_extractor import MemoryExtractor, is_low_value_text, is_question_like_text, normalize_memory_text
from .query_classifier import classify_memory_query, memory_matches_query_spec

try:
    from llm_module.provider_config import get_scopemem_provider_config
except Exception:  # pragma: no cover - optional for legacy imports
    get_scopemem_provider_config = None  # type: ignore

try:  # Exposed at module level so tests can monkeypatch the native API.
    import scopemem as _scopemem_package
    from scopemem import ScopeMemConfig, ScopeMemory
    from scopemem.memory.prompts import ANSWER_PROMPT, REFLECTION_PROMPT, REVIEW_PROMPT, SESSION_EXTRACT_PROMPT
    from scopemem.memory.text import normalize_text as _scope_normalize_text
    from scopemem.memory.text import safe_json_loads as _scope_safe_json_loads
    _SCOPEMEM_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only if the native package is missing.
    _scopemem_package = None  # type: ignore
    ScopeMemConfig = None  # type: ignore
    ScopeMemory = None  # type: ignore
    ANSWER_PROMPT = ""  # type: ignore
    REFLECTION_PROMPT = ""  # type: ignore
    REVIEW_PROMPT = ""  # type: ignore
    SESSION_EXTRACT_PROMPT = ""  # type: ignore
    _scope_normalize_text = lambda value: str(value or "").strip()  # type: ignore
    _scope_safe_json_loads = lambda value: {}  # type: ignore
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
    return os.getenv("SCOPEMEM_PROFILE", "full").strip().replace("-", "_").lower() or "full"


def _scope_llm_model() -> str:
    if get_scopemem_provider_config is not None:
        return get_scopemem_provider_config().model
    return (
        os.getenv("SCOPEMEM_DASHSCOPE_MODEL")
        or os.getenv("SCOPEMEM_MODEL")
        or os.getenv("INTENT_LLM_MODEL")
        or "qwen-turbo"
    ).strip()


def _scope_llm_timeout() -> float:
    try:
        return max(3.0, float(os.getenv("SCOPEMEM_LLM_TIMEOUT", os.getenv("SCOPEMEM_TIMEOUT", "60"))))
    except ValueError:
        return 60.0


def _scope_llm_max_retries() -> int:
    try:
        return max(1, min(5, int(os.getenv("SCOPEMEM_LLM_MAX_RETRIES", "2"))))
    except ValueError:
        return 2


def _scope_llm_max_tokens() -> int:
    try:
        return max(128, min(8192, int(os.getenv("SCOPEMEM_LLM_MAX_TOKENS", "2048"))))
    except ValueError:
        return 2048


def _scope_llm_base_url() -> str:
    if get_scopemem_provider_config is not None:
        return get_scopemem_provider_config().base_url
    return os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip().rstrip("/")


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
    """OpenAI-compatible construction/reflection/answer adapter for ScopeMem."""

    def __init__(self, extractor: MemoryExtractor, *, require_remote: bool = True):
        self.extractor = extractor
        self.provider = get_scopemem_provider_config() if get_scopemem_provider_config is not None else None
        self.provider_name = str(getattr(self.provider, "backend", "dashscope") or "dashscope")
        self.api_key_name = str(getattr(self.provider, "api_key_name", "DASHSCOPE_API_KEY") or "DASHSCOPE_API_KEY")
        self.api_key = str(getattr(self.provider, "api_key", "") or os.getenv("DASHSCOPE_API_KEY", "")).strip()
        if require_remote and not self.api_key:
            raise RuntimeError(f"{self.api_key_name} is required for full ScopeMem construction/reflection/answer")
        self.base_url = _scope_llm_base_url()
        self.model = _scope_llm_model()
        self.timeout = _scope_llm_timeout()
        self.max_retries = _scope_llm_max_retries()
        self.max_tokens = _scope_llm_max_tokens()
        self.call_counts: Dict[str, int] = {}
        self.token_counts: Dict[str, Dict[str, int]] = {}
        self.last_error = ""

    def _count(self, stage: str) -> None:
        self.call_counts[stage] = self.call_counts.get(stage, 0) + 1

    def _add_usage(self, stage: str, usage: Dict[str, Any]) -> None:
        counts = self.token_counts.setdefault(stage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        for key in counts:
            counts[key] += int(usage.get(key, 0) or 0)

    def _chat_json(self, stage: str, messages: List[Dict[str, str]], *, timeout: Optional[float] = None) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(f"{self.api_key_name} is required for ScopeMem LLM calls")
        if self.provider is not None:
            payload = self.provider.build_payload(
                messages=messages,
                stream=False,
                temperature=0,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            headers = self.provider.headers()
            chat_url = self.provider.chat_url
        else:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
            headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
            chat_url = f"{self.base_url}/chat/completions"
        last_error = ""
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    chat_url,
                    headers=headers,
                    json=payload,
                    timeout=timeout or self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                choices = data.get("choices") or []
                content = ""
                if choices:
                    content = str(((choices[0] or {}).get("message") or {}).get("content") or "").strip()
                parsed = _scope_safe_json_loads(content)
                if not isinstance(parsed, dict):
                    raise RuntimeError(f"DashScope ScopeMem {stage} returned non-object JSON")
                self._count(stage)
                self._add_usage(stage, dict(data.get("usage") or {}))
                self.last_error = ""
                return parsed
            except Exception as exc:
                last_error = str(exc)
                self.last_error = last_error
                if attempt + 1 < self.max_retries:
                    time.sleep(0.2 * (attempt + 1))
        raise RuntimeError(f"{self.provider_name} ScopeMem {stage} failed: {last_error}")

    def extract_session_memories(self, *, speaker_a, speaker_b, timestamp, session_key, chats):
        lines = []
        for chat in chats or []:
            speaker = _scope_normalize_text(chat.get("speaker"))
            text = _scope_normalize_text(chat.get("text") or chat.get("content"))
            dia_id = _scope_normalize_text(chat.get("dia_id"))
            if not text:
                continue
            lines.append({"speaker": speaker, "text": text, "dia_id": dia_id})
        payload = {
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "timestamp": timestamp,
            "session_key": session_key,
            "conversation_lines": lines,
        }
        response = self._chat_json(
            "joint_session_extract",
            [
                {"role": "system", "content": SESSION_EXTRACT_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        memories = response.get("memories", [])
        return memories if isinstance(memories, list) else []

    def reflect(self, *, stage, speaker_a, speaker_b, source_memories):
        if not source_memories:
            return []
        stage_name = str(stage or "reflection")
        payload = {
            "stage": stage_name,
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "source_memories": source_memories,
        }
        response = self._chat_json(
            stage_name,
            [
                {"role": "system", "content": REFLECTION_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        memories = response.get("memories", [])
        return memories if isinstance(memories, list) else []

    def answer(self, *, question, speaker_1_memories, speaker_2_memories, context=None):
        prompt = ANSWER_PROMPT.replace("{{ speaker_1 }}", "Speaker 1")
        prompt = prompt.replace("{{ speaker_2 }}", "Speaker 2")
        prompt = prompt.replace("{{ speaker_1_memories }}", json.dumps(speaker_1_memories, ensure_ascii=False, indent=2))
        prompt = prompt.replace("{{ speaker_2_memories }}", json.dumps(speaker_2_memories, ensure_ascii=False, indent=2))
        prompt = prompt.replace("{{ question }}", str(question or ""))
        response = self._chat_json("answer", [{"role": "system", "content": prompt}])
        answer = _scope_normalize_text(response.get("answer"))
        return answer or "N/A"

    def review(self, *, question, draft_answer, speaker_1_memories, speaker_2_memories):
        memories = list(speaker_1_memories or []) + list(speaker_2_memories or [])
        prompt = REVIEW_PROMPT.replace("{{ question }}", str(question or ""))
        prompt = prompt.replace("{{ draft_answer }}", str(draft_answer or ""))
        prompt = prompt.replace("{{ memories }}", json.dumps(memories, ensure_ascii=False, indent=2))
        response = self._chat_json("review", [{"role": "system", "content": prompt}])
        answer = _scope_normalize_text(response.get("answer")) or str(draft_answer or "")
        reason = _scope_normalize_text(response.get("reason")) or "reviewed"
        return answer, reason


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
        self.llm = ChatRobotScopeMemLLM(
            self.extractor,
            require_remote=str(getattr(self.config, "profile", _scope_profile()) or "").replace("-", "_").lower() == "full",
        )
        self._scope = ScopeMemory(
            self.config,
            llm=self.llm,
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

    def answer_memory_query(self, user_id: str, question: str) -> Dict[str, Any]:
        uid = self._uid(user_id)
        q = str(question or "").strip()
        if not q:
            return {"ok": True, "backend": self.mode, "response": "N/A", "speaker_1_memories": [], "speaker_2_memories": [], "retrieval_debug": {}}
        try:
            result = self._scope.answer(q, speaker_1_user_id=uid, speaker_2_user_id=f"assistant_{uid}")
        except Exception as exc:
            self.last_error = str(exc)
            return {
                "ok": False,
                "backend": self.mode,
                "response": "N/A",
                "error": str(exc),
                "speaker_1_memories": [],
                "speaker_2_memories": [],
                "retrieval_debug": {},
                "llm_call_counts": dict(getattr(self.llm, "call_counts", {}) or {}),
                "llm_token_counts": dict(getattr(self.llm, "token_counts", {}) or {}),
            }
        speaker_1 = [self._convert_record(row) for row in list(result.get("speaker_1_memories") or [])]
        speaker_2 = [self._convert_record(row) for row in list(result.get("speaker_2_memories") or [])]
        return {
            "ok": True,
            "backend": self.mode,
            "response": str(result.get("response") or "N/A").strip() or "N/A",
            "speaker_1_memories": speaker_1,
            "speaker_2_memories": speaker_2,
            "retrieval_debug": dict(result.get("retrieval_debug") or {}),
            "llm_call_counts": dict(result.get("llm_call_counts") or getattr(self.llm, "call_counts", {}) or {}),
            "llm_token_counts": dict(result.get("llm_token_counts") or getattr(self.llm, "token_counts", {}) or {}),
            "raw": result,
        }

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
                "enable_search_ready_reflection": bool(getattr(self.config, "enable_search_ready_reflection", False)),
                "enable_answer_contract_reflection": bool(getattr(self.config, "enable_answer_contract_reflection", False)),
                "enable_contradiction_guard_reflection": bool(getattr(self.config, "enable_contradiction_guard_reflection", False)),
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
                "llm_adapter": {
                    "provider": getattr(self.llm, "provider_name", "dashscope"),
                    "model": getattr(self.llm, "model", ""),
                    "base_url": getattr(self.llm, "base_url", ""),
                    "last_error": getattr(self.llm, "last_error", "") or self.last_error,
                    "api_key_configured": bool(getattr(self.llm, "api_key", "")),
                },
            },
        }

    def close(self) -> None:
        if hasattr(self._scope, "close"):
            self._scope.close()
