from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SCOPEMEM_PROFILE", "balanced")


from memory.memory_extractor import MemoryExtractor  # noqa: E402
from memory.mem0_memory import Mem0MemoryService  # noqa: E402
from memory.memory_manager import MemoryManager  # noqa: E402
from cognitive_module.intent_contract import DashScopeStructuredIntentSlots, validate_intent_payload  # noqa: E402
from cognitive_module.main import (  # noqa: E402
    FallbackMemoryService,
    app,
    chat_graph,
    resolve_person_id,
    _detect_utterance_type,
    clear_audio_session,
    merge_incremental_transcript,
)
from cognitive_module.orchestration import chat_graph as chat_graph_module  # noqa: E402
from cognitive_module.api.routes import api_memory_health  # noqa: E402
from tools.units import UnitsAnomalyDetector  # noqa: E402


class FakeEmbeddingService:
    def __init__(self, *args, **kwargs):
        self.vector_dim = 4
        self.provider = "fake"
        self.ok = True
        self.degraded = False
        self.reason = ""

    def embed_text(self, text: str):
        text = str(text or "")
        base = float(len(text) % 10) / 10.0
        return [base, base + 0.1, base + 0.2, base + 0.3]

    def health_check(self):
        return {
            "ok": True,
            "provider": self.provider,
            "vector_dim": self.vector_dim,
            "degraded": self.degraded,
            "reason": self.reason,
        }


class FakeRedisVectorStore:
    def __init__(self, redis_url: str, index_name: str, vector_dim: int, distance_metric: str = "COSINE"):
        self.redis_url = redis_url
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.distance_metric = distance_metric
        self.error = ""
        self._records = {}

    def connect(self):
        return True

    def ensure_index(self):
        return True

    def upsert_memory(self, memory_record):
        self._records[str(memory_record["id"])] = dict(memory_record)
        return dict(memory_record)

    def search(self, query_embedding, user_id, top_k=5, min_score=0.3):
        items = [v for v in self._records.values() if str(v.get("user_id")) == str(user_id)]
        return [
            {
                "id": item["id"],
                "content": item["content"],
                "memory_type": item["memory_type"],
                "score": 0.95,
                "metadata": dict(item.get("metadata") or {}),
                "created_at": item.get("created_at", ""),
                "updated_at": item.get("updated_at", ""),
            }
            for item in items[:top_k]
        ]

    def list_user_memories(self, user_id, limit=50):
        items = [v for v in self._records.values() if str(v.get("user_id")) == str(user_id)]
        return items[:limit]

    def delete_memory(self, user_id, memory_id):
        if str(memory_id) in self._records:
            del self._records[str(memory_id)]
            return True
        return False

    def clear_user_memories(self, user_id):
        ids = [k for k, v in self._records.items() if str(v.get("user_id")) == str(user_id)]
        for key in ids:
            self._records.pop(key, None)
        return {"ok": True, "deleted": len(ids)}

    def listall(self):
        return list(self._records.values())

    def health_check(self):
        return {
            "ok": True,
            "redis_connected": True,
            "index_exists": True,
            "index_name": self.index_name,
            "memory_count": len(self._records),
            "distance_metric": self.distance_metric,
            "vector_dim": self.vector_dim,
            "error": "",
        }


class FakeMemoryBackend:
    def __init__(self):
        self.records = {}
        self.extractor = MemoryExtractor()

    def _bucket(self, user_id):
        return self.records.setdefault(str(user_id), [])

    def write_memory(self, user_id, user_text, assistant_text, context=None):
        bucket = self._bucket(user_id)
        extractions = self.extractor.extract(user_text, assistant_text)
        if not extractions:
            return {
                "ok": True,
                "backend": "mem0",
                "degraded": False,
                "extracted_memories": [],
                "written_memories": [],
                "written": 0,
                "errors": [],
            }
        by_fact = {str((row.get("metadata") or {}).get("fact_key") or row.get("fact_key") or ""): row for row in bucket}
        items = []
        for item in extractions:
            metadata = dict(item.get("metadata") or {})
            fact_key = str(metadata.get("fact_key") or "")
            record = {
                "id": fact_key or f"{len(bucket) + len(items) + 1}",
                "user_id": str(user_id),
                "content": item["content"],
                "memory_type": item["memory_type"],
                "importance": item.get("importance", 0.0),
                "metadata": metadata,
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-01T00:00:00+00:00",
                "fact_key": fact_key,
            }
            by_fact[fact_key] = record
            items.append(record)
        self.records[str(user_id)] = list(by_fact.values())
        return {
            "ok": True,
            "backend": "mem0",
            "degraded": False,
            "extracted_memories": extractions,
            "written_memories": items,
            "written": len(items),
            "errors": [],
        }

    def retrieve_memory(self, user_id, query, top_k=5, limit=None):
        bucket = list(self.records.get(str(user_id), []))
        q = str(query or "")
        if not bucket:
            return []
        if "喜欢" in q or "偏好" in q or "音乐" in q:
            bucket = [row for row in bucket if row.get("memory_type") in {"preference", "profile", "family", "health", "routine"}]
        return [
            {
                "id": row["id"],
                "content": row["content"],
                "memory_type": row["memory_type"],
                "score": 0.95,
                "metadata": dict(row.get("metadata") or {}),
                "created_at": row.get("created_at", ""),
                "updated_at": row.get("updated_at", ""),
            }
            for row in bucket[: max(1, top_k)]
        ]

    def answer_memory_query(self, user_id, question):
        hits = self.retrieve_memory(user_id, question, top_k=5)
        if not hits:
            return {"ok": True, "response": "N/A", "speaker_1_memories": [], "speaker_2_memories": [], "retrieval_debug": {}}
        return {
            "ok": True,
            "response": "ScopeMem直接回答：用户喜欢散步、听音乐和水果。",
            "speaker_1_memories": [{"content": item["content"], "metadata": dict(item.get("metadata") or {})} for item in hits],
            "speaker_2_memories": [],
            "retrieval_debug": {"strategy": "fake_scope_answer"},
            "llm_call_counts": {"answer": 1},
            "llm_token_counts": {},
        }

    def list_memories(self, user_id, limit=50):
        return list(self.records.get(str(user_id), []))[:limit]

    def delete_memory(self, user_id, memory_id):
        bucket = self.records.get(str(user_id), [])
        before = len(bucket)
        self.records[str(user_id)] = [row for row in bucket if str(row.get("id")) != str(memory_id)]
        return {"ok": len(self.records[str(user_id)]) < before, "memory_id": str(memory_id)}

    def clear_memories(self, user_id):
        deleted = len(self.records.get(str(user_id), []))
        self.records[str(user_id)] = []
        return {"ok": True, "deleted": deleted}

    def health_check(self):
        total = sum(len(v) for v in self.records.values())
        return {
            "ok": True,
            "mode": "mem0",
            "degraded": False,
            "reason": "",
            "last_error": "",
            "user_id_strategy": "single_user_mode",
            "write_enabled": True,
            "retrieve_enabled": True,
            "redis": {"connected": True, "index_exists": True, "index_name": "chatrobot_memories", "memory_count": total},
            "embedding": {"provider": "fake", "vector_dim": 4, "ok": True, "degraded": False, "reason": ""},
        }

    def get_recent_user_texts(self, user_id, limit=12):
        return [row.get("content", "") for row in self.records.get(str(user_id), [])][-limit:]


class FakeActionExecutor:
    def execute(self, state):
        return {"action_type": "normal_action", "result": "已准备推荐。", "severity": "low"}


class FakeScopeMemService:
    def __init__(self, user_id: str = "default"):
        self.default_user_id = user_id
        self.available = True
        self.records = {}

    def _bucket(self, user_id):
        return self.records.setdefault(str(user_id), [])

    def add_memory(self, text, metadata=None, user_id=None):
        uid = str(user_id or "default")
        record = {
            "id": f"mem-{len(self._bucket(uid)) + 1}",
            "user_id": uid,
            "content": str(text),
            "memory_type": str((metadata or {}).get("memory_type") or "other"),
            "metadata": dict(metadata or {}),
        }
        self._bucket(uid).append(record)
        return {"ok": True, "written_memories": [record], "written": 1}

    def write_memory(self, user_id, user_text, assistant_text="", context=None):
        uid = str(user_id)
        records = []
        if "喜欢听川剧" in user_text:
            records.append(
                {
                    "id": f"mem-{len(self._bucket(uid)) + 1}",
                    "user_id": uid,
                    "content": "用户喜欢听川剧",
                    "memory_type": "preference",
                    "metadata": {"memory_type": "preference", "source": "scopemem"},
                }
            )
        if "住在上海" in user_text:
            records.append(
                {
                    "id": f"mem-{len(self._bucket(uid)) + len(records) + 1}",
                    "user_id": uid,
                    "content": "用户现在住在上海",
                    "memory_type": "place",
                    "metadata": {"memory_type": "place", "source": "scopemem"},
                }
            )
        self._bucket(uid).extend(records)
        return {"ok": True, "written_memories": records, "written": len(records), "backend": "scopemem"}

    def retrieve_memory(self, user_id, query, top_k=5, limit=None):
        bucket = list(self.records.get(str(user_id), []))
        return bucket[: max(1, int(limit or top_k or 5))]

    def list_memories(self, user_id, limit=100):
        return list(self.records.get(str(user_id), []))[:limit]

    def delete_memory(self, user_id, memory_id):
        uid = str(user_id)
        before = len(self.records.get(uid, []))
        self.records[uid] = [row for row in self.records.get(uid, []) if str(row.get("id")) != str(memory_id)]
        return {"ok": len(self.records.get(uid, [])) < before}

    def health_check(self):
        return {
            "ok": True,
            "mode": "scopemem",
            "degraded": False,
            "redis": {"connected": False, "memory_count": sum(len(v) for v in self.records.values())},
            "embedding": {"provider": "fake-scopemem", "ok": True},
        }


@pytest.fixture()
def patched_chat_graph(monkeypatch):
    fake_mem = FakeMemoryBackend()
    monkeypatch.setattr(chat_graph, "_dashscope_intent_slots", DashScopeStructuredIntentSlots(enable_remote=False))
    monkeypatch.setattr(chat_graph, "_mem0", fake_mem)
    monkeypatch.setattr(chat_graph, "_memory_backend_mode", "mem0")
    monkeypatch.setattr(chat_graph, "_memory_backend_degraded", False)
    monkeypatch.setattr(chat_graph, "_memory_backend_reason", "")
    monkeypatch.setattr(chat_graph, "_action_executor", FakeActionExecutor())
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("好的，我已经处理好了。", "fake"))
    monkeypatch.setattr("cognitive_module.main.iter_llm_stream_token_text", lambda prompt: iter(()))
    monkeypatch.setattr("cognitive_module.main.should_search", lambda text: False)
    chat_graph._pending_clarifications.clear()
    chat_graph._session_turns.clear()
    chat_graph._session_memory.clear()
    if not hasattr(chat_graph, "_session_working_context"):
        chat_graph._session_working_context = {}
    chat_graph._session_working_context.clear()
    return fake_mem


def test_memory_extractor_rules():
    extractor = MemoryExtractor()
    items = extractor.extract("我叫王灿，我喜欢听川剧。我有高血压，每天早上八点吃降压药。", "")
    contents = {item["content"] for item in items}
    assert "用户姓名是王灿" in contents
    assert "用户喜欢听川剧" in contents
    assert "用户有高血压" in contents
    assert "用户每天早上八点吃降压药" in contents
    assert extractor.extract("上海天气怎么样？", "") == []
    multi = extractor.extract("我现在住在上海，平时喜欢散散步，听听音乐", "")
    assert any(item["content"] == "用户现在住在上海" for item in multi)
    assert any(item["content"] == "用户喜欢散步" for item in multi)
    assert any(item["content"] == "用户喜欢听音乐" for item in multi)
    assert all(item["content"] != "用户平时喜欢散散步" for item in multi)
    assert extractor.extract("给我放一首舒缓的音乐", "") == []
    assert extractor.extract("我比较喜欢舒缓的音乐吧", "")[0]["content"] == "用户比较喜欢舒缓的音乐"
    assert extractor.extract("你知道我喜欢什么吗", "") == []
    assert extractor.extract("我喜欢什么？", "") == []
    assert extractor.extract("根据我记住的信息，你喜欢听音乐", "") == []
    family_routine = extractor.extract("请你记住，我每天早上8点都要送我妹妹上学，每天下午五点都要接她放学，我妹妹现在上小学", "")
    assert any(item["memory_type"] == "routine" and "送妹妹上学" in item["content"] for item in family_routine)
    assert any(item["memory_type"] == "routine" and "接妹妹放学" in item["content"] for item in family_routine)


def test_memory_extractor_uses_llm_candidates_then_rules_filter_and_dedupe():
    def fake_llm(prompt):
        assert "Mem0 风格" in prompt
        return (
            '{"memories":['
            '{"content":"用户每周三上午去社区医院复查","memory_type":"routine","importance":0.83,"confidence":0.9,"reason":"stable_routine"},'
            '{"content":"用户喜欢篮球","memory_type":"preference","importance":0.8,"confidence":0.9,"reason":"hallucinated"},'
            '{"content":"用户喜欢听川剧和篮球","memory_type":"preference","importance":0.8,"confidence":0.9,"reason":"partially_hallucinated"},'
            '{"content":"用户想知道明天天气","memory_type":"other","importance":0.4,"confidence":0.95,"reason":"request"}'
            ']}',
            "fake",
        )

    extractor = MemoryExtractor(llm_call=fake_llm, enable_llm=True)
    items = extractor.extract("我每周三上午去社区医院复查，也喜欢听川剧", "好的")
    contents = {item["content"] for item in items}
    assert "用户每周三上午去社区医院复查" in contents
    assert "用户喜欢听川剧" in contents
    assert "用户喜欢篮球" not in contents
    assert "用户喜欢听川剧和篮球" not in contents
    assert "用户想知道明天天气" not in contents
    llm_item = next(item for item in items if item["content"] == "用户每周三上午去社区医院复查")
    assert llm_item["metadata"]["source"] == "llm_extractor"


def test_memory_extractor_llm_duplicate_does_not_double_write_rule_memory():
    def fake_llm(prompt):
        return (
            '{"memories":[{"content":"用户喜欢听川剧","memory_type":"preference","importance":0.82,"confidence":0.9}]}',
            "fake",
        )

    extractor = MemoryExtractor(llm_call=fake_llm, enable_llm=True)
    items = extractor.extract("我喜欢听川剧", "")
    assert [item["content"] for item in items].count("用户喜欢听川剧") == 1


def test_mem0_memory_service_write_search_and_clear(monkeypatch):
    from memory import mem0_memory as module

    monkeypatch.setattr(module, "EmbeddingService", FakeEmbeddingService)
    monkeypatch.setattr(module, "RedisVectorStore", FakeRedisVectorStore)

    service = Mem0MemoryService()
    out = service.write_memory("wangca", "我喜欢听川剧", "好的，我记住了。")
    assert out["ok"] is True
    assert out["backend"] == "mem0"
    assert out["written"] == 1
    assert out["written_memories"][0]["metadata"]["source"] == "user_input"
    assert out["written_memories"][0]["metadata"]["created_from"] == "original_user_text"

    again = service.write_memory("wangca", "我喜欢听川剧", "我还记得。")
    assert again["ok"] is True

    memories = service.list_memories("wangca")
    assert len(memories) == 1
    assert memories[0]["content"] == "用户喜欢听川剧"

    hits = service.retrieve_memory("wangca", "我喜欢什么")
    assert hits
    assert hits[0]["content"] == "用户喜欢听川剧"

    blocked = service.write_memory("wangca", "你知道我喜欢什么吗", "我查一下")
    assert blocked["written"] == 0
    assert blocked["reason"] == "question_not_write"
    assert len(service.list_memories("wangca")) == 1

    deleted = service.delete_memory("wangca", memories[0]["id"])
    assert deleted["ok"] is True
    assert service.list_memories("wangca") == []

    cleared = service.clear_memories("wangca")
    assert cleared["ok"] is True


def test_embedding_service_requires_existing_local_model(tmp_path):
    from memory.embedding_service import EmbeddingService

    missing_model = tmp_path / "missing-bge-model"

    with pytest.raises(RuntimeError, match="local model path missing"):
        EmbeddingService(provider="local_bge", model_path=str(missing_model), vector_dim=512)


def test_memory_manager_uses_scopemem_compatible_service(monkeypatch):
    monkeypatch.setattr("memory.memory_manager.ScopeMemMemoryService", FakeScopeMemService)
    manager = MemoryManager()

    written = manager.add_from_dialogue("scope-user", "我喜欢听川剧，也住在上海", "好的，我记住了。")
    assert len(written) == 2
    assert {item.content for item in written} == {"用户喜欢听川剧", "用户现在住在上海"}

    hits = manager.retrieve_memory("scope-user", "我喜欢什么", top_k=5)
    assert hits
    assert hits[0].content in {"用户喜欢听川剧", "用户现在住在上海"}

    context = manager.build_memory_context("scope-user", "住在哪里", top_k=5)
    assert "用户现在住在上海" in context

    health = manager.status()
    assert health["mode"] == "scopemem"
    assert health["available"] is True


def test_fallback_memory_service_health_and_list():
    svc = FallbackMemoryService()
    svc.write_memory("wangca", "我喜欢听川剧", "好的")
    health = svc.health_check()
    assert health["mode"] == "fallback_in_memory"
    assert health["degraded"] is True
    items = svc.retrieve_memory("wangca", "喜欢", top_k=5)
    assert items
    assert items[0]["content"] == "用户喜欢听川剧"
    assert svc.clear_memories("wangca")["deleted"] >= 1


def test_memory_update_with_time_does_not_trigger_reminder_tool(patched_chat_graph):
    text = "请你记住，我每天早上8点都要送我妹妹上学，每天下午五点都要接她放学，我妹妹现在上小学"
    state = {"intent": "memory_update", "memory_candidate": True, "user_text": text}
    assert chat_graph._should_use_external_tool(text, state) is False
    assert chat_graph._build_tool_hint(text, state) == ""


@pytest.mark.parametrize(
    ("text", "pending_state", "expected"),
    [
        ("你好", None, {"intent": "greeting", "utterance_type": "greeting"}),
        ("你好，今天天气如何", None, {"intent": "weather_query", "utterance_type": "request", "slots": {"date": "today"}, "missing_slots": ["city"]}),
        ("今天天气怎么样", None, {"intent": "weather_query", "slots": {"date": "today"}, "missing_slots": ["city"]}),
        (
            "上海",
            {
                "active": True,
                "intent": "weather_query",
                "missing_slots": ["city"],
                "filled_slots": {"date": "today"},
                "question": "你想查询哪个城市的天气？",
            },
            {"intent": "weather_query", "utterance_type": "answer", "slots": {"city": "上海", "date": "today"}},
        ),
        ("上海天气怎么样", None, {"intent": "weather_query", "slots": {"city": "上海"}, "should_write_memory": False}),
        ("你跟我说的是哪个地方的天气啊？", None, {"intent": "chat", "utterance_type": "request", "should_execute_action": False}),
        ("明儿会不会下雨", None, {"intent": "weather_query", "slots": {"date": "tomorrow"}, "missing_slots": ["city"]}),
        ("我住在上海", None, {"intent": "self_disclosure", "utterance_type": "statement", "should_execute_action": False, "should_write_memory": True, "intent_strength": "soft"}),
        ("我比较喜欢舒缓的音乐", None, {"intent": "preference_share", "utterance_type": "statement", "should_execute_action": False, "should_write_memory": True, "intent_strength": "soft"}),
        ("给我放一首舒缓的音乐", None, {"intent": "content_request", "utterance_type": "request", "slots": {"content_type": "music", "mood": "舒缓"}, "should_write_memory": False}),
        ("你好，给我放一首舒缓的音乐", None, {"intent": "content_request", "utterance_type": "request", "slots": {"content_type": "music", "mood": "舒缓"}, "should_write_memory": False}),
        ("提醒哈我吃药", None, {"intent": "reminder_create", "slots": {"reminder_content": "吃药"}, "missing_slots": ["time"]}),
        ("您好，提醒我吃药", None, {"intent": "reminder_create", "utterance_type": "request", "slots": {"reminder_content": "吃药"}, "missing_slots": ["time"]}),
        ("我脑壳有点昏", None, {"intent": "health_state_share", "utterance_type": "statement", "slots": {"symptom": "头晕"}, "should_execute_action": False, "intent_strength": "soft"}),
        ("我头晕怎么办", None, {"intent": "health_consult", "utterance_type": "request", "slots": {"symptom": "头晕"}, "should_execute_action": True}),
        ("你知道我喜欢什么吗", None, {"intent": "memory_query", "slots": {"query_type": "preference"}, "should_execute_action": False}),
        ("算了", None, {"intent": "cancel", "utterance_type": "cancel"}),
        ("摆个故事给我听", None, {"intent": "content_request", "slots": {"content_type": "story"}, "should_write_memory": False}),
    ],
)
def test_fixed_intent_contract_examples(text, pending_state, expected):
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract(text, pending_state=pending_state)
    assert result.intent == expected["intent"]
    if "utterance_type" in expected:
        assert result.utterance_type == expected["utterance_type"]
    for key, value in expected.get("slots", {}).items():
        assert result.slots.get(key) == value
    if expected["intent"] == "content_request" and expected.get("slots", {}).get("content_type") == "story":
        assert "mood" not in result.slots
    if "missing_slots" in expected:
        assert result.missing_slots == expected["missing_slots"]
        assert result.requires_clarification is bool(expected["missing_slots"])
    if "should_execute_action" in expected:
        assert result.should_execute_action is expected["should_execute_action"]
    if "should_write_memory" in expected:
        assert result.should_write_memory is expected["should_write_memory"]
    if "intent_strength" in expected:
        assert result.intent_strength == expected["intent_strength"]


@pytest.mark.parametrize(
    "text",
    [
        "你刚才说让我什么时候提醒？",
        "你说要提醒我做什么事情？",
        "你问我想听什么内容是什么意思？",
        "你刚才说放什么音乐？",
        "你问我哪里不舒服是什么意思？",
        "你说我有什么症状？",
    ],
)
def test_action_meta_questions_do_not_trigger_tools_or_memory(text):
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract(text)
    assert result.intent == "chat"
    assert result.should_execute_action is False
    assert result.should_write_memory is False
    assert result.missing_slots == []
    assert result.slots == {}


def test_intent_uses_short_term_context_for_followup_weather():
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract(
        "那明天呢？",
        dialog_context=[
            "用户: 成都天气怎么样？",
            "助手: 成都今天多云，适合短时间出门。",
        ],
    )
    assert result.intent == "weather_query"
    assert result.should_execute_action is True
    assert result.slots["city"] == "成都"
    assert result.slots["date"] == "tomorrow"
    assert result.schema_validation["used_dialog_context"] is True


def test_model_payload_is_trusted_for_intent_and_slots():
    result = validate_intent_payload(
        "你跟我说的是哪个地方的天气啊？",
        {
            "intent": "weather_query",
            "confidence": 0.95,
            "utterance_type": "request",
            "slots": {"city": "哪个地方"},
        },
        source="dashscope",
    )
    assert result.intent == "weather_query"
    assert result.slots == {"city": "哪个地方"}
    assert result.should_execute_action is True
    assert result.schema_validation["model_trusted_for_intent_slots"] is True
    assert result.schema_validation["used_rule_fallback"] is False


def test_model_missing_required_slots_routes_to_clarification():
    result = validate_intent_payload(
        "今天天气怎么样",
        {
            "intent": "weather_query",
            "confidence": 0.92,
            "utterance_type": "request",
            "slots": {"date": "today"},
        },
        source="dashscope",
    )
    assert result.intent == "weather_query"
    assert result.slots == {"date": "today"}
    assert result.missing_slots == ["city"]
    assert result.route == "clarification"
    assert result.requires_clarification is True


def test_model_greeting_misclassification_is_rescued_for_compound_request():
    result = validate_intent_payload(
        "你好，今天天气如何",
        {
            "intent": "greeting",
            "confidence": 0.88,
            "utterance_type": "greeting",
            "slots": {},
        },
        source="dashscope",
    )
    assert result.intent == "weather_query"
    assert result.utterance_type == "request"
    assert result.slots == {"date": "today"}
    assert result.missing_slots == ["city"]
    assert result.requires_clarification is True
    assert result.schema_validation["greeting_prefix_rescue"] is True


def test_chat_graph_rescues_greeting_weather_misclassification(monkeypatch, patched_chat_graph):
    def fake_extract(text, raw_user_text="", pending_state=None, dialog_context=None):
        result = validate_intent_payload(
            raw_user_text or text,
            {
                "intent": "greeting",
                "confidence": 0.88,
                "utterance_type": "greeting",
                "slots": {},
            },
            pending_state=pending_state,
            source="dashscope",
        )
        result.intent = "greeting"
        result.utterance_type = "greeting"
        result.slots = {}
        result.missing_slots = []
        result.requires_clarification = False
        result.should_execute_action = False
        result.intent_strength = "soft"
        result.normalized_text = raw_user_text or text
        result.schema_validation["greeting_prefix_rescue"] = False
        return result

    monkeypatch.setattr(chat_graph._dashscope_intent_slots, "extract", fake_extract)
    result = chat_graph.run("greeting-weather-rescue", "你好，今天天气怎么样？")

    assert result["intent"] == "weather_query"
    assert result["missing_slots"] == ["city"]
    assert result["requires_clarification"] is True
    assert result["response"] == "你想查询哪个城市的天气？"
    assert result["schema_validation"]["compound_request_rescue"] is True
    assert result["schema_validation"]["compound_request_rescue_from"] == "greeting"


def test_offline_llm_fallback_does_not_use_fixed_listening_phrase():
    from llm_module.llm_client import _fallback_answer

    assert _fallback_answer("普通闲聊") != "我在听，你慢慢说。"


def test_incremental_asr_final_replaces_contained_partial():
    sid = "asr-merge-contained"
    clear_audio_session(sid)
    assert merge_incremental_transcript(sid, "你好，今天。", is_final=False) == "你好，今天。"
    assert merge_incremental_transcript(sid, "你好，今天天气怎么样？", is_final=True) == "你好，今天天气怎么样？"
    clear_audio_session(sid)


def test_incremental_asr_final_overrides_distinct_partial_for_business_flow():
    sid = "asr-merge-distinct"
    clear_audio_session(sid)
    assert merge_incremental_transcript(sid, "帮我查天气", is_final=False) == "帮我查天气"
    assert merge_incremental_transcript(sid, "明天去医院", is_final=True) == "明天去医院"
    clear_audio_session(sid)


def test_audio_chunk_partial_skips_qwen_asr(monkeypatch):
    def fail_asr(*args, **kwargs):
        raise AssertionError("partial chunk should not call Qwen3-ASR")

    monkeypatch.setattr("cognitive_module.main.run_asr_and_emotion_for_audio", fail_asr)
    client = TestClient(app)
    resp = client.post(
        "/api/chat/audio/chunk",
        data={"person_id": "partial-skip", "chunk_id": "0", "is_final": "false"},
        files={"file": ("chunk_0.webm", b"fake-audio-bytes", "audio/webm")},
    )
    data = resp.json()
    assert resp.status_code == 200
    assert data["type"] == "partial_transcript"
    assert data["user_text"] == ""
    assert data["asr_skipped"] is True
    assert any(item["node"] == "asr.partial_skipped" for item in data["node_timings"])


def test_units_node_produces_context_without_overriding_text_risk():
    state = chat_graph._init_run_state(
        "units-node-user",
        "你好",
        {"heart_rate": 142, "respiration": 33, "body_temp": 39.2},
    )
    state["risk_level"] = "low"
    original_detector = chat_graph._units_detector
    chat_graph._units_detector = UnitsAnomalyDetector(model_path="/tmp/not-found-units.pth")
    try:
        out = chat_graph._units_node(state)
    finally:
        chat_graph._units_detector = original_detector

    sensor_risk = out["sensor_risk_context"]["final_sensor_risk"]
    assert sensor_risk["risk_level"] == "high"
    assert out["risk_level"] == "low"
    assert out["units_result"]["anomaly_score"] >= 0


def test_pending_content_request_does_not_absorb_preference_statement():
    pending_state = {
        "active": True,
        "intent": "content_request",
        "missing_slots": ["content_type"],
        "filled_slots": {},
        "question": "你想听故事、新闻、音乐，还是其他内容？",
    }
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract("我比较喜欢舒缓的音乐", pending_state=pending_state)
    assert result.intent == "preference_share"
    assert result.utterance_type == "statement"
    assert result.should_write_memory is True
    assert result.should_execute_action is False


def test_name_statement_is_not_swallowed_by_greeting():
    result = _detect_utterance_type("你好，我是王大爷", "chat", {}, None)
    assert result["utterance_type"] == "statement"
    assert result["intent"] == "chat"
    assert result["should_write_memory"] is False
    assert result["memory_candidates"] == []


def test_statement_turn_routes_through_llm_then_memory_writer(patched_chat_graph):
    client = TestClient(app)
    resp = client.post(
        "/api/graph/diagnose",
        json={"person_id": "u1", "text": "我现在住在上海，平时喜欢散散步，听听音乐"},
    )
    data = resp.json()
    assert data["utterance_type"] == "statement"
    assert data["intent"] in {"self_disclosure", "preference_share", "memory_candidate"}
    assert data["should_write_memory"] is True
    assert data["should_execute_action"] is False
    assert "response_generator" in data["route"]
    assert any(item.get("node") == "memory_writer" for item in data.get("node_timings", []))
    assert any(item.get("node") == "memory_cleanup" for item in data.get("node_timings", []))
    assert "我已经处理好了" in data["final_response"]
    stored = patched_chat_graph.records.get("u1", [])
    assert any(item["content"] == "用户现在住在上海" for item in stored)
    assert any(item["content"] == "用户喜欢散步" for item in stored)
    assert any(item["content"] == "用户喜欢听音乐" for item in stored)


def test_pending_weather_clarification_accepts_answer_and_rejects_conflicting_request(patched_chat_graph):
    client = TestClient(app)
    person_id = resolve_person_id("u2")
    chat_graph._pending_clarifications[person_id] = {
        "active": True,
        "intent": "weather_query",
        "missing_slots": ["city"],
        "filled_slots": {"date": "today"},
        "question": "你想查询哪个城市的天气？",
        "turn_id": 1,
        "created_turn_id": 1,
        "last_turn_id": 1,
        "history": [],
    }
    first = client.post("/api/graph/diagnose", json={"person_id": "u2", "text": "上海"}).json()
    assert first["utterance_type"] == "answer"
    assert first["intent"] == "weather_query"
    assert first["slots"]["city"] == "上海"
    assert first["slots"]["date"] == "today"
    assert first["requires_clarification"] is False
    assert first["should_execute_action"] is True
    assert "tool_router" in first["route"]
    assert "mcp_content" in first["route"]
    assert "response_generator" in first["route"]

    chat_graph._pending_clarifications[person_id] = {
        "active": True,
        "intent": "weather_query",
        "missing_slots": ["city"],
        "filled_slots": {"date": "today"},
        "question": "你想查询哪个城市的天气？",
        "turn_id": 2,
        "created_turn_id": 2,
        "last_turn_id": 2,
        "history": [],
    }
    second = client.post("/api/graph/diagnose", json={"person_id": "u2", "text": "提醒我吃药"}).json()
    assert second["intent"] == "reminder_create"
    assert second["utterance_type"] == "request"
    assert second["slots"]["reminder_content"] == "吃药"
    assert second["requires_clarification"] is True
    assert "clarification" in second["route"] or any(
        item.get("node") == "clarification" for item in second.get("node_timings", [])
    )


def test_working_context_recovers_weather_followup_when_pending_is_missing(monkeypatch, patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("ctx-weather-working")
    chat_graph._pending_clarifications.pop(sid, None)
    chat_graph._session_working_context[sid] = {
        "active_task": {
            "intent": "weather_query",
            "missing_slots": ["city"],
            "filled_slots": {"date": "today"},
            "question": "你想查询哪个城市的天气？",
        },
        "recent_turns": [
            {"user": "今天天气怎么样", "assistant": "你想查询哪个城市的天气？", "intent": "weather_query"},
        ],
    }

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}今天多云，22到28度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)
    data = client.post("/api/graph/diagnose", json={"person_id": "ctx-weather-working", "text": "上海的"}).json()

    assert data["working_context_before"]["active_task"]["intent"] == "weather_query"
    assert data["intent"] == "weather_query"
    assert data["utterance_type"] == "answer"
    assert data["slots"]["city"] == "上海"
    assert data["slots"]["date"] == "today"
    assert data["should_execute_action"] is True
    assert data["requires_clarification"] is False
    assert data["working_context_after"].get("active_task") in ({}, None)


def test_working_context_records_clarification_then_recovers_followup(monkeypatch, patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("ctx-weather-real-turn")

    first = client.post("/api/graph/diagnose", json={"person_id": "ctx-weather-real-turn", "text": "今天天气怎么样"}).json()
    assert first["intent"] == "weather_query"
    assert first["requires_clarification"] is True
    assert first["working_context_after"]["active_task"]["intent"] == "weather_query"
    assert first["working_context_after"]["active_task"]["missing_slots"] == ["city"]

    chat_graph._pending_clarifications.pop(sid, None)

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}今天多云，22到28度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)
    second = client.post("/api/graph/diagnose", json={"person_id": "ctx-weather-real-turn", "text": "上海的"}).json()
    assert second["working_context_before"]["active_task"]["intent"] == "weather_query"
    assert second["intent"] == "weather_query"
    assert second["slots"]["city"] == "上海"
    assert second["should_execute_action"] is True


def test_text_stream_recovers_weather_followup_from_working_context(monkeypatch, patched_chat_graph):
    person_id = resolve_person_id("ctx-weather-stream")

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}今天多云，22到28度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)

    first_events = list(chat_graph.iter_stream_events(person_id, "今天天气怎么样"))
    first_done = [evt for evt in first_events if evt.get("type") == "done"][-1]
    assert first_done["intent"] == "weather_query"
    assert first_done["requires_clarification"] is True
    assert first_done["working_context_after"]["active_task"]["intent"] == "weather_query"

    second_events = list(chat_graph.iter_stream_events(person_id, "上海的。"))
    second_done = [evt for evt in second_events if evt.get("type") == "done"][-1]
    assert second_done["working_context_before"]["active_task"]["intent"] == "weather_query"
    assert second_done["intent"] == "weather_query"
    assert second_done["utterance_type"] == "answer"
    assert second_done["slots"]["city"] == "上海"
    assert second_done["should_execute_action"] is True
    assert second_done["response"] != "我在听，你慢慢说。"


def test_text_stream_route_recovers_weather_followup_from_working_context(monkeypatch, patched_chat_graph):
    client = TestClient(app)
    raw_person_id = "ctx-weather-stream-route"

    def stream_done(text: str) -> dict:
        resp = client.post("/api/chat/text/stream", json={"person_id": raw_person_id, "text": text})
        assert resp.status_code == 200
        events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        return [evt for evt in events if evt.get("type") == "done"][-1]

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}今天多云，22到28度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)

    first_done = stream_done("今天天气怎么样")
    assert first_done["intent"] == "weather_query"
    assert first_done["requires_clarification"] is True
    assert first_done["working_context_after"]["active_task"]["intent"] == "weather_query"

    chat_graph._pending_clarifications.pop(resolve_person_id(raw_person_id), None)

    second_done = stream_done("上海的。")
    assert second_done["person_id"] == resolve_person_id(raw_person_id)
    assert second_done["working_context_before"]["active_task"]["intent"] == "weather_query"
    assert second_done["intent"] == "weather_query"
    assert second_done["utterance_type"] == "answer"
    assert second_done["slots"]["city"] == "上海"
    assert second_done["should_execute_action"] is True
    assert second_done["response"] != "我在听，你慢慢说。"


def test_weather_followup_research_uses_resolved_weather_query(monkeypatch, patched_chat_graph):
    seen_queries = []

    def fake_tavily(query, person_id, user_text, max_results=None):
        seen_queries.append(query)
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "上海今天多云，17到27度。",
            "results": [
                {"title": "上海天气预报", "url": "https://example.com/weather", "content": "上海今天多云，17到27度。"},
            ],
        }

    monkeypatch.setattr(chat_graph_module, "tavily_search", fake_tavily)
    monkeypatch.setattr(chat_graph, "_llm_research_decision", lambda *args, **kwargs: {})

    state = {
        "session_id": "weather-followup-query",
        "user_text": "上海的。",
        "normalized_text": "查询上海今天的天气",
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "today"},
        "tool_query": "上海今天天气预报",
    }
    research = chat_graph._run_iterative_research(state, "上海今天天气预报")

    assert seen_queries
    assert seen_queries[0] == "上海今天天气预报"
    assert seen_queries[0] != "上海的。"
    assert research["payload"]["queries"][0] == "上海今天天气预报"


def test_tavily_weather_result_marks_city_intro_unanswerable(monkeypatch, patched_chat_graph):
    def fake_research(state, query):
        return {
            "payload": {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "queries": [query],
                "answer": "上海，简称沪，是中国直辖市和国际经济中心。",
                "results": [
                    {
                        "title": "上海市介绍",
                        "url": "https://example.com/shanghai",
                        "content": "上海位于中国华东地区，是长江三角洲中心城市。",
                    }
                ],
            },
            "answerability": {"can_answer": True, "answer": "上海，简称沪，是中国直辖市。", "missing_facts": []},
            "research_trace": [],
            "evidence_items": [],
            "resolved_facts": {},
            "missing_facts": [],
        }

    monkeypatch.setattr(chat_graph, "_run_iterative_research", fake_research)
    state = {
        "session_id": "weather-city-intro",
        "user_text": "上海的。",
        "normalized_text": "查询上海今天的天气",
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "today"},
        "tool_query": "上海今天天气预报",
        "react_trace": [],
    }

    out = chat_graph._tavily_search_node(state)

    assert out["tool_results"]["ok"] is False
    assert out["tool_results"]["error"] == "weather_result_not_relevant"
    assert out["answerability"]["can_answer"] is False


def test_weather_fallback_uses_reliable_tool_result_when_llm_stream_fails(patched_chat_graph):
    state = {
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "today"},
        "tool_results": {
            "ok": True,
            "provider": "tavily",
            "answer": "上海今天多云，17到27度。",
            "results": [{"title": "上海天气", "content": "上海今天多云，17到27度。"}],
        },
        "errors": [{"step": "response_generator.stream", "error": "403 access_denied"}],
    }

    response = chat_graph._fallback_response_text(state)

    assert "上海今天多云" in response
    assert "17到27度" in response
    assert "我先按上海帮你看天气" not in response


def test_weather_fallback_admits_search_drift_when_result_is_not_weather(patched_chat_graph):
    state = {
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "today"},
        "tool_results": {
            "ok": True,
            "provider": "tavily",
            "answer": "上海，简称沪，是中国直辖市和国际经济中心。",
            "results": [{"title": "上海市介绍", "content": "上海位于中国华东地区，是长江三角洲中心城市。"}],
        },
        "errors": [{"step": "response_generator.stream", "error": "403 access_denied"}],
    }

    response = chat_graph._fallback_response_text(state)

    assert "没有拿到可靠的上海天气结果" in response
    assert "查偏了" in response
    assert "我先按上海帮你看天气" not in response


def test_weather_fallback_admits_tool_and_llm_both_failed(patched_chat_graph):
    state = {
        "intent": "weather_query",
        "slots": {"city": "上海", "date": "today"},
        "tool_results": {"ok": False, "provider": "tavily", "error": "timeout"},
        "errors": [{"step": "response_generator.stream", "error": "403 access_denied"}],
    }

    response = chat_graph._fallback_response_text(state)

    assert "天气查询和回复生成都失败了" in response
    assert "我先按上海帮你看天气" not in response


def test_working_context_recovers_reminder_time_when_pending_is_missing(patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("ctx-reminder-working")
    chat_graph._pending_clarifications.pop(sid, None)
    chat_graph._session_working_context[sid] = {
        "active_task": {
            "intent": "reminder_create",
            "missing_slots": ["time"],
            "filled_slots": {"reminder_content": "吃药"},
            "question": "你想什么时候提醒？",
        },
        "recent_turns": [
            {"user": "提醒我吃药", "assistant": "你想什么时候提醒？", "intent": "reminder_create"},
        ],
    }

    data = client.post("/api/graph/diagnose", json={"person_id": "ctx-reminder-working", "text": "明天早上"}).json()

    assert data["working_context_before"]["active_task"]["intent"] == "reminder_create"
    assert data["intent"] == "reminder_create"
    assert data["utterance_type"] == "answer"
    assert data["slots"]["reminder_content"] == "吃药"
    assert data["slots"]["time"] == "morning"
    assert data["should_execute_action"] is True
    assert data["requires_clarification"] is False
    assert data["working_context_after"].get("active_task") in ({}, None)


def test_working_context_recovers_content_request_without_writing_preference(patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("ctx-content-working")
    chat_graph._pending_clarifications.pop(sid, None)
    chat_graph._session_working_context[sid] = {
        "active_task": {
            "intent": "content_request",
            "missing_slots": ["content_type"],
            "filled_slots": {},
            "question": "你想听故事、新闻、音乐，还是其他内容？",
        },
        "recent_turns": [
            {"user": "给我放点内容", "assistant": "你想听故事、新闻、音乐，还是其他内容？", "intent": "content_request"},
        ],
    }

    data = client.post("/api/graph/diagnose", json={"person_id": "ctx-content-working", "text": "舒缓的音乐"}).json()

    assert data["working_context_before"]["active_task"]["intent"] == "content_request"
    assert data["intent"] == "content_request"
    assert data["utterance_type"] == "answer"
    assert data["slots"]["content_type"] == "music"
    assert data["should_execute_action"] is True
    assert data["should_write_memory"] is False
    assert data["memory_candidates"] == []


def test_working_context_is_isolated_by_resolved_person_id(patched_chat_graph):
    client = TestClient(app)
    sid_a = resolve_person_id("ctx-isolated-a")
    chat_graph._session_working_context[sid_a] = {
        "active_task": {
            "intent": "weather_query",
            "missing_slots": ["city"],
            "filled_slots": {"date": "today"},
            "question": "你想查询哪个城市的天气？",
        }
    }

    data = client.post("/api/graph/diagnose", json={"person_id": "ctx-isolated-b", "text": "上海的"}).json()

    assert data["working_context_before"] == {}
    assert data["intent"] != "weather_query"
    assert data["should_execute_action"] is False


def test_working_context_switches_to_new_strong_intent_without_pollution(patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("ctx-switch-intent")
    chat_graph._session_working_context[sid] = {
        "active_task": {
            "intent": "weather_query",
            "missing_slots": ["city"],
            "filled_slots": {"date": "today"},
            "question": "你想查询哪个城市的天气？",
        }
    }

    data = client.post("/api/graph/diagnose", json={"person_id": "ctx-switch-intent", "text": "提醒我吃药"}).json()

    assert data["working_context_before"]["active_task"]["intent"] == "weather_query"
    assert data["intent"] == "reminder_create"
    assert data["slots"]["reminder_content"] == "吃药"
    assert "city" not in data["slots"]
    assert data["working_context_after"]["active_task"]["intent"] == "reminder_create"
    assert data["working_context_after"]["active_task"]["missing_slots"] == ["time"]


def test_content_request_with_mood_executes_without_reasking(patched_chat_graph):
    client = TestClient(app)
    data = client.post(
        "/api/graph/diagnose",
        json={"person_id": "u3", "text": "给我放一首舒缓的音乐"},
    ).json()
    assert data["utterance_type"] == "request"
    assert data["intent"] == "content_request"
    assert data["slots"]["content_type"] == "music"
    assert data["should_execute_action"] is True
    assert data["requires_clarification"] is False
    assert "tool_router" in data["route"]
    assert any(item.get("node") == "action" for item in data.get("node_timings", []))


def test_decision_center_preserves_missing_slots_for_clarification(patched_chat_graph):
    weather_state = chat_graph._init_run_state("compound-weather", "你好，今天天气如何", {})
    weather_state = chat_graph._intent_slot_node(weather_state)
    assert weather_state["intent"] == "weather_query"
    assert weather_state["missing_slots"] == ["city"]
    weather_state = chat_graph._llm_decision_center_node(weather_state)
    assert weather_state["decision_result"]["next_action"] == "clarify"
    assert weather_state["missing_slots"] == ["city"]

    reminder_state = chat_graph._init_run_state("missing-reminder-time", "提醒我吃药", {})
    reminder_state = chat_graph._intent_slot_node(reminder_state)
    assert reminder_state["intent"] == "reminder_create"
    assert "time" in reminder_state["missing_slots"]
    reminder_state = chat_graph._llm_decision_center_node(reminder_state)
    assert reminder_state["decision_result"]["next_action"] == "clarify"
    assert "time" in reminder_state["missing_slots"]


def test_music_preference_can_be_recalled_from_memory(patched_chat_graph):
    client = TestClient(app)
    client.post("/api/graph/diagnose", json={"person_id": "u4", "text": "我比较喜欢舒缓的音乐吧"})
    manager_hits = patched_chat_graph.retrieve_memory("u4", "喜欢 讨厌 不喜欢 音乐 偏好", top_k=12)
    assert any("舒缓的音乐" in item.get("content", "") for item in manager_hits)

    recall = client.post("/api/graph/diagnose", json={"person_id": "u4", "text": "你知道我喜欢什么吗"}).json()
    assert recall["intent"] == "memory_query"


def test_weather_query_does_not_write_residence_memory(patched_chat_graph):
    client = TestClient(app)
    data = client.post("/api/graph/diagnose", json={"person_id": "u5", "text": "上海天气怎么样"}).json()
    assert data["intent"] == "weather_query"
    assert data["utterance_type"] == "request"
    assert data["should_write_memory"] is False
    assert data["should_execute_action"] is True
    assert all(item["content"] != "用户住在上海" for item in data.get("memory_candidates", []))


def test_memory_statement_routes_can_be_inspected_with_detect_utterance_type():
    result = _detect_utterance_type("我比较喜欢舒缓的音乐吧", "content_request", {"content_type": "music", "mood": "舒缓"}, None)
    assert result["utterance_type"] == "statement"
    assert result["intent"] == "content_request"
    assert result["should_write_memory"] is False
    assert result["should_execute_action"] is False


@pytest.mark.parametrize(
    ("text", "expected_intent", "risk_level"),
    [
        ("我昨天熬夜熬到4点才睡，今早上7点就起了，到现在也没怎么补觉", "health_state_share", "low"),
        ("我最近总是睡得很晚，白天有点困", "health_state_share", "low"),
        ("我头有点晕，可能是没睡好", "health_state_share", "medium"),
    ],
)
def test_health_state_shares_are_soft_llm_decision(text, expected_intent, risk_level):
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract(text)
    assert result.intent == expected_intent
    assert result.intent_strength == "soft"
    assert result.is_action_request is False
    assert result.should_execute_action is False
    assert result.requires_clarification is False
    assert result.route == "llm_decision"
    assert result.risk_level == risk_level
    assert result.clarification_question == ""


def test_sleep_deprivation_diagnose_does_not_directly_ask_symptom(patched_chat_graph):
    client = TestClient(app)
    data = client.post(
        "/api/graph/diagnose",
        json={"person_id": "sleep-soft", "text": "我昨天熬夜熬到4点才睡，今早上7点就起了，到现在也没怎么补觉"},
    ).json()
    assert data["intent"] == "health_state_share"
    assert data["intent_strength"] == "soft"
    assert data["is_action_request"] is False
    assert data["requires_clarification"] is False
    assert data["should_execute_action"] is False
    assert "response_generator" in data["route"]
    assert any(item.get("node") == "memory_writer" for item in data.get("node_timings", []))
    assert any(item.get("node") == "memory_cleanup" for item in data.get("node_timings", []))
    assert data["final_response"] != "你现在主要哪里不舒服？"
    assert "哪里不舒服" not in data["final_response"]


def test_health_emergency_is_strong_high_risk():
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract("我胸口很痛，喘不上气")
    assert result.intent == "health_emergency"
    assert result.intent_strength == "strong"
    assert result.is_action_request is True
    assert result.should_execute_action is True
    assert result.requires_clarification is False
    assert result.risk_level == "high"


def test_weather_and_reminder_are_strong_action_intents():
    weather = DashScopeStructuredIntentSlots(enable_remote=False).extract("明天上海天气怎么样")
    assert weather.intent == "weather_query"
    assert weather.intent_strength == "strong"
    assert weather.route == "action_executor"
    assert weather.slots["city"] == "上海"
    assert weather.slots["date"] == "tomorrow"
    assert weather.requires_clarification is False

    reminder = DashScopeStructuredIntentSlots(enable_remote=False).extract("提醒我晚上8点吃药")
    assert reminder.intent == "reminder_create"
    assert reminder.intent_strength == "strong"
    assert reminder.route == "action_executor"
    assert reminder.requires_clarification is False
    assert reminder.slots["reminder_content"] == "吃药"
    assert reminder.slots["time"] == "晚上8点"


def test_preference_share_is_memory_candidate_soft_intent():
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract("我平时喜欢散步，听音乐，喜欢吃水果")
    assert result.intent == "preference_share"
    assert result.intent_strength == "soft"
    assert result.is_action_request is False
    assert result.memory_candidate is True
    assert result.should_write_memory is True
    assert result.route == "llm_decision"


def test_preference_extraction_does_not_create_negative_memory():
    extractor = MemoryExtractor()
    items = extractor.extract("我平时喜欢散步，听听音乐，喜欢吃水果", "")
    contents = {item["content"] for item in items}
    assert "用户喜欢散步" in contents
    assert "用户喜欢听音乐" in contents
    assert "用户喜欢水果" in contents
    assert "用户不喜欢听音乐" not in contents


def test_memory_query_is_not_memory_write_intent():
    result = DashScopeStructuredIntentSlots(enable_remote=False).extract("你知道我喜欢什么吗")
    assert result.intent == "memory_query"
    assert result.intent_strength == "soft"
    assert result.is_action_request is False
    assert result.memory_candidate is False
    assert result.should_write_memory is False
    assert result.requires_clarification is False
    assert result.route == "memory_retriever"


def test_memory_query_does_not_write_new_preference(patched_chat_graph):
    client = TestClient(app)
    person_id = "mq-no-write"
    before = client.get("/api/memory/list", params={"user_id": person_id}).json()["items"]
    data = client.post("/api/graph/diagnose", json={"person_id": person_id, "text": "你知道我喜欢什么吗"}).json()
    after = client.get("/api/memory/list", params={"user_id": person_id}).json()["items"]
    assert data["intent"] == "memory_query"
    assert data["should_write_memory"] is False
    assert after == before
    assert data["final_response"] == "我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。"


def test_stream_memory_query_empty_preferences_gets_honest_draft(patched_chat_graph):
    state = {
        "person_id": "stream-mq-empty",
        "user_text": "你知道我喜欢什么吗",
        "normalized_text": "查询用户偏好记忆",
        "intent": "memory_query",
        "memory_results": {"ok": True, "query": "查询用户偏好记忆", "items": []},
    }

    chat_graph._prepare_non_llm_response_draft(state)

    assert state["response_draft"] == "我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。"


def test_memory_query_with_hits_goes_through_llm_with_memory_context(monkeypatch, patched_chat_graph):
    person_id = "pref-answer"
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return ("我会根据检索到的记忆来回答。", "fake")

    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", fake_llm)
    monkeypatch.setattr("cognitive_module.orchestration.chat_graph.call_llm_with_retry", fake_llm)
    monkeypatch.setattr(
        patched_chat_graph,
        "answer_memory_query",
        lambda user_id, question: {"ok": True, "response": "N/A", "speaker_1_memories": [], "speaker_2_memories": [], "retrieval_debug": {}},
    )
    patched_chat_graph.write_memory(person_id, "我平时喜欢散步，听听音乐，喜欢吃水果", "好的")
    state = {
        "person_id": person_id,
        "user_text": "你知道我喜欢什么吗",
        "normalized_text": "你知道我喜欢什么吗",
        "intent": "memory_query",
        "slots": {},
        "need_memory": True,
        "memory_rounds": 0,
        "memory_results": {},
        "memory_retrieved": {},
        "memory_context": [],
        "memory_conflicts": [],
        "react_trace": [],
        "route": [],
        "errors": [],
        "tool_results": {},
        "risk_level": "low",
        "high_risk_intervention": False,
        "response_draft": "",
        "response": "",
        "node_timings": [],
    }

    state = chat_graph._memory_retriever_node(state)
    state = chat_graph._response_generator_node(state)

    assert "我会根据检索到的记忆来回答" in state["final_response"]
    memory_prompts = [prompt for prompt in prompts if "记忆检索 (E):" in prompt and "用户喜欢" in prompt]
    assert memory_prompts
    assert any("用户喜欢散步" in prompt and "用户喜欢听音乐" in prompt and "用户喜欢水果" in prompt for prompt in memory_prompts)


def test_memory_query_with_scope_answer_goes_through_main_llm(monkeypatch, patched_chat_graph):
    person_id = "scope-answer-priority"
    prompts = []

    def fake_llm(prompt):
        prompts.append(prompt)
        return ("我会根据 ScopeMem 检索结果来回答。", "fake")

    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", fake_llm)
    monkeypatch.setattr("cognitive_module.orchestration.chat_graph.call_llm_with_retry", fake_llm)

    patched_chat_graph.write_memory(person_id, "我平时喜欢散步，听听音乐，喜欢吃水果", "好的")
    state = {
        "person_id": person_id,
        "user_text": "你知道我喜欢什么吗",
        "normalized_text": "你知道我喜欢什么吗",
        "intent": "memory_query",
        "slots": {},
        "need_memory": True,
        "memory_rounds": 0,
        "memory_results": {},
        "memory_retrieved": {},
        "memory_context": [],
        "memory_conflicts": [],
        "react_trace": [],
        "route": [],
        "errors": [],
        "tool_results": {},
        "risk_level": "low",
        "high_risk_intervention": False,
        "response_draft": "",
        "response": "",
        "node_timings": [],
    }

    state = chat_graph._memory_retriever_node(state)
    state = chat_graph._response_generator_node(state)

    assert state["response"] == "我会根据 ScopeMem 检索结果来回答。"
    assert state["scope_memory_answer"]["retrieval_debug"]["strategy"] == "fake_scope_answer"
    assert any("ScopeMem直接回答：用户喜欢散步、听音乐和水果" in prompt for prompt in prompts)


def test_memory_shortcut_answer_function_is_removed():
    assert not hasattr(chat_graph, "_answer_from_memory_if_possible")


def test_stream_memory_query_with_hits_does_not_set_shortcut_draft(patched_chat_graph):
    person_id = resolve_person_id("pref-doing-answer")
    patched_chat_graph.records[person_id] = [
        {"id": "like-walk", "user_id": person_id, "content": "用户喜欢散步", "memory_type": "preference", "metadata": {}},
        {"id": "like-music", "user_id": person_id, "content": "用户喜欢听音乐", "memory_type": "preference", "metadata": {}},
    ]
    state = {
        "person_id": person_id,
        "user_text": "你知道我喜欢做什么吗",
        "normalized_text": "你知道我喜欢做什么吗",
        "intent": "memory_query",
        "memory_results": {
            "ok": True,
            "query": "你知道我喜欢做什么吗 喜欢 偏好",
            "items": [
                {"memory_text": "用户喜欢散步", "type": "preference"},
                {"memory_text": "用户喜欢听音乐", "type": "preference"},
            ],
        },
    }

    chat_graph._prepare_non_llm_response_draft(state)

    assert state.get("response_draft", "") == ""


def test_memory_query_classifier_expands_narrow_and_broad_preference_queries():
    from memory.query_classifier import classify_memory_query

    fruit = classify_memory_query("那你知道我喜欢吃什么水果吗", intent="memory_query")
    assert fruit.query_type == "preference"
    assert fruit.domains == ("fruit",)
    assert fruit.target_memory_types == ("preference",)
    assert fruit.strict_domain is True
    assert "水果" in fruit.expanded_query

    broad = classify_memory_query("你知道我喜欢什么吗", intent="memory_query")
    assert broad.query_type == "preference"
    assert broad.domains == ()
    assert broad.target_memory_types == ("preference",)
    assert broad.strict_domain is False
    assert "偏好" in broad.expanded_query

    identity = classify_memory_query("你知道我是谁吗", intent="memory_query")
    assert identity.query_type == "identity"
    assert identity.target_memory_types == ("identity", "profile")
    assert "姓名" in identity.expanded_query


def test_memory_query_detects_conflicting_preference(patched_chat_graph):
    fake_mem = patched_chat_graph
    client = TestClient(app)
    user_id = resolve_person_id("pref-conflict")
    fake_mem.records[user_id] = [
        {
            "id": "like-music",
            "user_id": user_id,
            "content": "用户喜欢听音乐",
            "memory_type": "preference",
            "metadata": {},
            "created_at": "2026-01-01T00:00:00+00:00",
        },
        {
            "id": "dislike-music",
            "user_id": user_id,
            "content": "用户不喜欢听音乐",
            "memory_type": "preference",
            "metadata": {},
            "created_at": "2026-01-02T00:00:00+00:00",
        },
    ]
    data = client.post("/api/graph/diagnose", json={"person_id": "pref-conflict", "text": "你知道我喜欢什么吗"}).json()
    assert data["intent"] == "memory_query"
    conflict_items = (data.get("memory_retrieved") or {}).get("conflicts") or []
    assert conflict_items
    assert data["final_response"] != "我这里的记录有点冲突，我记得你提到过音乐，但不确定是否准确，你可以再告诉我一次。"
    assert "你喜欢听音乐，不喜欢听音乐" not in data["final_response"]


def test_identity_memory_write_and_query(patched_chat_graph):
    client = TestClient(app)
    person_id = "identity-wangdaye"
    client.post("/api/graph/diagnose", json={"person_id": person_id, "text": "你好，我是王大爷"})
    data = client.post("/api/graph/diagnose", json={"person_id": person_id, "text": "你知道我是谁吗"}).json()
    assert data["intent"] == "memory_query"
    assert data["should_write_memory"] is False
    assert "我记得，你是王大爷。" not in data["final_response"]
    memory_context = (data.get("memory_retrieved") or {}).get("memory_context") or []
    assert any("王大爷" in (item.get("memory_text") or "") for item in memory_context)


def test_reminder_does_not_write_preference_memory(patched_chat_graph):
    client = TestClient(app)
    person_id = "reminder-no-memory"
    data = client.post("/api/graph/diagnose", json={"person_id": person_id, "text": "提醒我晚上8点吃药"}).json()
    assert data["intent"] == "reminder_create"
    assert data["should_write_memory"] is False
    listed = client.get("/api/memory/list", params={"user_id": person_id}).json()["items"]
    assert all("喜欢吃药" not in item.get("content", "") for item in listed)


def test_health_state_expression_can_be_memory_candidate_without_diagnosis():
    extractor = MemoryExtractor()
    items = extractor.extract("我昨天熬夜熬到4点才睡，今早上7点就起了，到现在也没怎么补觉", "")
    assert any(item["memory_type"] == "health_state" for item in items)
    assert all("诊断" not in item["content"] for item in items)


def test_mem0_search_marks_preference_conflicts(monkeypatch):
    from memory import mem0_memory as module

    monkeypatch.setattr(module, "EmbeddingService", FakeEmbeddingService)
    monkeypatch.setattr(module, "RedisVectorStore", FakeRedisVectorStore)

    service = Mem0MemoryService()
    service.write_memory("conflict-user", "我喜欢听音乐", "好")
    service.write_memory("conflict-user", "我不喜欢听音乐", "好")
    hits = service.search_memory("喜欢 音乐", user_id="conflict-user", limit=10)
    conflict_hits = [item for item in hits if (item.get("metadata") or {}).get("conflict")]
    assert conflict_hits
    assert {item["content"] for item in conflict_hits} == {"用户喜欢听音乐", "用户不喜欢听音乐"}


def test_memory_config_uses_local_bge_path():
    from memory import memory_config

    assert memory_config.MEMORY_BACKEND == "scopemem"
    assert memory_config.EMBEDDING_MODEL_PATH.endswith("chatrobot/models/embedding/bge-small-zh-v1.5")


def test_memory_health_and_write_test_api_expose_backend_details(patched_chat_graph):
    client = TestClient(app)
    health = client.get("/api/memory/health").json()
    assert health["ok"] is True
    assert health["mode"] == "mem0"
    assert health["write_enabled"] is True
    assert health["retrieve_enabled"] is True
    assert health["embedding"]["provider"] == "fake"

    out = client.post(
        "/api/memory/write_test",
        json={
            "user_id": "wangca",
            "user_text": "我现在住在上海，平时喜欢散步，也喜欢听舒缓的音乐。",
            "assistant_text": "好的，我记住了。",
        },
    ).json()
    assert out["ok"] is True
    assert out["backend"] == "mem0"
    assert any(item["content"] == "用户现在住在上海" for item in out["extracted_memories"])
    assert any(item["content"] == "用户喜欢听舒缓的音乐" for item in out["written_memories"])


def test_memory_health_exposes_scopemem_details(monkeypatch):
    monkeypatch.setattr(
        chat_graph,
        "memory_health",
        lambda: {
            "ok": True,
            "mode": "scopemem",
            "degraded": False,
            "write_enabled": True,
            "retrieve_enabled": True,
            "redis": {"memory_count": 2},
            "embedding": {"provider": "fake"},
            "profile": "balanced",
            "features": {"enable_query_variants": True, "enable_hybrid_rerank": True},
            "scopemem": {"config": {"collection_name": "chatrobot_scopemem_chatrobot"}},
        },
    )

    health = api_memory_health()

    assert health["mode"] == "scopemem"
    assert health["profile"] == "balanced"
    assert health["features"]["enable_query_variants"] is True
    assert health["scopemem"]["config"]["collection_name"] == "chatrobot_scopemem_chatrobot"


def test_tool_router_searches_fact_query_for_chat_intent(monkeypatch, patched_chat_graph):
    client = TestClient(app)

    def fake_tavily(query, person_id, user_text, max_results=None):
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "2025年澳网男单冠军是扬尼克·辛纳，他来自意大利南蒂罗尔的因斯布鲁克附近并成长于塞斯托。",
            "results": [
                {
                    "title": "Australian Open champion profile",
                    "url": "https://example.com/sinner",
                    "content": "扬尼克·辛纳的家乡信息与澳网冠军资料。",
                }
            ],
        }

    monkeypatch.setattr("cognitive_module.main.tavily_search", fake_tavily)
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("去年澳网冠军是辛纳，他的家乡在意大利南蒂罗尔地区的塞斯托。", "fake"))
    data = client.post("/api/graph/diagnose", json={"person_id": "search-fact", "text": "去年澳网冠军的家乡在哪里？"}).json()

    assert data["intent"] == "chat"
    assert data["need_external_search"] is True
    assert data["tool_needed"] == "tavily_search"
    assert data["mcp_search_query"].startswith("去年澳网冠军的家乡在哪里？")
    assert "tool_router" in data["route"]
    assert "tavily_search" in data["route"]
    assert "辛纳" in data["final_response"]


def test_tool_router_searches_recent_news(monkeypatch, patched_chat_graph):
    client = TestClient(app)

    def fake_tavily(query, person_id, user_text, max_results=None):
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "最近成都的新闻主要围绕科技活动、文旅和城市建设。",
            "results": [
                {"title": "成都新闻1", "url": "https://example.com/news1", "content": "成都最近的科技和文旅新闻。"},
            ],
        }

    monkeypatch.setattr("cognitive_module.main.tavily_search", fake_tavily)
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("最近成都有几条比较受关注的新闻，主要集中在科技活动、文旅和城市建设。", "fake"))
    data = client.post("/api/graph/diagnose", json={"person_id": "search-news", "text": "最近成都有什么新闻？"}).json()

    assert data["need_external_search"] is True
    assert data["tool_needed"] == "tavily_search"
    assert "最新新闻" in data["mcp_search_query"]
    assert "成都" in data["final_response"]


def test_weather_query_keeps_existing_weather_chain_and_router(monkeypatch, patched_chat_graph):
    client = TestClient(app)

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} today weather",
            "answer": f"{city}今天多云，22到28度，适合老人短时间出门散步。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云，22到28度。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)
    monkeypatch.setattr(
        chat_graph,
        "_run_iterative_research",
        lambda state, query: {
            "payload": {
                "ok": True,
                "provider": "tavily",
                "answer": "今天气温比较平稳，老人可以出门，但建议避开正午暴晒并带水。",
                "results": [{"title": "老人出门天气建议", "url": "local://test", "content": "今天适合老人短时间出门。"}],
                "queries": [query],
            },
            "answerability": {
                "can_answer": True,
                "answer": "今天气温比较平稳，老人可以出门，但建议避开正午暴晒并带水。",
                "missing_facts": [],
            },
            "research_trace": [],
            "evidence_items": [],
            "resolved_facts": {},
            "missing_facts": [],
        },
    )
    def fake_llm(prompt, *args, **kwargs):
        if "ReACT决策中心" in prompt:
            if "已执行工具观察: {" in prompt:
                return (
                    json.dumps(
                        {
                            "action": "respond",
                            "need_tool": False,
                            "reason": "tool result is available",
                            "is_complete": True,
                            "response_plan": "根据工具结果回答。",
                        },
                        ensure_ascii=False,
                    ),
                    "fake",
                )
            return (
                json.dumps(
                    {
                        "action": "use_tool",
                        "need_tool": True,
                        "tool_name": "tavily_search",
                        "tool_query": "你查一下今天适合老人出门吗？",
                        "reason": "weather suitability needs fresh external information",
                        "is_complete": True,
                        "response_plan": "根据工具结果回答。",
                    },
                    ensure_ascii=False,
                ),
                "fake",
            )
        return ("今天气温比较平稳，老人可以出门，但建议避开正午暴晒并带水。", "fake")

    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", fake_llm)
    data = client.post("/api/graph/diagnose", json={"person_id": "search-weather", "text": "你查一下今天适合老人出门吗？"}).json()

    assert data["need_external_search"] is True
    assert data["tool_needed"] == "tavily_search"
    assert "适合老人出门吗" in data["mcp_search_query"]
    assert "老人" in data["final_response"]


def test_graph_intent_uses_session_short_memory_for_weather_followup(monkeypatch, patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("weather-followup-context")
    chat_graph._session_memory[sid] = [
        "用户: 成都天气怎么样？",
        "助手: 成都今天多云，适合短时间出门散步。",
    ]

    def fake_weather_lookup(city, date_key="today"):
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}明天多云，20到27度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}明天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("成都明天多云，温度比较舒服。", "fake"))
    data = client.post("/api/graph/diagnose", json={"person_id": "weather-followup-context", "text": "那明天呢？"}).json()

    assert data["intent"] == "weather_query"
    assert data["slots"]["city"] == "成都"
    assert data["slots"]["date"] == "tomorrow"
    assert data["should_execute_action"] is True
    assert data["final_response"]


def test_weather_query_uses_residence_memory_as_default_city(monkeypatch, patched_chat_graph):
    client = TestClient(app)
    sid = resolve_person_id("weather-residence-default")
    patched_chat_graph.write_memory(sid, "我现在住在成都", "好的，我记住了。")
    looked_up = {}

    def fake_weather_lookup(city, date_key="today"):
        looked_up["city"] = city
        looked_up["date_key"] = date_key
        return {
            "ok": True,
            "provider": "local_weather_cache",
            "query": f"{city} {date_key} weather",
            "answer": f"{city}今天多云，20到27度。",
            "results": [{"title": f"{city}天气", "url": "local://weather", "content": f"{city}今天多云。"}],
            "cache": {"hit": True},
        }

    monkeypatch.setattr(chat_graph._weather_cache, "lookup", fake_weather_lookup)
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("成都今天多云，适合短时间出门。", "fake"))
    data = client.post("/api/graph/diagnose", json={"person_id": "weather-residence-default", "text": "今天天气怎么样"}).json()

    assert data["intent"] == "weather_query"
    assert data["slots"]["city"] == "成都"
    assert data["missing_slots"] == []
    assert looked_up == {"city": "成都", "date_key": "today"}
    assert data["final_response"]


def test_tool_router_searches_static_fact_query(monkeypatch, patched_chat_graph):
    client = TestClient(app)

    def fake_tavily(query, person_id, user_text, max_results=None):
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "罗杰·费德勒出生于瑞士巴塞尔。",
            "results": [
                {"title": "Federer profile", "url": "https://example.com/federer", "content": "费德勒出生在巴塞尔。"},
            ],
        }

    monkeypatch.setattr("cognitive_module.main.tavily_search", fake_tavily)
    monkeypatch.setattr("cognitive_module.main.call_llm_with_retry", lambda prompt: ("费德勒出生在瑞士巴塞尔。", "fake"))
    data = client.post("/api/graph/diagnose", json={"person_id": "search-fact-static", "text": "费德勒出生在哪里？"}).json()

    assert data["intent"] == "chat"
    assert data["need_external_search"] is True
    assert data["tool_needed"] == "tavily_search"
    assert data["final_response"] == "费德勒出生在瑞士巴塞尔。"


def test_health_consult_search_adds_risk_notice(monkeypatch, patched_chat_graph):
    client = TestClient(app)

    def fake_tavily(query, person_id, user_text, max_results=None):
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "胸口闷常见原因包括劳累、焦虑、呼吸系统问题和心血管问题，需要结合严重程度判断。",
            "results": [
                {"title": "胸闷科普", "url": "https://example.com/health", "content": "若持续加重或伴胸痛、呼吸困难，应尽快就医。"},
            ],
        }

    monkeypatch.setattr("cognitive_module.main.tavily_search", fake_tavily)
    monkeypatch.setattr(
        "cognitive_module.main.call_llm_with_retry",
        lambda prompt: (
            "胸口闷可能和劳累、焦虑、呼吸系统或心血管问题有关，但我不能据此替你下诊断。要是症状持续、加重，或者伴有胸痛、呼吸困难，建议尽快就医。",
            "fake",
        ),
    )
    data = client.post(
        "/api/graph/diagnose",
        json={"person_id": "search-health", "text": "我有点胸口闷，帮我查一下可能是什么原因？"},
    ).json()

    assert data["intent"] in {"health_consult", "health_emergency"}
    assert data["need_external_search"] is True
    assert data["tool_needed"] == "tavily_search"
    assert "胸口闷" in data["mcp_search_query"]
    assert "不能据此替你下诊断" in data["final_response"]
    assert "建议尽快就医" in data["final_response"]
