from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from memory.memory_manager import MemoryManager  # noqa: E402


def test_scopemem_adapter_imports_original_workspace_package():
    import scopemem
    import memory.scopemem_memory as scopemem_memory

    package_file = Path(scopemem.__file__).resolve()
    original_package_dir = ROOT.parent / "memory" / "ScopeMem" / "src" / "scopemem"
    vendored_package_dir = ROOT / "scopemem"

    assert hasattr(scopemem_memory, "ScopeMemMemoryService")
    assert package_file.is_relative_to(original_package_dir)
    assert not package_file.is_relative_to(vendored_package_dir)


def test_scopemem_service_uses_native_session_construction(monkeypatch, tmp_path):
    import memory.scopemem_memory as scopemem_memory

    calls: dict[str, object] = {}

    class FakeScopeMemConfig:
        profile = "balanced"
        jsonl_path = tmp_path / "memories.jsonl"
        qdrant_path = tmp_path / "qdrant"

        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            calls["config"] = {"sample_id": sample_id, **kwargs}
            return cls()

        def public_dict(self):
            return {
                "profile": self.profile,
                "jsonl_path": str(self.jsonl_path),
                "qdrant_path": str(self.qdrant_path),
            }

    class FakeNativeScopeMemory:
        def __init__(self, config, *, llm=None, embedder=None):
            calls["native_init"] = {"config": config, "llm": llm, "embedder": embedder}
            self.records = []

        def add(self, messages, *, user_id=None, metadata=None, parallel=True):
            calls["add"] = {
                "messages": list(messages),
                "user_id": user_id,
                "metadata": dict(metadata or {}),
                "parallel": parallel,
            }
            record = {
                "id": "native-1",
                "user_id": user_id,
                "memory": "用户喜欢散步",
                "metadata": {
                    "memory_source": "joint_session_extract",
                    "memory_kind": "preference",
                    "memory_topic": "preference",
                    "evidence_line": "User said: 我喜欢散步",
                },
                "created_at": "2026-06-03T00:00:00+00:00",
                "updated_at": None,
                "score": 0.91,
            }
            self.records.append(record)
            return {"construction_time": 0.01, "num_memories": len(self.records)}

        def search(self, query, *, user_id, top_k=None, filters=None):
            calls["search"] = {"query": query, "user_id": user_id, "top_k": top_k, "filters": filters}
            return {"results": list(self.records)[: top_k or 5]}

        def stats(self):
            return {
                "num_memories": len(self.records),
                "config": FakeScopeMemConfig().public_dict(),
                "llm_call_counts": {"joint_session_extract": 1},
                "llm_token_counts": {},
            }

        def reset(self):
            self.records.clear()

        def close(self):
            return None

    class HealthyEmbeddingService:
        ok = True
        degraded = False
        reason = ""
        provider = "fake-bge"
        vector_dim = 512

        def embed_text(self, text):
            return [0.1] * self.vector_dim

        def health_check(self):
            return {
                "ok": self.ok,
                "provider": self.provider,
                "vector_dim": self.vector_dim,
                "degraded": self.degraded,
                "reason": self.reason,
                "model_path": "/models/embedding/bge-small-zh-v1.5",
            }

    monkeypatch.setattr(scopemem_memory, "ScopeMemConfig", FakeScopeMemConfig)
    monkeypatch.setattr(scopemem_memory, "ScopeMemory", FakeNativeScopeMemory)
    monkeypatch.setattr(scopemem_memory, "EmbeddingService", HealthyEmbeddingService)
    monkeypatch.setenv("SCOPEMEM_RUN_DIR", str(tmp_path))

    service = scopemem_memory.ScopeMemMemoryService(user_id="default")
    out = service.write_memory("scope-native-user", "我喜欢散步", "好的，我记住了。")

    assert out["backend"] == "scopemem"
    assert calls["config"]["profile"] == "balanced"
    assert calls["add"]["user_id"] == "scope-native-user"
    assert calls["add"]["metadata"]["speaker_a"] == "User"
    assert calls["add"]["metadata"]["speaker_b"] == "Assistant"
    assert [item["role"] for item in calls["add"]["messages"]] == ["user", "assistant"]
    assert calls["add"]["messages"][0]["text"] == "我喜欢散步"
    assert calls["add"]["messages"][1]["user_id"] == "assistant_scope-native-user"
    assert out["written_memories"][0]["metadata"]["memory_source"] == "joint_session_extract"

    hits = service.search_memory("你知道我喜欢做什么吗", user_id="scope-native-user", limit=3)
    assert hits[0]["content"] == "用户喜欢散步"
    assert hits[0]["memory_type"] == "preference"
    assert hits[0]["metadata"]["evidence_line"] == "User said: 我喜欢散步"
    assert service.health_check()["scopemem"]["package_file"].endswith("memory/ScopeMem/src/scopemem/__init__.py")


def test_scopemem_service_rejects_degraded_embedding(monkeypatch, tmp_path):
    import memory.scopemem_memory as scopemem_memory

    class FakeScopeMemConfig:
        profile = "balanced"

        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            return cls()

    class FakeNativeScopeMemory:
        def __init__(self, config, *, llm=None, embedder=None):
            return None

    class DegradedEmbeddingService:
        ok = True
        degraded = True
        reason = "local model path missing: /models/embedding/bge-small-zh-v1.5"
        provider = "degraded-test-provider"
        vector_dim = 512

        def health_check(self):
            return {
                "ok": self.ok,
                "provider": self.provider,
                "vector_dim": self.vector_dim,
                "degraded": self.degraded,
                "reason": self.reason,
                "model_path": "/models/embedding/bge-small-zh-v1.5",
            }

    monkeypatch.setattr(scopemem_memory, "ScopeMemConfig", FakeScopeMemConfig)
    monkeypatch.setattr(scopemem_memory, "ScopeMemory", FakeNativeScopeMemory)
    monkeypatch.setattr(scopemem_memory, "EmbeddingService", DegradedEmbeddingService)
    monkeypatch.setenv("SCOPEMEM_RUN_DIR", str(tmp_path))

    with pytest.raises(RuntimeError, match="ScopeMem embedding backend is not healthy"):
        scopemem_memory.ScopeMemMemoryService(user_id="default")


def test_scopemem_search_filters_preference_domain_for_fruit_queries(monkeypatch, tmp_path):
    import memory.scopemem_memory as scopemem_memory

    class FakeScopeMemConfig:
        profile = "balanced"

        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            return cls()

    class FakeNativeScopeMemory:
        def __init__(self, config, *, llm=None, embedder=None):
            self.records = [
                {
                    "id": "music",
                    "user_id": "scope-user",
                    "memory": "用户喜欢听音乐",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.93,
                },
                {
                    "id": "game",
                    "user_id": "scope-user",
                    "memory": "用户喜欢玩游戏",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.91,
                },
                {
                    "id": "apple",
                    "user_id": "scope-user",
                    "memory": "用户喜欢苹果",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.89,
                },
            ]

        def search(self, query, *, user_id, top_k=None, filters=None):
            return {"results": list(self.records)[: top_k or 5]}

        def stats(self):
            return {"num_memories": len(self.records), "config": {}, "llm_call_counts": {}, "llm_token_counts": {}}

    class HealthyEmbeddingService:
        ok = True
        degraded = False
        reason = ""
        provider = "fake-bge"
        vector_dim = 512

        def embed_text(self, text):
            return [0.1] * self.vector_dim

        def health_check(self):
            return {"ok": True, "provider": self.provider, "vector_dim": self.vector_dim, "degraded": False, "reason": ""}

    monkeypatch.setattr(scopemem_memory, "ScopeMemConfig", FakeScopeMemConfig)
    monkeypatch.setattr(scopemem_memory, "ScopeMemory", FakeNativeScopeMemory)
    monkeypatch.setattr(scopemem_memory, "EmbeddingService", HealthyEmbeddingService)
    monkeypatch.setenv("SCOPEMEM_RUN_DIR", str(tmp_path))

    service = scopemem_memory.ScopeMemMemoryService(user_id="default")

    hits = service.search_memory("那你知道我喜欢吃什么水果吗", user_id="scope-user", limit=5)

    assert [hit["content"] for hit in hits] == ["用户喜欢苹果"]


def test_scopemem_search_filters_preference_domain_for_music_queries(monkeypatch, tmp_path):
    import memory.scopemem_memory as scopemem_memory

    class FakeScopeMemConfig:
        profile = "balanced"

        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            return cls()

    class FakeNativeScopeMemory:
        def __init__(self, config, *, llm=None, embedder=None):
            self.records = [
                {
                    "id": "apple",
                    "user_id": "scope-user",
                    "memory": "用户喜欢苹果",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.94,
                },
                {
                    "id": "music",
                    "user_id": "scope-user",
                    "memory": "用户喜欢听音乐",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.93,
                },
                {
                    "id": "game",
                    "user_id": "scope-user",
                    "memory": "用户喜欢玩游戏",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.91,
                },
            ]

        def search(self, query, *, user_id, top_k=None, filters=None):
            return {"results": list(self.records)[: top_k or 5]}

        def stats(self):
            return {"num_memories": len(self.records), "config": {}, "llm_call_counts": {}, "llm_token_counts": {}}

    class HealthyEmbeddingService:
        ok = True
        degraded = False
        reason = ""
        provider = "fake-bge"
        vector_dim = 512

        def embed_text(self, text):
            return [0.1] * self.vector_dim

        def health_check(self):
            return {"ok": True, "provider": self.provider, "vector_dim": self.vector_dim, "degraded": False, "reason": ""}

    monkeypatch.setattr(scopemem_memory, "ScopeMemConfig", FakeScopeMemConfig)
    monkeypatch.setattr(scopemem_memory, "ScopeMemory", FakeNativeScopeMemory)
    monkeypatch.setattr(scopemem_memory, "EmbeddingService", HealthyEmbeddingService)
    monkeypatch.setenv("SCOPEMEM_RUN_DIR", str(tmp_path))

    service = scopemem_memory.ScopeMemMemoryService(user_id="default")

    hits = service.search_memory("你知道我喜欢什么音乐吗", user_id="scope-user", limit=5)

    assert [hit["content"] for hit in hits] == ["用户喜欢听音乐"]


def test_scopemem_search_keeps_broad_preference_queries_broad(monkeypatch, tmp_path):
    import memory.scopemem_memory as scopemem_memory

    class FakeScopeMemConfig:
        profile = "balanced"

        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            return cls()

    class FakeNativeScopeMemory:
        def __init__(self, config, *, llm=None, embedder=None):
            self.records = [
                {
                    "id": "apple",
                    "user_id": "scope-user",
                    "memory": "用户喜欢苹果",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.94,
                },
                {
                    "id": "music",
                    "user_id": "scope-user",
                    "memory": "用户喜欢听音乐",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.93,
                },
                {
                    "id": "game",
                    "user_id": "scope-user",
                    "memory": "用户喜欢玩游戏",
                    "metadata": {"memory_kind": "preference", "memory_topic": "preference"},
                    "score": 0.91,
                },
            ]

        def search(self, query, *, user_id, top_k=None, filters=None):
            return {"results": list(self.records)[: top_k or 5]}

        def stats(self):
            return {"num_memories": len(self.records), "config": {}, "llm_call_counts": {}, "llm_token_counts": {}}

    class HealthyEmbeddingService:
        ok = True
        degraded = False
        reason = ""
        provider = "fake-bge"
        vector_dim = 512

        def embed_text(self, text):
            return [0.1] * self.vector_dim

        def health_check(self):
            return {"ok": True, "provider": self.provider, "vector_dim": self.vector_dim, "degraded": False, "reason": ""}

    monkeypatch.setattr(scopemem_memory, "ScopeMemConfig", FakeScopeMemConfig)
    monkeypatch.setattr(scopemem_memory, "ScopeMemory", FakeNativeScopeMemory)
    monkeypatch.setattr(scopemem_memory, "EmbeddingService", HealthyEmbeddingService)
    monkeypatch.setenv("SCOPEMEM_RUN_DIR", str(tmp_path))

    service = scopemem_memory.ScopeMemMemoryService(user_id="default")

    hits = service.search_memory("你知道我喜欢什么吗", user_id="scope-user", limit=5)

    assert [hit["content"] for hit in hits] == ["用户喜欢苹果", "用户喜欢听音乐", "用户喜欢玩游戏"]


def test_mem0_migration_conversion_preserves_scope_metadata():
    from tools.migrate_mem0_to_scopemem import convert_mem0_item

    converted = convert_mem0_item(
        {
            "id": "old-1",
            "user_id": "u1",
            "content": "用户喜欢散步",
            "memory_type": "preference",
            "importance": 0.82,
            "metadata": {"fact_key": "abc123", "source": "user_input"},
            "created_at": "2026-05-27T21:48:44+00:00",
            "updated_at": "2026-05-27T21:48:44+00:00",
        }
    )

    assert converted["user_id"] == "u1"
    assert converted["memory"] == "用户喜欢散步"
    assert converted["metadata"]["memory_source"] == "migrated_mem0_atomic"
    assert converted["metadata"]["memory_kind"] == "preference"
    assert converted["metadata"]["memory_topic"] == "preference"
    assert converted["metadata"]["fact_key"] == "abc123"
    assert converted["metadata"]["legacy_memory_id"] == "old-1"


class FakeScopeMemMemoryService:
    def __init__(self, user_id: str = "default"):
        self._records: dict[str, list[dict]] = {}

    def _bucket(self, user_id: str) -> list[dict]:
        return self._records.setdefault(str(user_id), [])

    def write_memory(self, user_id: str, user_text: str, assistant_text: str = "", context=None):
        bucket = self._bucket(user_id)
        written = []
        if "王大爷" in user_text:
            written.append(
                {
                    "id": f"{user_id}-1",
                    "user_id": user_id,
                    "content": "用户姓名是王大爷",
                    "memory_type": "identity",
                    "metadata": {"memory_type": "identity", "source": "scopemem"},
                }
            )
        if "舒缓的音乐" in user_text:
            written.append(
                {
                    "id": f"{user_id}-2",
                    "user_id": user_id,
                    "content": "用户比较喜欢舒缓的音乐",
                    "memory_type": "preference",
                    "metadata": {"memory_type": "preference", "source": "scopemem"},
                }
            )
        if "上海" in user_text:
            written.append(
                {
                    "id": f"{user_id}-3",
                    "user_id": user_id,
                    "content": "用户现在住在上海",
                    "memory_type": "place",
                    "metadata": {"memory_type": "place", "source": "scopemem"},
                }
            )
        bucket.extend(written)
        return {"ok": True, "backend": "scopemem", "written": len(written), "written_memories": written}

    def retrieve_memory(self, user_id: str, query: str, top_k: int = 5, limit=None):
        query_text = str(query or "")
        bucket = list(self._records.get(str(user_id), []))
        if "我是谁" in query_text or "名字" in query_text:
            bucket = [item for item in bucket if item["memory_type"] == "identity"]
        elif "喜欢" in query_text or "音乐" in query_text:
            bucket = [item for item in bucket if item["memory_type"] == "preference"]
        return bucket[: max(1, int(limit or top_k or 5))]

    def list_memories(self, user_id: str, limit: int = 100):
        return list(self._records.get(str(user_id), []))[:limit]

    def delete_memory(self, user_id: str, memory_id: str):
        bucket = self._records.get(str(user_id), [])
        before = len(bucket)
        self._records[str(user_id)] = [row for row in bucket if str(row.get("id")) != str(memory_id)]
        return {"ok": len(self._records[str(user_id)]) < before}

    def health_check(self):
        return {
            "ok": True,
            "mode": "scopemem",
            "degraded": False,
            "redis": {"connected": False, "memory_count": sum(len(v) for v in self._records.values())},
            "embedding": {"provider": "fake-scopemem", "ok": True},
        }


def test_scopemem_memory_manager_round_trip(monkeypatch):
    monkeypatch.setattr("memory.memory_manager.ScopeMemMemoryService", FakeScopeMemMemoryService)
    manager = MemoryManager()

    written = manager.add_from_dialogue("scope-user", "你好，我是王大爷，我现在住在上海，我比较喜欢舒缓的音乐。", "好的，我记住了。")
    assert len(written) == 3

    identity_hits = manager.retrieve_memory("scope-user", "我是谁", top_k=5)
    assert any(item.content == "用户姓名是王大爷" for item in identity_hits)

    preference_hits = manager.retrieve_memory("scope-user", "我喜欢什么音乐", top_k=5)
    assert any("舒缓的音乐" in item.content for item in preference_hits)

    context = manager.build_memory_context("scope-user", "我喜欢什么音乐", top_k=5)
    assert "舒缓的音乐" in context

    listed = manager.list_memories("scope-user", limit=10)
    assert len(listed) == 3

    status = manager.status()
    assert status["mode"] == "scopemem"
    assert status["available"] is True


def test_memory_manager_selects_backend_from_env(monkeypatch):
    class FakeMem0Service:
        def __init__(self, user_id: str = "default"):
            self.user_id = user_id

        def health_check(self):
            return {"mode": "mem0", "degraded": False, "redis": {}, "embedding": {}}

    class FakeScopeService:
        def __init__(self, user_id: str = "default"):
            self.user_id = user_id

        def health_check(self):
            return {"mode": "scopemem", "degraded": False, "redis": {}, "embedding": {}}

    monkeypatch.setenv("MEMORY_BACKEND", "mem0")
    monkeypatch.setattr("memory.memory_manager.Mem0MemoryService", FakeMem0Service)
    monkeypatch.setattr("memory.memory_manager.ScopeMemMemoryService", FakeScopeService)
    mem0_manager = MemoryManager()
    assert mem0_manager.status()["mode"] == "mem0"

    monkeypatch.setenv("MEMORY_BACKEND", "scopemem")
    scopemem_manager = MemoryManager()
    assert scopemem_manager.status()["mode"] == "scopemem"
