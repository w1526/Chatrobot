from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from memory.memory_manager import MemoryManager  # noqa: E402


def test_scopemem_adapter_imports_without_external_checkout():
    import memory.scopemem_memory as scopemem_memory

    assert hasattr(scopemem_memory, "ScopeMemMemoryService")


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
