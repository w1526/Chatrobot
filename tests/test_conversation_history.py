from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_conversation_store_filters_by_person_and_time(tmp_path):
    from cognitive_module.services.conversation_store import ConversationStore

    store = ConversationStore(tmp_path / "conversations.db")
    store.create_record(
        person_id="10086:elder_001",
        user_text="早上好",
        assistant_text="早上好，今天感觉怎么样？",
        source="text",
        created_at="2026-06-21T01:00:00Z",
    )
    expected = store.create_record(
        person_id="10086:elder_001",
        user_text="下午想听歌",
        assistant_text="可以，给你放一首舒缓的歌。",
        source="text_stream",
        created_at="2026-06-22T06:30:00Z",
    )
    store.create_record(
        person_id="10086:elder_002",
        user_text="不要出现在查询里",
        assistant_text="好的",
        source="text",
        created_at="2026-06-22T07:00:00Z",
    )

    rows = store.list_records(
        person_id="10086:elder_001",
        start_time="2026-06-22T00:00:00Z",
        end_time="2026-06-22T23:59:59Z",
        order="asc",
    )

    assert [row["record_id"] for row in rows] == [expected["record_id"]]
    assert rows[0]["user_text"] == "下午想听歌"
    assert rows[0]["assistant_text"] == "可以，给你放一首舒缓的歌。"


def test_chat_text_persists_and_history_endpoint_returns_owner_records(monkeypatch, tmp_path):
    import cognitive_module.api.routes as routes
    import cognitive_module.main as main
    from cognitive_module.services.conversation_store import ConversationStore

    store = ConversationStore(tmp_path / "conversations.db")
    monkeypatch.setattr(routes, "CONVERSATION_STORE", store)
    monkeypatch.setattr(main, "CONVERSATION_STORE", store)
    monkeypatch.setattr(routes, "SINGLE_USER_MODE", False)
    monkeypatch.setattr(main, "SINGLE_USER_MODE", False)

    def fake_run(person_id, user_text, units=None, persona=None, emotion_preset=None):
        return {
            "session_id": person_id,
            "user_text": user_text,
            "response": "我记下了。",
            "final_response": "我记下了。",
            "persona": persona or {},
            "intent": "chat",
            "pipeline_wall_ms": 12.3,
        }

    monkeypatch.setattr(routes.chat_graph, "run", fake_run)
    client = TestClient(main.app)

    chat = client.post("/api/chat/text", json={"person_id": "10086:elder_001", "text": "今天胃口不错"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["conversation_record_id"].startswith("conv_")

    history = client.get(
        "/api/chat/history",
        params={
            "person_id": "10086:elder_001",
            "start_time": "2026-01-01T00:00:00Z",
            "end_time": "2026-12-31T23:59:59Z",
            "order": "asc",
        },
    )

    assert history.status_code == 200
    payload = history.json()
    assert payload["ok"] is True
    assert payload["person_id"] == "10086:elder_001"
    assert payload["count"] == 1
    assert payload["items"][0]["record_id"] == body["conversation_record_id"]
    assert payload["items"][0]["user_text"] == "今天胃口不错"
    assert payload["items"][0]["assistant_text"] == "我记下了。"
