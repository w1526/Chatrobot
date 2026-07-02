class DeterministicEmbedder:
    dims = 3

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "hiking" in lowered:
            return [1.0, 0.0, 0.0]
        if "cooking" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class FakeMemoryLLM:
    def __init__(self):
        self.call_counts = {}
        self.token_counts = {}
        self.review_calls = 0

    def extract_session_memories(self, *, speaker_a, speaker_b, timestamp, session_key, chats):
        memories = []
        for chat in chats:
            text = chat.get("text") or chat.get("content") or ""
            speaker = chat.get("speaker") or speaker_a
            if "hiking" in text.lower():
                memories.append(
                    {
                        "speaker": speaker,
                        "text": f"{speaker} likes hiking.",
                        "kind": "preference",
                        "topic": "hiking",
                        "confidence": 0.9,
                    }
                )
            if "cooking" in text.lower():
                memories.append(
                    {
                        "speaker": speaker,
                        "text": f"{speaker} likes cooking.",
                        "kind": "preference",
                        "topic": "cooking",
                        "confidence": 0.9,
                    }
                )
        return memories

    def reflect(self, *, stage, speaker_a, speaker_b, source_memories):
        return []

    def answer(self, *, question, speaker_1_memories, speaker_2_memories, context=None):
        joined = " ".join(item["memory"] for item in speaker_1_memories + speaker_2_memories).lower()
        if "hiking" in joined and "like" in question.lower():
            return "hiking"
        return "N/A"

    def review(self, *, question, draft_answer, speaker_1_memories, speaker_2_memories):
        self.review_calls += 1
        return draft_answer, "supported"


class SimilarHikingLLM(FakeMemoryLLM):
    def extract_session_memories(self, *, speaker_a, speaker_b, timestamp, session_key, chats):
        memories = []
        for chat in chats:
            text = chat.get("text") or ""
            speaker = chat.get("speaker") or speaker_a
            if "raven" in text.lower():
                memories.append({"speaker": speaker, "text": f"{speaker} likes hiking near Raven Lake.", "kind": "preference"})
            if "summit" in text.lower():
                memories.append({"speaker": speaker, "text": f"{speaker} likes hiking near Summit Ridge.", "kind": "preference"})
        return memories


def _dedupe_config(tmp_path, *, replace_similar_on_add: bool):
    from scopemem import ScopeMemConfig

    return ScopeMemConfig.for_sample(
        "conv",
        run_dir=tmp_path,
        embedding_dims=3,
        profile="longmemeval_s",
        store_episodic_chunks=False,
        enable_temporal_event_contract=False,
        enable_commonsense_alias_contract=False,
        enable_entity_set_count_contract=False,
        replace_similar_on_add=replace_similar_on_add,
        replace_similarity_threshold=0.95,
    )


def test_scope_memory_exposes_only_clean_memory_interface(tmp_path):
    from scopemem import ScopeMemConfig, ScopeMemory

    config = ScopeMemConfig.for_sample("conv", run_dir=tmp_path, embedding_dims=3, profile="balanced")
    memory = ScopeMemory(config=config, llm=FakeMemoryLLM(), embedder=DeterministicEmbedder())

    assert callable(memory.add)
    assert callable(memory.search)
    assert callable(memory.answer)
    assert callable(memory.reset)
    assert callable(memory.close)
    assert callable(memory.stats)
    public_methods = {name for name in dir(memory) if not name.startswith("_") and callable(getattr(memory, name))}
    assert {"add", "search", "answer", "reset", "close", "stats"}.issubset(public_methods)


def test_add_search_answer_round_trip_uses_unified_schema(tmp_path):
    from scopemem import ScopeMemConfig, ScopeMemory

    config = ScopeMemConfig.for_sample("conv", run_dir=tmp_path, embedding_dims=3, profile="balanced")
    memory = ScopeMemory(config=config, llm=FakeMemoryLLM(), embedder=DeterministicEmbedder())
    messages = [
        {
            "speaker": "Alice",
            "text": "I like hiking.",
            "timestamp": "2023/01/01",
            "session_key": "session_1",
            "dia_id": "d1",
        },
        {
            "speaker": "Bob",
            "text": "I like cooking.",
            "timestamp": "2023/01/02",
            "session_key": "session_2",
            "dia_id": "d2",
        },
    ]

    add_result = memory.add(messages, parallel=True)
    search_result = memory.search("What does Alice like?", user_id="Alice_0", top_k=5)
    answer_result = memory.answer(
        {"question": "What does Alice like?", "answer": "hiking", "category": 1, "evidence": ["d1"]},
        speaker_1_user_id="Alice_0",
        speaker_2_user_id="Bob_0",
    )

    assert add_result["sessions_processed"] == 2
    assert add_result["num_memories"] >= 2
    assert search_result["results"][0]["memory"] == "Alice likes hiking."
    assert answer_result["response"] == "hiking"
    assert answer_result["speaker_1_memories"][0]["memory"] == "Alice likes hiking."
    assert answer_result["retrieval_debug"]["query_mode"] == "local"
    assert answer_result["retrieval_debug"]["review_mode"] in {"gate", "skipped_supported", "disabled"}


def test_add_keeps_similar_memories_by_default(tmp_path):
    from scopemem import ScopeMemory

    config = _dedupe_config(tmp_path, replace_similar_on_add=False)
    memory = ScopeMemory(config=config, llm=SimilarHikingLLM(), embedder=DeterministicEmbedder())

    memory.add([{"speaker": "Alice", "text": "I like hiking near Raven Lake.", "session_key": "s1"}], parallel=False)
    memory.add([{"speaker": "Alice", "text": "I like hiking near Summit Ridge.", "session_key": "s2"}], parallel=False)

    records = memory.repository.list_memories(user_id="Alice_0")
    assert [record["memory"] for record in records] == [
        "Alice likes hiking near Raven Lake.",
        "Alice likes hiking near Summit Ridge.",
    ]


def test_add_replaces_very_similar_memory_when_enabled(tmp_path):
    from scopemem import ScopeMemory

    config = _dedupe_config(tmp_path, replace_similar_on_add=True)
    memory = ScopeMemory(config=config, llm=SimilarHikingLLM(), embedder=DeterministicEmbedder())

    memory.add([{"speaker": "Alice", "text": "I like hiking near Raven Lake.", "timestamp": "2026-01-01", "session_key": "s1"}], parallel=False)
    first_record = memory.repository.list_memories(user_id="Alice_0")[0]
    memory.add([{"speaker": "Alice", "text": "I like hiking near Summit Ridge.", "timestamp": "2026-01-02", "session_key": "s2"}], parallel=False)

    records = memory.repository.list_memories(user_id="Alice_0")
    assert len(records) == 1
    assert records[0]["id"] == first_record["id"]
    assert records[0]["created_at"] == first_record["created_at"]
    assert records[0]["updated_at"]
    assert records[0]["memory"] == "Alice likes hiking near Summit Ridge."
    assert records[0]["metadata"]["timestamp"] == "2026-01-02"
