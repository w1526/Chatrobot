from test_public_api import DeterministicEmbedder, FakeMemoryLLM


def test_temporal_contract_resolves_relative_time_and_is_retrievable(tmp_path):
    from scopemem import ScopeMemConfig, ScopeMemory

    config = ScopeMemConfig.for_sample("conv", run_dir=tmp_path, embedding_dims=3, profile="balanced")
    memory = ScopeMemory(config=config, llm=FakeMemoryLLM(), embedder=DeterministicEmbedder())

    memory.add(
        [
            {
                "speaker": "Alice",
                "text": "Yesterday I went hiking with Sam.",
                "timestamp": "2023/01/10",
                "session_key": "session_1",
            }
        ],
        parallel=False,
    )

    result = memory.search("When did Alice go hiking?", user_id="Alice_0", top_k=10)

    temporal = [
        item
        for item in result["results"]
        if (item.get("metadata", {}) or {}).get("memory_source") == "temporal_event_contract"
    ]
    assert temporal
    assert temporal[0]["metadata"]["resolved_time"] == "2023/01/09"


def test_entity_set_contract_supports_count_questions(tmp_path):
    from scopemem import ScopeMemConfig, ScopeMemory

    config = ScopeMemConfig.for_sample(
        "conv",
        run_dir=tmp_path,
        embedding_dims=3,
        profile="longmemeval_s",
    )
    memory = ScopeMemory(config=config, llm=FakeMemoryLLM(), embedder=DeterministicEmbedder())
    memory.add(
        [
            {
                "speaker": "Alice",
                "text": "I visited Italy, Canada, and Japan.",
                "timestamp": "2023/01/10",
                "session_key": "session_1",
            }
        ],
        parallel=False,
    )

    answer = memory.answer(
        {"question": "How many countries did Alice visit?", "answer": "3", "category": "count"},
        speaker_1_user_id="Alice_0",
        speaker_2_user_id="Bob_0",
    )

    assert answer["response"] in {"3", "three"}
    assert answer["retrieval_debug"]["intent"]["has_list_signal"]

