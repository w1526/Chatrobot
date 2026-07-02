def test_config_uses_scopemem_environment_and_profiles(tmp_path, monkeypatch):
    from scopemem import ScopeMemConfig

    monkeypatch.setenv("SCOPEMEM_LLM_PROVIDER", "openai")
    monkeypatch.setenv("SCOPEMEM_MODEL", "gpt-test")
    monkeypatch.setenv("SCOPEMEM_TIMEOUT", "42")
    monkeypatch.setenv("SCOPEMEM_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("SCOPEMEM_EMBEDDING_MODEL", "nomic-embed-text:test")
    monkeypatch.setenv("SCOPEMEM_EMBEDDING_DIMS", "768")

    balanced = ScopeMemConfig.for_sample("sample-1", run_dir=tmp_path, profile="balanced")
    longmemeval = ScopeMemConfig.for_sample("sample-2", run_dir=tmp_path, profile="longmemeval_s")
    full = ScopeMemConfig.for_sample("sample-3", run_dir=tmp_path, profile="full")

    assert balanced.llm_provider == "openai"
    assert balanced.llm_model == "gpt-test"
    assert balanced.answer_timeout_s == 42.0
    assert balanced.embedding_provider == "ollama"
    assert balanced.embedding_model == "nomic-embed-text:test"
    assert balanced.embedding_dims == 768
    assert balanced.collection_name == "scopemem_sample_1"
    assert balanced.enable_canonical_reflection
    assert balanced.enable_temporal_event_contract
    assert not balanced.enable_search_ready_reflection
    assert longmemeval.enable_light_aggregation
    assert not longmemeval.enable_canonical_reflection
    assert full.enable_search_ready_reflection
    assert full.enable_contradiction_guard_reflection


def test_config_rejects_unknown_profile(tmp_path):
    from scopemem import ScopeMemConfig

    try:
        ScopeMemConfig.for_sample("sample-1", run_dir=tmp_path, profile="unknown")
    except ValueError as exc:
        assert "Unknown ScopeMem profile" in str(exc)
    else:
        raise AssertionError("unknown profile should fail")


def test_ablation_variants_are_scopemem_config_overrides():
    import json

    from scopemem.experiments.ablation_configs import select_ablation_variants

    variants = select_ablation_variants(group="construction")
    names = [variant.name for variant in variants]

    assert names == [
        "joint_session_only",
        "episodic_only",
        "reflection_only",
        "reflection_contracts",
        "full_reflection_contracts",
    ]
    assert variants[0].config_overrides["store_episodic_chunks"] is False
    assert variants[-1].config_overrides["enable_search_ready_reflection"] is True
    serialized = json.dumps([variant.to_dict() for variant in variants])
    for forbidden in ("M" + "EMZERO", "me" + "m0"):
        assert forbidden not in serialized
