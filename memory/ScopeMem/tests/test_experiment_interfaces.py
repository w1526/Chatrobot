def test_locomo_runner_uses_unified_scope_memory_api(monkeypatch, tmp_path):
    from scopemem.experiments.locomo import run_pipeline

    calls = []

    class FakeScopeMemory:
        @classmethod
        def from_config(cls, config):
            return cls()

        def add(self, messages, **kwargs):
            calls.append(("add", messages, kwargs))
            return {"construction_time": 0.0, "num_memories": len(messages)}

        def answer(self, question, **kwargs):
            calls.append(("answer", question, kwargs))
            return {
                "question": question["question"],
                "answer": question["answer"],
                "category": question["category"],
                "response": question["answer"],
                "speaker_1_memory_time": 0.0,
                "speaker_2_memory_time": 0.0,
                "query_variant_time": 0.0,
                "evidence_selection_time": 0.0,
                "response_time": 0.0,
                "review_time": 0.0,
                "total_llm_time": 0.0,
                "question_total_time": 0.0,
            }

        def close(self):
            calls.append(("close", None, None))

        def stats(self):
            return {"llm_call_counts": {}, "llm_token_counts": {}}

    sample = type(
        "Sample",
        (),
        {
            "sample_id": "conv",
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1_date_time": "2023/01/01",
                "session_1": [{"speaker": "Alice", "text": "I like hiking.", "dia_id": "d1"}],
            },
            "qa": [{"question": "What?", "answer": "hiking", "category": 1}],
        },
    )()

    monkeypatch.setattr(run_pipeline, "ScopeMemory", FakeScopeMemory)
    result = run_pipeline._process_sample(
        {
            "index": 0,
            "sample": sample,
            "args": {
                "run_dir": str(tmp_path),
                "stage": "full",
                "top_k": 30,
                "session_workers": 1,
                "judge": False,
                "judge_timeout_s": 1.0,
                "skip_existing": False,
                "profile": "balanced",
            },
        }
    )

    assert [item[0] for item in calls] == ["add", "answer", "close"]
    assert calls[0][1][0]["session_key"] == "session_1"
    assert result["qa_results"][0]["response"] == "hiking"


def test_dataset_defaults_are_release_root_relative():
    from scopemem.datasets.locomo import DEFAULT_LOCOMO_DATASET_PATH
    from scopemem.datasets.longmemeval import DEFAULT_LONGMEMEVAL_DATASET_PATH

    paths = [DEFAULT_LOCOMO_DATASET_PATH, DEFAULT_LONGMEMEVAL_DATASET_PATH]
    assert all(path.startswith("datasets/") for path in paths)
    assert all(len(path.split("/")) == 2 for path in paths)


def test_locomo_runner_forwards_config_overrides(monkeypatch, tmp_path):
    from scopemem.experiments.locomo import run_pipeline

    captured = {}

    class FakeConfig:
        @classmethod
        def for_sample(cls, sample_id, **kwargs):
            captured["sample_id"] = sample_id
            captured.update(kwargs)
            return {"sample_id": sample_id, **kwargs}

    class FakeScopeMemory:
        @classmethod
        def from_config(cls, config):
            captured["config"] = config
            return cls()

        def reset(self):
            captured["reset"] = True

        def add(self, messages, **kwargs):
            return {"construction_time": 0.0, "num_memories": len(messages)}

        def answer(self, question, **kwargs):
            return {
                "question": question["question"],
                "answer": question["answer"],
                "category": question["category"],
                "response": question["answer"],
            }

        def close(self):
            pass

        def stats(self):
            return {"llm_call_counts": {}, "llm_token_counts": {}}

    sample = type(
        "Sample",
        (),
        {
            "sample_id": "conv",
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1_date_time": "2023/01/01",
                "session_1": [{"speaker": "Alice", "text": "I like hiking.", "dia_id": "d1"}],
            },
            "qa": [{"question": "What?", "answer": "hiking", "category": 1}],
        },
    )()

    monkeypatch.setattr(run_pipeline, "ScopeMemConfig", FakeConfig)
    monkeypatch.setattr(run_pipeline, "ScopeMemory", FakeScopeMemory)
    run_pipeline._process_sample(
        {
            "index": 0,
            "sample": sample,
            "args": {
                "run_dir": str(tmp_path),
                "stage": "full",
                "top_k": 30,
                "session_workers": 1,
                "judge": False,
                "judge_timeout_s": 1.0,
                "skip_existing": False,
                "profile": "balanced",
                "config_overrides": {"enable_query_variants": False},
            },
        }
    )

    assert captured["enable_query_variants"] is False
    assert captured["config"]["enable_query_variants"] is False


def test_ablation_runner_uses_variant_configs(monkeypatch, tmp_path):
    import json

    from scopemem.experiments import run_ablation

    calls = []

    def fake_locomo_main(argv):
        calls.append(list(argv))

    monkeypatch.setattr(run_ablation.locomo_runner, "main", fake_locomo_main)
    run_ablation.main(
        [
            "locomo",
            "--output-dir",
            str(tmp_path),
            "--run-name",
            "abl",
            "--variant-names",
            "joint_session_only,retrieval_plain",
            "--limit",
            "1",
            "--no-judge",
        ]
    )

    assert len(calls) == 2
    first_overrides = json.loads(calls[0][calls[0].index("--config-overrides-json") + 1])
    second_overrides = json.loads(calls[1][calls[1].index("--config-overrides-json") + 1])
    assert first_overrides["store_episodic_chunks"] is False
    assert second_overrides["enable_query_variants"] is False
    assert (tmp_path / "abl" / "run_meta.json").exists()
    assert (tmp_path / "abl" / "variants" / "joint_session_only" / "ablation_config.json").exists()
