import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scopemem import ScopeMemConfig, ScopeMemory
from scopemem.datasets.locomo import get_dataset_path, iter_samples, load_data
from scopemem.experiments.metrics import (
    judge_locomo_answer,
    score_answer,
    subtract_call_counts,
    subtract_token_counts,
    sum_call_counts,
    sum_token_counts,
    summarize_score_items,
    summarize_time_fields,
    total_token_counts,
)


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_config_overrides(raw_value: str | None) -> dict:
    if not raw_value:
        return {}
    value = raw_value.strip()
    if value.startswith("{"):
        payload = json.loads(value)
    else:
        payload = json.loads(Path(value).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config overrides must be a JSON object")
    return payload


def conversation_to_messages(conversation: dict) -> list[dict]:
    messages = []
    session_keys = [
        key
        for key in conversation
        if key.startswith("session_") and not key.endswith("_date_time") and not key.endswith("_summary")
    ]
    session_keys.sort(key=lambda key: int(key.split("_")[1]) if key.split("_")[-1].isdigit() else 10**9)
    for key in session_keys:
        timestamp = conversation.get(f"{key}_date_time", "")
        for offset, chat in enumerate(conversation.get(key, []), start=1):
            messages.append(
                {
                    "speaker": chat.get("speaker", ""),
                    "text": chat.get("text") or chat.get("content") or "",
                    "timestamp": timestamp,
                    "session_key": key,
                    "dia_id": chat.get("dia_id") or f"{key}_{offset}",
                    "has_visual_hint": bool(chat.get("has_visual_hint") or chat.get("image") or chat.get("image_path")),
                }
            )
    return messages


def _process_sample(payload: dict) -> dict:
    index = payload["index"]
    sample = payload["sample"]
    args = payload["args"]
    run_dir = Path(args["run_dir"])
    result_path = run_dir / "results" / f"sample_{sample.sample_id}.json"

    if args["skip_existing"] and result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    config = ScopeMemConfig.for_sample(
        sample.sample_id,
        run_dir=run_dir,
        sample_index=index,
        top_k=args["top_k"],
        session_workers=args["session_workers"],
        profile=args.get("profile", "balanced"),
        **(args.get("config_overrides") or {}),
    )
    memory = ScopeMemory.from_config(config)
    speaker_a = sample.conversation["speaker_a"]
    speaker_b = sample.conversation["speaker_b"]
    speaker_a_user_id = f"{speaker_a}_{index}"
    speaker_b_user_id = f"{speaker_b}_{index}"

    started_at = time.time()
    add_result = None
    qa_results = []
    try:
        if args["stage"] in {"add", "full"}:
            if hasattr(memory, "reset"):
                memory.reset()
            add_result = memory.add(
                conversation_to_messages(sample.conversation),
                metadata={"speaker_a": speaker_a, "speaker_b": speaker_b},
                parallel=args["session_workers"] > 1,
            )

        if args["stage"] in {"search", "full"}:
            for question in sample.qa:
                qa_result = memory.answer(
                    question,
                    speaker_1_user_id=speaker_a_user_id,
                    speaker_2_user_id=speaker_b_user_id,
                )
                if args["judge"]:
                    correct, judge_response = judge_locomo_answer(
                        qa_result.get("question", ""),
                        qa_result.get("answer", ""),
                        qa_result.get("response", ""),
                        timeout_s=args["judge_timeout_s"],
                    )
                else:
                    correct, judge_response = 0, ""
                scores = score_answer(
                    question=qa_result.get("question", ""),
                    answer=qa_result.get("answer", ""),
                    response=qa_result.get("response", ""),
                    llm_score=correct,
                )
                qa_result.update(
                    {
                        "bleu_score": scores["bleu_score"],
                        "f1_score": scores["f1_score"],
                        "llm_score": scores["llm_score"],
                        "correct": correct,
                        "judge_response": judge_response,
                    }
                )
                qa_results.append(qa_result)
    finally:
        memory.close()

    result = {
        "sample_id": sample.sample_id,
        "stage": args["stage"],
        "add_result": add_result,
        "qa_results": qa_results,
        "elapsed_seconds": time.time() - started_at,
        "stats": memory.stats(),
    }
    _write_json(result_path, result)
    return result


def _run_ordered(payloads: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [_process_sample(payload) for payload in payloads]

    results: list[dict | None] = [None] * len(payloads)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_position = {executor.submit(_process_sample, payload): pos for pos, payload in enumerate(payloads)}
        for future in as_completed(future_to_position):
            results[future_to_position[future]] = future.result()
    return list(results)


def _score_summary(results: list[dict]) -> dict:
    items = []
    for result in results:
        sample_id = result.get("sample_id", "")
        for qa_result in result.get("qa_results", []):
            scores = score_answer(
                question=qa_result.get("question", ""),
                answer=qa_result.get("answer", ""),
                response=qa_result.get("response", ""),
                llm_score=qa_result.get("llm_score", qa_result.get("correct", 0)),
            )
            items.append(
                {
                    "sample_id": sample_id,
                    "category": str(qa_result.get("category", "unknown")),
                    "question": scores["question"],
                    "answer": scores["answer"],
                    "response": scores["response"],
                    "bleu_score": qa_result.get("bleu_score", scores["bleu_score"]),
                    "f1_score": qa_result.get("f1_score", scores["f1_score"]),
                    "llm_score": qa_result.get("llm_score", scores["llm_score"]),
                }
            )
    return summarize_score_items(
        items,
        group_field="category",
        group_output_name="category_scores",
        sample_field="sample_id",
    )


def _performance_summary(results: list[dict], *, elapsed_seconds: float, args) -> dict:
    add_counts = []
    add_tokens = []
    total_counts = []
    total_tokens = []
    qa_results = []
    add_wall_time_s = 0.0
    for result in results:
        add_result = result.get("add_result") or {}
        stats = result.get("stats") or {}
        add_counts.append(add_result.get("llm_call_counts", {}))
        add_tokens.append(add_result.get("llm_token_counts", {}))
        total_counts.append(stats.get("llm_call_counts", {}))
        total_tokens.append(stats.get("llm_token_counts", {}))
        add_wall_time_s += float(add_result.get("construction_time", 0.0) or 0.0)
        qa_results.extend(result.get("qa_results", []))

    add_llm_calls_by_stage = sum_call_counts(*add_counts)
    total_llm_calls_by_stage = sum_call_counts(*total_counts)
    search_llm_calls_by_stage = subtract_call_counts(total_llm_calls_by_stage, add_llm_calls_by_stage)
    add_llm_token_counts_by_stage = sum_token_counts(*add_tokens)
    total_llm_token_counts_by_stage = sum_token_counts(*total_tokens)
    search_llm_token_counts_by_stage = subtract_token_counts(total_llm_token_counts_by_stage, add_llm_token_counts_by_stage)

    return {
        "num_samples": len(results),
        "num_questions": len(qa_results),
        "elapsed_seconds": elapsed_seconds,
        "stage": args.stage,
        "workers": args.workers,
        "session_workers": args.session_workers,
        "top_k": args.top_k,
        "judge": not args.no_judge,
        "exclude_category5": True,
        "add_llm_calls_by_stage": add_llm_calls_by_stage,
        "add_total_llm_calls": sum(add_llm_calls_by_stage.values()),
        "add_llm_token_counts_by_stage": add_llm_token_counts_by_stage,
        "add_total_llm_tokens": total_token_counts(add_llm_token_counts_by_stage),
        "add_wall_time_s": round(add_wall_time_s, 4),
        "search_llm_calls_by_stage": search_llm_calls_by_stage,
        "search_total_llm_calls": sum(search_llm_calls_by_stage.values()),
        "search_llm_token_counts_by_stage": search_llm_token_counts_by_stage,
        "search_total_llm_tokens": total_token_counts(search_llm_token_counts_by_stage),
        "search_wall_time_s": round(sum(float(item.get("question_total_time", 0.0) or 0.0) for item in qa_results), 4),
        "time_stats": summarize_time_fields(
            qa_results,
            [
                "speaker_1_memory_time",
                "speaker_2_memory_time",
                "query_variant_time",
                "evidence_selection_time",
                "response_time",
                "review_time",
                "total_llm_time",
                "question_total_time",
            ],
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ScopeMem on LoCoMo")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", default=str(Path.cwd() / "runs"))
    parser.add_argument("--run-name", default=f"locomo_{_timestamp()}")
    parser.add_argument("--stage", choices=["add", "search", "full"], default="full")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--session-workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--judge-timeout-s", type=float, default=60.0)
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--profile", default="balanced")
    parser.add_argument(
        "--config-overrides-json",
        default=None,
        help="JSON object or JSON file path with ScopeMemConfig override fields.",
    )
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    run_dir = Path(args.output_dir) / args.run_name
    dataset_path = get_dataset_path(args.dataset)
    samples = list(iter_samples(load_data(dataset_path)))[args.start_index :]
    if args.limit is not None:
        samples = samples[: args.limit]

    worker_args = {
        "run_dir": str(run_dir),
        "stage": args.stage,
        "top_k": args.top_k,
        "session_workers": args.session_workers,
        "judge": not args.no_judge,
        "judge_timeout_s": args.judge_timeout_s,
        "skip_existing": not args.no_skip_existing,
        "profile": args.profile,
        "config_overrides": _parse_config_overrides(args.config_overrides_json),
    }
    payloads = [
        {"index": args.start_index + offset, "sample": sample, "args": worker_args}
        for offset, sample in enumerate(samples)
    ]
    started_at = time.time()
    results = _run_ordered(payloads, args.workers)
    elapsed_seconds = time.time() - started_at
    score_summary = _score_summary(results)

    results_dir = run_dir / "results"
    _write_json(results_dir / "locomo_results.json", results)
    _write_json(results_dir / "locomo_scores_summary.json", score_summary)
    _write_json(results_dir / "performance_summary.json", _performance_summary(results, elapsed_seconds=elapsed_seconds, args=args))
    _write_json(
        run_dir / "run_meta.json",
        {
            "dataset": str(dataset_path),
            "run_name": args.run_name,
            "stage": args.stage,
            "workers": args.workers,
            "session_workers": args.session_workers,
            "top_k": args.top_k,
            "limit": args.limit,
            "start_index": args.start_index,
            "judge": not args.no_judge,
            "exclude_category5": True,
            "profile": args.profile,
            "config_overrides": worker_args["config_overrides"],
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "num_samples": len(results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
