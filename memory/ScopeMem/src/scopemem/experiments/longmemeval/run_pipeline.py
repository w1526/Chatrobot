import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scopemem import ScopeMemConfig, ScopeMemory
from scopemem.datasets.longmemeval import (
    build_conversation_item,
    build_judge_prompt,
    build_question_item,
    get_dataset_path,
    load_data,
    safe_id,
    summarize_results,
    true_or_false,
)
from scopemem.experiments.metrics import (
    score_answer,
    subtract_call_counts,
    subtract_token_counts,
    sum_call_counts,
    sum_token_counts,
    summarize_time_fields,
    total_token_counts,
)
from scopemem.llms import ChatClient, get_default_model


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


def conversation_to_messages(conversation_item: dict) -> list[dict]:
    conversation = conversation_item.get("conversation", conversation_item)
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
                }
            )
    return messages


def _sanitize_error_message(value: object) -> str:
    message = str(value)
    for key, secret in __import__("os").environ.items():
        if not secret or len(secret) < 6:
            continue
        if any(marker in key.upper() for marker in ("KEY", "TOKEN", "SECRET")):
            message = message.replace(secret, "<redacted>")
    return message


def _failure_result(*, item: dict, question_id: str, started_at: float, error: Exception) -> dict:
    scores = score_answer(
        question=item.get("question", ""),
        answer=item.get("answer", ""),
        response="",
        llm_score=0,
    )
    return {
        "question_id": question_id,
        "question_type": item.get("question_type", ""),
        "question_date": item.get("question_date", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "response": "",
        "judge_response": "",
        "correct": 0,
        "bleu_score": scores["bleu_score"],
        "f1_score": scores["f1_score"],
        "llm_score": scores["llm_score"],
        "construction_time": 0.0,
        "search_answer_time": 0.0,
        "judge_time": 0.0,
        "elapsed_seconds": time.time() - started_at,
        "status": "failed",
        "error": {
            "type": type(error).__name__,
            "message": _sanitize_error_message(error),
        },
        "add_result": {},
        "stats": {},
        "scope_result": {},
    }


def _worker_status(*, question_id: str, result_path: Path, status: str) -> dict:
    return {
        "question_id": question_id,
        "result_path": str(result_path),
        "status": status,
    }


def _judge_answer(item: dict, generated_answer: str, timeout_s: float) -> tuple[int, str]:
    client = ChatClient(model=get_default_model())
    question_id = str(item.get("question_id", ""))
    prompt = build_judge_prompt(
        item.get("question_type", ""),
        item.get("question", ""),
        item.get("answer", ""),
        generated_answer,
        abstention="abs" in question_id,
    )
    response, _usage = client.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        timeout=timeout_s,
    )
    return (1 if true_or_false(response) else 0), response


def _process_item(payload: dict) -> dict:
    absolute_index = payload["index"]
    item = payload["item"]
    args = payload["args"]
    run_dir = Path(args["run_dir"])
    question_id = str(item.get("question_id") or f"item_{absolute_index}")
    result_path = run_dir / "results" / f"result_{safe_id(question_id)}.json"
    started_at = time.time()

    if args["skip_existing"] and result_path.exists():
        return _worker_status(question_id=question_id, result_path=result_path, status="skipped")

    memory = None
    try:
        config = ScopeMemConfig.for_sample(
            safe_id(question_id),
            run_dir=run_dir,
            sample_index=absolute_index,
            top_k=args["top_k"],
            session_workers=args["session_workers"],
            collection_prefix="scopemem_longmemeval",
            profile=args.get("profile", "longmemeval_s"),
            **(args.get("config_overrides") or {}),
        )
        memory = ScopeMemory.from_config(config)
        memory.reset()
        add_started_at = time.time()
        conversation_item = build_conversation_item(item, granularity=args["add_granularity"])
        add_result = memory.add(
            conversation_to_messages(conversation_item),
            metadata={"speaker_a": "User", "speaker_b": "Assistant"},
            parallel=args["add_granularity"] == "session" and args["session_workers"] > 1,
        )
        construction_time = time.time() - add_started_at

        search_started_at = time.time()
        scope_result = memory.answer(
            build_question_item(item),
            speaker_1_user_id=f"User_{absolute_index}",
            speaker_2_user_id=f"Assistant_{absolute_index}",
        )
        search_answer_time = time.time() - search_started_at
        stats = memory.stats()
    except Exception as error:
        result = _failure_result(item=item, question_id=question_id, started_at=started_at, error=error)
        _write_json(result_path, result)
        return _worker_status(question_id=question_id, result_path=result_path, status="failed")
    finally:
        if memory is not None:
            memory.close()

    judge_started_at = time.time()
    try:
        if args["judge"]:
            correct, judge_response = _judge_answer(item, scope_result.get("response", ""), args["judge_timeout_s"])
        else:
            correct, judge_response = 0, ""
    except Exception as error:
        result = _failure_result(item=item, question_id=question_id, started_at=started_at, error=error)
        result["response"] = scope_result.get("response", "")
        result["scope_result"] = scope_result
        result["construction_time"] = construction_time
        result["search_answer_time"] = search_answer_time
        result["add_result"] = add_result
        result["stats"] = stats
        _write_json(result_path, result)
        return _worker_status(question_id=question_id, result_path=result_path, status="failed")
    judge_time = time.time() - judge_started_at if args["judge"] else 0.0
    scores = score_answer(
        question=item.get("question", ""),
        answer=item.get("answer", ""),
        response=scope_result.get("response", ""),
        llm_score=correct,
    )

    result = {
        "question_id": question_id,
        "question_type": item.get("question_type", ""),
        "question_date": item.get("question_date", ""),
        "question": item.get("question", ""),
        "answer": item.get("answer", ""),
        "response": scope_result.get("response", ""),
        "judge_response": judge_response,
        "correct": correct,
        "bleu_score": scores["bleu_score"],
        "f1_score": scores["f1_score"],
        "llm_score": scores["llm_score"],
        "construction_time": construction_time,
        "search_answer_time": search_answer_time,
        "judge_time": judge_time,
        "elapsed_seconds": time.time() - started_at,
        "status": "completed",
        "add_result": add_result,
        "stats": stats,
        "scope_result": scope_result,
    }
    _write_json(result_path, result)
    return _worker_status(question_id=question_id, result_path=result_path, status="completed")


def _run_ordered(payloads: list[dict], workers: int) -> list[dict]:
    if workers <= 1:
        return [_process_item(payload) for payload in payloads]

    results: list[dict | None] = [None] * len(payloads)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_position = {executor.submit(_process_item, payload): pos for pos, payload in enumerate(payloads)}
        for future in as_completed(future_to_position):
            results[future_to_position[future]] = future.result()
    return list(results)


def _load_worker_results(statuses: list[dict]) -> list[dict]:
    results = []
    for status in statuses:
        result_path = Path(status.get("result_path", ""))
        if result_path.exists():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
            continue
        results.append(
            {
                "question_id": status.get("question_id", ""),
                "question_type": "",
                "question_date": "",
                "question": "",
                "answer": "",
                "response": "",
                "judge_response": "",
                "correct": 0,
                "bleu_score": 0.0,
                "f1_score": 0.0,
                "llm_score": 0.0,
                "construction_time": 0.0,
                "search_answer_time": 0.0,
                "judge_time": 0.0,
                "elapsed_seconds": 0.0,
                "status": "failed",
                "error": {
                    "type": "MissingResultFile",
                    "message": f"Worker result file not found: {result_path}",
                },
                "add_result": {},
                "stats": {},
                "scope_result": {},
            }
        )
    return results


def _status_counts(statuses: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for status in statuses:
        key = str(status.get("status") or "unknown")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _performance_summary(results: list[dict], *, elapsed_seconds: float, args) -> dict:
    add_counts = []
    add_tokens = []
    total_counts = []
    total_tokens = []
    scope_results = []
    for result in results:
        add_result = result.get("add_result") or {}
        stats = result.get("stats") or {}
        add_counts.append(add_result.get("llm_call_counts", {}))
        add_tokens.append(add_result.get("llm_token_counts", {}))
        total_counts.append(stats.get("llm_call_counts", {}))
        total_tokens.append(stats.get("llm_token_counts", {}))
        if result.get("scope_result"):
            scope_results.append(result["scope_result"])

    add_llm_calls_by_stage = sum_call_counts(*add_counts)
    total_llm_calls_by_stage = sum_call_counts(*total_counts)
    search_llm_calls_by_stage = subtract_call_counts(total_llm_calls_by_stage, add_llm_calls_by_stage)
    add_llm_token_counts_by_stage = sum_token_counts(*add_tokens)
    total_llm_token_counts_by_stage = sum_token_counts(*total_tokens)
    search_llm_token_counts_by_stage = subtract_token_counts(total_llm_token_counts_by_stage, add_llm_token_counts_by_stage)

    return {
        "num_items": len(results),
        "elapsed_seconds": elapsed_seconds,
        "workers": args.workers,
        "session_workers": args.session_workers,
        "top_k": args.top_k,
        "judge": not args.no_judge,
        "add_granularity": args.add_granularity,
        "add_llm_calls_by_stage": add_llm_calls_by_stage,
        "add_total_llm_calls": sum(add_llm_calls_by_stage.values()),
        "add_llm_token_counts_by_stage": add_llm_token_counts_by_stage,
        "add_total_llm_tokens": total_token_counts(add_llm_token_counts_by_stage),
        "add_wall_time_s": round(sum(float(result.get("construction_time", 0.0) or 0.0) for result in results), 4),
        "search_llm_calls_by_stage": search_llm_calls_by_stage,
        "search_total_llm_calls": sum(search_llm_calls_by_stage.values()),
        "search_llm_token_counts_by_stage": search_llm_token_counts_by_stage,
        "search_total_llm_tokens": total_token_counts(search_llm_token_counts_by_stage),
        "search_wall_time_s": round(sum(float(result.get("search_answer_time", 0.0) or 0.0) for result in results), 4),
        "judge_wall_time_s": round(sum(float(result.get("judge_time", 0.0) or 0.0) for result in results), 4),
        "time_stats": summarize_time_fields(
            scope_results,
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
    parser = argparse.ArgumentParser(description="Run ScopeMem on LongMemEval")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", default=str(Path.cwd() / "runs"))
    parser.add_argument("--run-name", default=f"longmemeval_{_timestamp()}")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--session-workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--add-granularity", choices=["session", "turn"], default="session")
    parser.add_argument("--profile", default="longmemeval_s")
    parser.add_argument("--judge-timeout-s", type=float, default=60.0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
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
    data = load_data(dataset_path)
    selected = data[args.start_index :]
    if args.limit is not None:
        selected = selected[: args.limit]

    worker_args = {
        "run_dir": str(run_dir),
        "top_k": args.top_k,
        "session_workers": args.session_workers,
        "add_granularity": args.add_granularity,
        "judge": not args.no_judge,
        "judge_timeout_s": args.judge_timeout_s,
        "skip_existing": not args.no_skip_existing,
        "profile": args.profile,
        "config_overrides": _parse_config_overrides(args.config_overrides_json),
    }
    payloads = [
        {"index": args.start_index + offset, "item": item, "args": worker_args}
        for offset, item in enumerate(selected)
    ]
    started_at = time.time()
    worker_statuses = _run_ordered(payloads, args.workers)
    results = _load_worker_results(worker_statuses)
    elapsed_seconds = time.time() - started_at
    summary = summarize_results(results)

    results_dir = run_dir / "results"
    _write_json(results_dir / "longmemeval_results.json", results)
    _write_json(results_dir / "worker_statuses.json", worker_statuses)
    _write_json(results_dir / "longmemeval_scores_summary.json", summary)
    performance = _performance_summary(results, elapsed_seconds=elapsed_seconds, args=args)
    performance["worker_status_counts"] = _status_counts(worker_statuses)
    _write_json(results_dir / "performance_summary.json", performance)
    _write_json(
        run_dir / "run_meta.json",
        {
            "dataset": str(dataset_path),
            "run_name": args.run_name,
            "workers": args.workers,
            "session_workers": args.session_workers,
            "top_k": args.top_k,
            "limit": args.limit,
            "start_index": args.start_index,
            "judge": not args.no_judge,
            "add_granularity": args.add_granularity,
            "profile": args.profile,
            "config_overrides": worker_args["config_overrides"],
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
