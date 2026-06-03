from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from scopemem.experiments.ablation_configs import (
    AblationVariant,
    available_ablation_groups,
    available_ablation_variants,
    select_ablation_variants,
)
from scopemem.experiments.locomo import run_pipeline as locomo_runner
from scopemem.experiments.longmemeval import run_pipeline as longmemeval_runner


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json_if_exists(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _print_variants(group: str) -> None:
    payload = {
        "groups": {
            group_name: [variant.to_dict() for variant in available_ablation_variants(group_name)]
            for group_name in available_ablation_groups()
        }
    }
    if group != "all":
        payload = {"variants": [variant.to_dict() for variant in available_ablation_variants(group)]}
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _append_option(argv: list[str], option: str, value: object | None) -> None:
    if value is not None:
        argv.extend([option, str(value)])


def _runner_argv(args: argparse.Namespace, variant: AblationVariant, variant_run_name: str) -> list[str]:
    argv: list[str] = [
        "--output-dir",
        str(Path(args.output_dir) / args.run_name / "variants"),
        "--run-name",
        variant_run_name,
        "--workers",
        str(args.workers),
        "--session-workers",
        str(args.session_workers),
        "--top-k",
        str(args.top_k),
        "--profile",
        variant.profile,
        "--config-overrides-json",
        json.dumps(variant.config_overrides, sort_keys=True),
    ]
    _append_option(argv, "--dataset", args.dataset)
    _append_option(argv, "--limit", args.limit)
    _append_option(argv, "--start-index", args.start_index)
    _append_option(argv, "--judge-timeout-s", args.judge_timeout_s)
    if args.no_judge:
        argv.append("--no-judge")
    if args.no_skip_existing:
        argv.append("--no-skip-existing")

    if args.benchmark == "locomo":
        argv.extend(["--stage", args.stage])
    else:
        argv.extend(["--add-granularity", args.add_granularity])
    return argv


def _variant_result_paths(args: argparse.Namespace, variant: AblationVariant) -> dict[str, str]:
    variant_dir = Path(args.output_dir) / args.run_name / "variants" / variant.name
    results_dir = variant_dir / "results"
    score_file = "locomo_scores_summary.json" if args.benchmark == "locomo" else "longmemeval_scores_summary.json"
    aggregate_file = "locomo_results.json" if args.benchmark == "locomo" else "longmemeval_results.json"
    return {
        "variant_dir": str(variant_dir),
        "run_meta": str(variant_dir / "run_meta.json"),
        "ablation_config": str(variant_dir / "ablation_config.json"),
        "aggregate_results": str(results_dir / aggregate_file),
        "score_summary": str(results_dir / score_file),
        "performance_summary": str(results_dir / "performance_summary.json"),
    }


def _write_variant_config(args: argparse.Namespace, variant: AblationVariant, runner_argv: list[str]) -> None:
    paths = _variant_result_paths(args, variant)
    _write_json(
        Path(paths["ablation_config"]),
        {
            "benchmark": args.benchmark,
            "variant": variant.to_dict(),
            "runner_argv": runner_argv,
        },
    )


def _run_variant(args: argparse.Namespace, variant: AblationVariant) -> dict[str, Any]:
    runner_argv = _runner_argv(args, variant, variant.name)
    _write_variant_config(args, variant, runner_argv)
    started_at = time.time()
    if args.benchmark == "locomo":
        locomo_runner.main(runner_argv)
    else:
        longmemeval_runner.main(runner_argv)
    elapsed_seconds = time.time() - started_at

    paths = _variant_result_paths(args, variant)
    score_summary = _read_json_if_exists(Path(paths["score_summary"])) or {}
    performance = _read_json_if_exists(Path(paths["performance_summary"])) or {}
    return {
        "variant": variant.to_dict(),
        "elapsed_seconds": elapsed_seconds,
        "paths": paths,
        "overall_scores": score_summary.get("overall_scores", {}),
        "sample_average_scores": score_summary.get("sample_average_scores", {}),
        "question_average_scores": score_summary.get("question_average_scores", {}),
        "add_total_llm_calls": performance.get("add_total_llm_calls"),
        "search_total_llm_calls": performance.get("search_total_llm_calls"),
        "add_total_llm_tokens": performance.get("add_total_llm_tokens"),
        "search_total_llm_tokens": performance.get("search_total_llm_tokens"),
        "add_wall_time_s": performance.get("add_wall_time_s"),
        "search_wall_time_s": performance.get("search_wall_time_s"),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run ScopeMem ablation variants on a benchmark")
    parser.add_argument("benchmark", choices=["locomo", "longmemeval"])
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--output-dir", default=str(Path.cwd() / "runs"))
    parser.add_argument("--run-name", default=f"ablation_{_timestamp()}")
    parser.add_argument("--ablation-group", choices=available_ablation_groups(), default="construction")
    parser.add_argument("--variant-names", default=None, help="Comma-separated variant names. Defaults to the full group.")
    parser.add_argument("--list-variants", action="store_true", help="Print available ablation variants and exit.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--session-workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stage", choices=["add", "search", "full"], default="full")
    parser.add_argument("--add-granularity", choices=["session", "turn"], default="session")
    parser.add_argument("--judge-timeout-s", type=float, default=60.0)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.list_variants:
        _print_variants(args.ablation_group)
        return

    variants = select_ablation_variants(args.variant_names, group=args.ablation_group)
    run_dir = Path(args.output_dir) / args.run_name
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "benchmark": args.benchmark,
        "dataset": args.dataset,
        "run_name": args.run_name,
        "ablation_group": args.ablation_group,
        "variant_names": [variant.name for variant in variants],
        "parameters": {
            "workers": args.workers,
            "session_workers": args.session_workers,
            "top_k": args.top_k,
            "limit": args.limit,
            "start_index": args.start_index,
            "stage": args.stage if args.benchmark == "locomo" else None,
            "add_granularity": args.add_granularity if args.benchmark == "longmemeval" else None,
            "judge": not args.no_judge,
        },
        "command": sys.argv if argv is None else list(argv),
        "variants": [variant.to_dict() for variant in variants],
    }
    _write_json(run_dir / "run_meta.json", manifest)

    summary_entries = []
    for variant in variants:
        summary_entries.append(_run_variant(args, variant))

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "benchmark": args.benchmark,
        "run_name": args.run_name,
        "ablation_group": args.ablation_group,
        "variants": summary_entries,
    }
    _write_json(run_dir / "results" / "ablation_summary.json", summary)
    print(json.dumps({"run_dir": str(run_dir), "variants": [item["variant"]["name"] for item in summary_entries]}, indent=2))


if __name__ == "__main__":
    main()
