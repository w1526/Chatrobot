#!/usr/bin/env python
import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scopemem import ScopeMemConfig, ScopeMemory


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a tiny ScopeMem end-to-end smoke test with Ollama.")
    parser.add_argument("--run-dir", default="runs/ollama_smoke")
    parser.add_argument("--llm-model", default=os.getenv("SCOPEMEM_MODEL", "gemma4:latest"))
    parser.add_argument("--embedding-model", default=os.getenv("SCOPEMEM_EMBEDDING_MODEL", "nomic-embed-text:latest"))
    parser.add_argument("--embedding-dims", type=int, default=int(os.getenv("SCOPEMEM_EMBEDDING_DIMS", "768")))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("SCOPEMEM_TIMEOUT", "180")))
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    os.environ.setdefault("SCOPEMEM_LLM_PROVIDER", "ollama")
    os.environ.setdefault("SCOPEMEM_EMBEDDING_PROVIDER", "ollama")

    config = ScopeMemConfig.for_sample(
        "ollama_smoke",
        run_dir=args.run_dir,
        sample_index=0,
        profile="longmemeval_s",
        top_k=8,
        session_workers=1,
        llm_provider="ollama",
        llm_model=args.llm_model,
        embedding_provider="ollama",
        embedding_model=args.embedding_model,
        embedding_dims=args.embedding_dims,
        answer_timeout_s=args.timeout,
        enable_answer_review=False,
    )

    memory = ScopeMemory.from_config(config)
    try:
        memory.reset()
        add_result = memory.add(
            [
                {
                    "speaker": "Alice",
                    "text": "My favorite trail is Raven Lake.",
                    "timestamp": "2026-05-06",
                    "session_key": "session_1",
                    "dia_id": "smoke_1",
                },
                {
                    "speaker": "Bob",
                    "text": "I will remember that Raven Lake is your favorite trail.",
                    "timestamp": "2026-05-06",
                    "session_key": "session_1",
                    "dia_id": "smoke_2",
                },
            ],
            metadata={"speaker_a": "Alice", "speaker_b": "Bob"},
            parallel=False,
        )
        search_result = memory.search("What is Alice's favorite trail?", user_id="Alice_0", top_k=5)
        answer_result = memory.answer(
            {"question": "What is Alice's favorite trail?", "answer": "Raven Lake", "category": "smoke"},
            speaker_1_user_id="Alice_0",
            speaker_2_user_id="Bob_0",
        )
        stats = memory.stats()
    finally:
        memory.close()

    output = {
        "status": "passed",
        "config": config.public_dict(),
        "add_result": add_result,
        "num_search_results": len(search_result["results"]),
        "top_search_result": search_result["results"][0] if search_result["results"] else None,
        "response": answer_result.get("response", ""),
        "retrieval_debug": answer_result.get("retrieval_debug", {}),
        "stats": stats,
    }
    if not search_result["results"]:
        output["status"] = "failed"
        output["error"] = "search returned no memories"
    if not output["response"] or output["response"] == "N/A":
        output["status"] = "failed"
        output["error"] = "answer returned an empty or N/A response"

    result_path = Path(args.run_dir) / "ollama_smoke_result.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if output["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
