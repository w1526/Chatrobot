#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scopemem.chatbot import MemoryChatbot  # noqa: E402


DEFAULT_LLM_MODEL = "gemma4:latest"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:latest"
DEFAULT_EMBEDDING_DIMS = "768"

SCRIPTED_MESSAGES = [
    "My favorite travel city is Kyoto.",
    "My project codename is Blue Lantern.",
    "I prefer concise bullet summaries.",
    "My planning day is Monday.",
    "My benchmark focus is LoCoMo.",
    "My reminder keyword is lantern.",
    "My presentation title is Memory in Motion.",
    "My deadline for the demo is Friday.",
    "What is my project codename?",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a ScopeMem-backed chatbot demo with local Ollama.")
    parser.add_argument("--run-dir", default="runs/chatbot_demo")
    parser.add_argument("--sample-id", default="chatbot_demo")
    parser.add_argument("--profile", default="longmemeval_s")
    parser.add_argument("--user-name", default="Alice")
    parser.add_argument("--assistant-name", default="ScopeBot")
    parser.add_argument("--batch-turns", type=int, default=8)
    parser.add_argument("--reset", action="store_true", help="Clear the demo memory store before running.")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive chat instead of the scripted demo.")
    parser.add_argument(
        "--config-overrides-json",
        default=None,
        help="Advanced: JSON object or JSON file path with ScopeMemConfig override fields.",
    )
    return parser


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


def _configure_ollama_defaults(args: argparse.Namespace) -> dict:
    os.environ.setdefault("SCOPEMEM_LLM_PROVIDER", "ollama")
    os.environ.setdefault("SCOPEMEM_EMBEDDING_PROVIDER", "ollama")
    os.environ.setdefault("SCOPEMEM_MODEL", DEFAULT_LLM_MODEL)
    os.environ.setdefault("SCOPEMEM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    os.environ.setdefault("SCOPEMEM_EMBEDDING_DIMS", DEFAULT_EMBEDDING_DIMS)
    overrides = {
        "llm_provider": "ollama",
        "embedding_provider": "ollama",
        "chat_max_retries": 0,
    }
    overrides.update(_parse_config_overrides(args.config_overrides_json))
    return overrides


def build_bot(args: argparse.Namespace) -> MemoryChatbot:
    return MemoryChatbot.from_config(
        run_dir=args.run_dir,
        sample_id=args.sample_id,
        profile=args.profile,
        user_name=args.user_name,
        assistant_name=args.assistant_name,
        batch_turns=max(1, args.batch_turns),
        **_configure_ollama_defaults(args),
    )


def run_scripted_demo(bot: MemoryChatbot, args: argparse.Namespace) -> dict:
    transcript = []
    for message in SCRIPTED_MESSAGES:
        result = bot.reply(message)
        row = {
            "user": message,
            "assistant": result["response"],
            "add_result": result["add_result"],
            "retrieved_memories": [memory.get("memory") or memory.get("text") for memory in result["memories"][:5]],
        }
        transcript.append(row)
        print(f"{bot.user_name}> {message}")
        print(f"{bot.assistant_name}> {result['response']}")
        if result["add_result"].get("flushed"):
            print(f"(flushed {result['add_result'].get('messages_added', 0)} raw messages)")
        print()

    flush_result = bot.flush()
    stats = bot.stats()
    payload = {
        "config": {
            "run_dir": args.run_dir,
            "sample_id": args.sample_id,
            "profile": args.profile,
            "llm_model": os.getenv("SCOPEMEM_MODEL", DEFAULT_LLM_MODEL),
            "embedding_model": os.getenv("SCOPEMEM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            "batch_turns": bot.batch_turns,
            "memory_config": stats.get("config", {}),
        },
        "transcript": transcript,
        "final_flush": flush_result,
        "stats": stats,
    }
    output_path = Path(args.run_dir) / "chatbot_demo_transcript.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved transcript: {output_path}")
    return payload


def run_interactive_chat(bot: MemoryChatbot) -> None:
    print("ScopeMem demo chat started. Use /flush, /stats, or /exit.")
    while True:
        try:
            message = input(f"{bot.user_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not message:
            continue
        command = message.casefold()
        if command in {"/exit", "/quit", "exit", "quit"}:
            return
        if command == "/flush":
            print(json.dumps(bot.flush(), ensure_ascii=False, indent=2))
            continue
        if command == "/stats":
            print(json.dumps(bot.stats(), ensure_ascii=False, indent=2))
            continue
        print(f"{bot.assistant_name}> {bot.reply(message)['response']}")


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    bot = build_bot(args)
    try:
        if args.reset:
            bot.reset()
        if args.interactive:
            run_interactive_chat(bot)
        else:
            run_scripted_demo(bot, args)
    finally:
        bot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
