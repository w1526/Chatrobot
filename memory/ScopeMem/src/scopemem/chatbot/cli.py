from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .core import MemoryChatbot


EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit"}


def _parse_config_overrides(raw_value: str | None) -> dict[str, Any]:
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat with a ScopeMem-backed memory assistant")
    parser.add_argument("--run-dir", default="runs/chatbot")
    parser.add_argument("--sample-id", default="chatbot")
    parser.add_argument("--profile", default="longmemeval_s")
    parser.add_argument("--user-name", default="User")
    parser.add_argument("--assistant-name", default="Assistant")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--memory-max-chars", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--history-turns", type=int, default=6)
    parser.add_argument("--batch-turns", type=int, default=8, help="Flush one raw session batch every N chat turns.")
    parser.add_argument("--no-flush-on-close", action="store_true", help="Do not write the final incomplete batch on exit.")
    parser.add_argument("--no-remember-assistant", action="store_true", help="Only queue user messages in each session batch.")
    parser.add_argument("--durable-only", action="store_true", help="Only queue turns that look like durable user facts.")
    parser.add_argument("--reset", action="store_true", help="Clear the chatbot memory store before chatting.")
    parser.add_argument("--once", default=None, help="Send one message, print one response, then exit.")
    parser.add_argument(
        "--config-overrides-json",
        default=None,
        help="JSON object or JSON file path with ScopeMemConfig override fields.",
    )
    return parser


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _print_memories(bot: MemoryChatbot, query: str) -> None:
    memories = bot.memory.search(query, user_id=bot.user_id, top_k=bot.top_k)["results"]
    if not memories:
        print("(no memories)")
        return
    for index, memory in enumerate(memories, start=1):
        print(f"{index}. {memory.get('memory', '')}")


def run_repl(bot: MemoryChatbot) -> None:
    print("ScopeMem chat started. Use /stats, /memories <query>, /flush, /reset, or /exit.")
    while True:
        try:
            user_text = input(f"{bot.user_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        if user_text.casefold() in EXIT_COMMANDS:
            break
        if user_text == "/stats":
            _print_json(bot.stats())
            continue
        if user_text.startswith("/memories"):
            query = user_text[len("/memories") :].strip()
            _print_memories(bot, query or "")
            continue
        if user_text == "/flush":
            _print_json(bot.flush())
            continue
        if user_text == "/reset":
            bot.reset()
            print("(memory reset)")
            continue
        try:
            result = bot.reply(user_text)
        except Exception as exc:
            print(f"Error: {exc}")
            continue
        print(f"{bot.assistant_name}> {result['response']}")


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    bot = MemoryChatbot.from_config(
        run_dir=args.run_dir,
        sample_id=args.sample_id,
        profile=args.profile,
        user_name=args.user_name,
        assistant_name=args.assistant_name,
        top_k=args.top_k,
        memory_max_chars=args.memory_max_chars,
        temperature=args.temperature,
        history_max_turns=args.history_turns,
        batch_turns=max(1, args.batch_turns),
        flush_on_close=not args.no_flush_on_close,
        remember_assistant_messages=not args.no_remember_assistant,
        remember_non_durable_turns=not args.durable_only,
        **_parse_config_overrides(args.config_overrides_json),
    )
    try:
        if args.reset:
            bot.reset()
        if args.once is not None:
            print(bot.reply(args.once)["response"])
            return
        run_repl(bot)
    finally:
        bot.close()


if __name__ == "__main__":
    main()
