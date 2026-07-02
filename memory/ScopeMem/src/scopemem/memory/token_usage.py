import json
import re
from typing import Any


def estimate_text_tokens(text: Any) -> int:
    if text is None:
        return 0
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    if not text:
        return 0
    pieces = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)
    return max(1, int(len(pieces) * 1.15)) if pieces else max(1, len(text) // 4)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages or []:
        total += 4 + estimate_text_tokens(message.get("role", "")) + estimate_text_tokens(message.get("content", ""))
    return total


def normalize_usage_dict(usage: Any, *, prompt_tokens: int = 0, completion_tokens: int = 0) -> dict[str, int]:
    raw = usage if isinstance(usage, dict) else {}
    prompt = int(raw.get("prompt_tokens") or raw.get("input_tokens") or raw.get("prompt_eval_count") or prompt_tokens)
    completion = int(
        raw.get("completion_tokens") or raw.get("output_tokens") or raw.get("eval_count") or completion_tokens
    )
    total = int(raw.get("total_tokens") or raw.get("total") or (prompt + completion))
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def add_usage_counts(target: dict, stage: str, usage: dict) -> None:
    counts = target.setdefault(stage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    for key in counts:
        counts[key] += int(usage.get(key, 0) or 0)

