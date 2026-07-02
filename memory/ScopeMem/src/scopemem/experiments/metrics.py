import math
from collections import Counter, defaultdict
from typing import Any

from scopemem.llms import ChatClient, get_default_model
from scopemem.memory.text import normalize_text, safe_json_loads


LOCOMO_ACCURACY_PROMPT = """Label the generated answer as CORRECT or WRONG.

Be generous: if the generated answer touches the same topic or same date/time period as the gold answer, count it as CORRECT.
Return JSON only: {{"label": "CORRECT"}} or {{"label": "WRONG"}}.

Question: {question}
Gold answer: {answer}
Generated answer: {response}
"""


def _tokens(value: Any) -> list[str]:
    return normalize_text(value).lower().replace(".", " ").replace(",", " ").replace("!", " ").replace("?", " ").split()


def _f1_score(prediction: str, reference: str) -> float:
    prediction_tokens = set(_tokens(prediction))
    reference_tokens = set(_tokens(reference))
    if not prediction_tokens or not reference_tokens:
        return 0.0
    common = prediction_tokens & reference_tokens
    if not common:
        return 0.0
    precision = len(common) / len(prediction_tokens)
    recall = len(common) / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _bleu1_score(prediction: str, reference: str) -> float:
    prediction_tokens = _tokens(prediction)
    reference_tokens = _tokens(reference)
    if not prediction_tokens or not reference_tokens:
        return 0.0
    prediction_counts = Counter(prediction_tokens)
    reference_counts = Counter(reference_tokens)
    clipped = sum(min(count, reference_counts[token]) for token, count in prediction_counts.items())
    precision = clipped / len(prediction_tokens)
    if precision <= 0:
        return 0.0
    brevity_penalty = 1.0 if len(prediction_tokens) > len(reference_tokens) else math.exp(
        1 - len(reference_tokens) / len(prediction_tokens)
    )
    return brevity_penalty * precision


def score_answer(*, question: str, answer: str, response: str, llm_score: int | float | None = None) -> dict[str, Any]:
    return {
        "question": normalize_text(question),
        "answer": normalize_text(answer),
        "response": normalize_text(response),
        "bleu_score": round(_bleu1_score(response, answer), 4),
        "f1_score": round(_f1_score(response, answer), 4),
        "llm_score": float(llm_score or 0),
    }


def _score_block(items: list[dict]) -> dict[str, Any]:
    if not items:
        return {"bleu_score": 0.0, "f1_score": 0.0, "llm_score": 0.0, "count": 0}
    return {
        "bleu_score": round(sum(float(item.get("bleu_score", 0.0) or 0.0) for item in items) / len(items), 4),
        "f1_score": round(sum(float(item.get("f1_score", 0.0) or 0.0) for item in items) / len(items), 4),
        "llm_score": round(sum(float(item.get("llm_score", 0.0) or 0.0) for item in items) / len(items), 4),
        "count": len(items),
    }


def _mean_score_blocks(blocks: list[dict]) -> dict[str, Any]:
    if not blocks:
        return {"bleu_score": 0.0, "f1_score": 0.0, "llm_score": 0.0, "sample_count": 0}
    return {
        "bleu_score": round(sum(float(block.get("bleu_score", 0.0) or 0.0) for block in blocks) / len(blocks), 4),
        "f1_score": round(sum(float(block.get("f1_score", 0.0) or 0.0) for block in blocks) / len(blocks), 4),
        "llm_score": round(sum(float(block.get("llm_score", 0.0) or 0.0) for block in blocks) / len(blocks), 4),
        "sample_count": len(blocks),
    }


def summarize_score_items(
    items: list[dict],
    *,
    group_field: str,
    group_output_name: str,
    sample_field: str,
) -> dict[str, Any]:
    grouped = defaultdict(list)
    by_sample = defaultdict(list)
    for item in items:
        grouped[str(item.get(group_field) or "unknown")].append(item)
        by_sample[str(item.get(sample_field) or "unknown")].append(item)

    return {
        "overall_scores": _score_block(items),
        group_output_name: {
            key: _score_block(grouped[key])
            for key in sorted(grouped, key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)))
        },
        "sample_average_scores": _mean_score_blocks([_score_block(sample_items) for sample_items in by_sample.values()]),
        "question_average_scores": _score_block(items),
    }


def judge_locomo_answer(question: str, answer: str, response: str, *, timeout_s: float) -> tuple[int, str]:
    client = ChatClient(model=get_default_model(), timeout=timeout_s)
    prompt = LOCOMO_ACCURACY_PROMPT.format(question=question, answer=answer, response=response)
    text, _usage = client.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
        timeout=timeout_s,
    )
    payload = safe_json_loads(text)
    label = normalize_text(payload.get("label") if isinstance(payload, dict) else "").upper()
    return (1 if label == "CORRECT" else 0), text


def sum_call_counts(*counts_by_item: dict[str, int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for counts in counts_by_item:
        for stage, value in (counts or {}).items():
            totals[stage] = totals.get(stage, 0) + int(value or 0)
    return dict(sorted(totals.items()))


def subtract_call_counts(total: dict[str, int], subtract: dict[str, int]) -> dict[str, int]:
    stages = set(total or {}) | set(subtract or {})
    return {
        stage: max(0, int((total or {}).get(stage, 0) or 0) - int((subtract or {}).get(stage, 0) or 0))
        for stage in sorted(stages)
        if max(0, int((total or {}).get(stage, 0) or 0) - int((subtract or {}).get(stage, 0) or 0)) > 0
    }


def sum_token_counts(*counts_by_item: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for counts in counts_by_item:
        for stage, values in (counts or {}).items():
            stage_totals = totals.setdefault(
                stage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
            for key in stage_totals:
                stage_totals[key] += int((values or {}).get(key, 0) or 0)
    return dict(sorted(totals.items()))


def subtract_token_counts(total: dict[str, dict[str, int]], subtract: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    stages = set(total or {}) | set(subtract or {})
    output: dict[str, dict[str, int]] = {}
    for stage in sorted(stages):
        values = {
            key: max(
                0,
                int(((total or {}).get(stage) or {}).get(key, 0) or 0)
                - int(((subtract or {}).get(stage) or {}).get(key, 0) or 0),
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        if any(values.values()):
            output[stage] = values
    return output


def total_token_counts(counts_by_stage: dict[str, dict[str, int]]) -> dict[str, int]:
    return {
        key: sum(int((values or {}).get(key, 0) or 0) for values in (counts_by_stage or {}).values())
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def summarize_time_fields(items: list[dict], fields: list[str]) -> dict[str, dict[str, float]]:
    summary = {}
    for field in fields:
        values = [float(item.get(field, 0.0) or 0.0) for item in items if item.get(field) is not None]
        if values:
            summary[field] = {"count": len(values), "mean": round(sum(values) / len(values), 4), "max": round(max(values), 4)}
    return summary
