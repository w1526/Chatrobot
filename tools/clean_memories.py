"""Low-value memory cleanup rules.

All helpers are dry-run oriented. No Redis or Mem0 deletion is performed here.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping


LOW_VALUE_EXACT = {
    "好的",
    "好",
    "嗯",
    "嗯嗯",
    "谢谢",
    "哈哈",
    "呵呵",
    "ok",
    "OK",
    "收到",
}

QUESTION_MEMORY_PATTERNS = (
    re.compile(r"(你知道我|你记得我|你还记得我|我之前说过).*(喜欢|爱好|偏好)"),
    re.compile(r"(我喜欢什么|喜欢什么吗|不喜欢什么吗|我是不是喜欢|你觉得我喜欢)"),
)


def normalize_memory_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "")).strip()


def is_low_value_memory(content: str) -> bool:
    text = normalize_memory_text(content)
    if not text:
        return True
    if text in LOW_VALUE_EXACT:
        return True
    if len(text) <= 3 and text not in {"成都", "吃药", "头晕"}:
        return True
    if re.search(r"(临时测试|测试记忆|testmemory|随便说说)", text, re.I):
        return True
    if any(pattern.search(text) for pattern in QUESTION_MEMORY_PATTERNS):
        return True
    if text.startswith(("根据我记住的信息", "我记得你", "你喜欢", "你不喜欢")):
        return True
    long_term_signals = ("喜欢", "不喜欢", "住在", "家人", "儿子", "女儿", "老伴", "血压", "血糖", "吃药", "习惯")
    if len(text) < 8 and not any(signal in text for signal in long_term_signals):
        return True
    return False


def _preference_polarity_and_object(content: str) -> tuple[str, str]:
    text = normalize_memory_text(content)
    negative = re.search(r"^(?:用户|我)(?:不太|不|很不|特别不)喜欢(?:吃|听|看|用|玩|喝)?(.+)$", text)
    if not negative:
        negative = re.search(r"^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)(?:吃|听|看|用|玩|喝)?(.+)$", text)
    if negative:
        obj = re.sub(r"^(?:听|吃|喝|看|用|玩)", "", negative.group(1)).strip()
        return "dislike", obj
    positive = re.search(r"^(?:用户|我)(?:最|平时|比较|很|挺|蛮|特别)?喜欢(?:吃|听|看|用|玩|喝)?(.+)$", text)
    if positive:
        obj = re.sub(r"^(?:听|吃|喝|看|用|玩)", "", positive.group(1)).strip()
        return "like", obj
    return "", ""


def find_conflicting_preference_memories(items: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_object: Dict[str, Dict[str, List[Mapping[str, Any]]]] = {}
    for item in items:
        content = str(item.get("content") or item.get("memory") or "")
        polarity, obj = _preference_polarity_and_object(content)
        if not polarity or not obj:
            continue
        bucket = by_object.setdefault(obj, {"like": [], "dislike": []})
        bucket[polarity].append(item)
    conflicts: List[Dict[str, Any]] = []
    for obj, bucket in by_object.items():
        if bucket["like"] and bucket["dislike"]:
            conflicts.append(
                {
                    "object": obj,
                    "like": [dict(item) for item in bucket["like"]],
                    "dislike": [dict(item) for item in bucket["dislike"]],
                    "reason": "preference_polarity_conflict",
                }
            )
    return conflicts


def find_duplicate_memories(items: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Mapping[str, Any]] = {}
    duplicates: List[Dict[str, Any]] = []
    for item in items:
        content = str(item.get("content") or item.get("memory") or "")
        key = normalize_memory_text(content)
        if not key:
            continue
        if key in seen:
            duplicates.append({"duplicate": dict(item), "first": dict(seen[key]), "reason": "exact_normalized_match"})
        else:
            seen[key] = item
    return duplicates


def select_cleanup_candidates(items: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    item_list = [dict(item) for item in items]
    low_value = [
        item
        for item in item_list
        if is_low_value_memory(str(item.get("content") or item.get("memory") or ""))
    ]
    duplicates = find_duplicate_memories(item_list)
    conflicts = find_conflicting_preference_memories(item_list)
    return {
        "mode": "dry_run",
        "low_value_count": len(low_value),
        "duplicate_count": len(duplicates),
        "conflict_count": len(conflicts),
        "low_value": low_value,
        "duplicates": duplicates,
        "conflicts": conflicts,
    }
