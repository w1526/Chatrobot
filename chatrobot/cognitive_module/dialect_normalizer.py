"""Sichuan dialect normalization and lightweight text emotion inference."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

try:
    from record.logging_utils import logger
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)


_LEXICON: Dict[str, str] | None = None
_VALID_EMOTIONS = {"neutral", "negative", "positive", "curious"}


def _load_sichuan_lexicon() -> Dict[str, str]:
    global _LEXICON
    if _LEXICON is not None:
        return _LEXICON
    path = Path(__file__).resolve().parent / "data" / "sichuan_lexicon.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _LEXICON = {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}
    except Exception as exc:
        logger.warning("sichuan lexicon load failed: %s", exc)
        _LEXICON = {}
    return _LEXICON


def normalize_sichuan_text(text: str) -> str:
    """Normalize common ASR artifacts and Sichuan dialect words without changing graph flow."""
    normalized = re.sub(r"<\|[^>]+\|>", "", text or "").strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"([，。！？；：、])\1+", r"\1", normalized)
    normalized = re.sub(r"(啊|呀|哦|嗯|嘛){3,}", r"\1\1", normalized)
    for src, dst in sorted(_load_sichuan_lexicon().items(), key=lambda item: len(item[0]), reverse=True):
        if src in normalized:
            normalized = normalized.replace(src, dst)
    return normalized.strip()


def clean_reminder_content(text: str, time_text: str | None = None) -> str:
    """Remove reminder boilerplate and extracted time from reminder content."""
    content = normalize_sichuan_text(text)
    content = re.sub(r"^(帮我|请|麻烦你|到时候)?(提醒我|喊我|叫我|记得让我)", "", content).strip()
    if time_text:
        content = content.replace(str(time_text), "")
    content = re.sub(r"(今天|明天|后天|早上|上午|中午|下午|晚上|今晚|到时候)", "", content)
    content = re.sub(r"\d{1,2}[:：点时]\d{0,2}分?", "", content)
    return content.strip(" ，。！？!?,.;；") or normalize_sichuan_text(text).strip(" ，。！？!?,.;；")


_NEGATIVE_HINTS = (
    "难过",
    "伤心",
    "沮丧",
    "失落",
    "烦",
    "焦虑",
    "害怕",
    "恐慌",
    "生气",
    "不开心",
    "委屈",
    "心烦",
    "郁闷",
    "孤单",
    "孤独",
    "不舒服",
    "难受",
    "胸闷",
    "胸口闷",
    "闷气",
    "头晕",
    "睡不着",
    "没意思",
)
_POSITIVE_HINTS = (
    "安逸",
    "开心",
    "高兴",
    "巴适",
    "舒服",
    "不错",
    "挺好",
    "很好",
    "满意",
    "轻松",
    "放心",
)
_CURIOUS_HINTS = (
    "为什么",
    "为啥",
    "咋个",
    "怎么",
    "啥子",
    "什么原因",
    "想知道",
    "能不能解释",
)


def infer_text_emotion(text: str, base: str = "neutral") -> str:
    """Infer coarse emotion from text, preserving a trusted SenseVoice preset unless text is explicit."""
    emotion = base if base in _VALID_EMOTIONS else "neutral"
    raw = normalize_sichuan_text(text)
    if not raw:
        return emotion
    if any(hint in raw for hint in _NEGATIVE_HINTS):
        return "negative"
    if any(hint in raw for hint in _POSITIVE_HINTS):
        return "positive"
    if emotion == "neutral" and any(hint in raw for hint in _CURIOUS_HINTS):
        return "curious"
    return emotion
