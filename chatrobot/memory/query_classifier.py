"""Internal memory query classification and post-retrieval filtering.

This module is intentionally deterministic: it only narrows obviously scoped
memory queries, while leaving answerability to the ReACT LLM path.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class MemoryQuerySpec:
    original_query: str
    query_type: str
    domains: tuple[str, ...]
    target_memory_types: tuple[str, ...]
    expanded_query: str
    strict_domain: bool


_FRUIT_TERMS = (
    "水果",
    "苹果",
    "香蕉",
    "梨",
    "橘子",
    "桔子",
    "橙子",
    "葡萄",
    "西瓜",
    "桃",
    "草莓",
    "芒果",
    "菠萝",
    "荔枝",
    "樱桃",
    "猕猴桃",
    "柚子",
    "蓝莓",
    "哈密瓜",
)
_FOOD_TERMS = ("吃", "爱吃", "口味", "食物", "饭", "菜", "火锅", "面", "米饭", "粥", "肉", "鱼", "甜食", "辣", "清淡", "零食", "点心")
_DRINK_TERMS = ("喝", "饮料", "茶", "咖啡", "牛奶", "豆浆", "白水", "酒")
_MUSIC_TERMS = ("音乐", "歌", "歌曲", "唱歌", "听歌", "听音乐", "川剧", "京剧", "戏曲")
_GAME_TERMS = ("游戏", "玩游戏", "手游", "棋牌", "麻将", "象棋")

_DOMAIN_TERMS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("fruit", _FRUIT_TERMS, "水果 苹果 香蕉 梨 橘子 桔子 橙子 葡萄 西瓜 桃 草莓 芒果"),
    ("drink", _DRINK_TERMS, "喝 饮料 茶 咖啡 牛奶 豆浆"),
    ("music", _MUSIC_TERMS, "音乐 歌 歌曲 听歌 听音乐 川剧 京剧 戏曲"),
    ("game", _GAME_TERMS, "游戏 玩游戏 手游 棋牌 麻将 象棋"),
    ("food", _FOOD_TERMS, "吃 爱吃 口味 食物 饭 菜 火锅 面 粥 肉 鱼"),
)


def _normalize_text(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "").strip())


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term and term in text for term in terms)


def _dedupe_join(parts: list[str]) -> str:
    seen: set[str] = set()
    tokens: list[str] = []
    for part in parts:
        for token in str(part or "").split():
            if token and token not in seen:
                seen.add(token)
                tokens.append(token)
    return " ".join(tokens)


def _detect_preference_domains(text: str) -> tuple[str, ...]:
    value = _normalize_text(text)
    domains: list[str] = []
    for name, terms, _ in _DOMAIN_TERMS:
        if name == "food" and domains:
            continue
        if _contains_any(value, terms):
            domains.append(name)
    if "听什么" in value and "music" not in domains:
        domains.append("music")
    if "玩什么" in value and "game" not in domains:
        domains.append("game")
    return tuple(domains)


def _slot_query_type(slots: dict[str, Any] | None) -> str:
    if not isinstance(slots, dict):
        return ""
    return str(slots.get("query_type") or slots.get("memory_type") or "").strip()


def classify_memory_query(text: str, intent: str = "", slots: dict | None = None) -> MemoryQuerySpec:
    original = str(text or "").strip()
    normalized = _normalize_text(original)
    slot_type = _slot_query_type(slots)
    intent_value = str(intent or "").strip()

    identity_hints = (
        "我是谁",
        "我叫什么",
        "名字",
        "姓名",
        "你知道我是谁",
        "你记得我叫什么",
        "你还记得我叫什么",
    )
    if slot_type in {"identity", "name", "profile"} or _contains_any(normalized, identity_hints):
        return MemoryQuerySpec(
            original_query=original,
            query_type="identity",
            domains=(),
            target_memory_types=("identity", "profile"),
            expanded_query=_dedupe_join([original, "姓名 名字 我是谁 用户姓名 用户叫"]),
            strict_domain=False,
        )

    residence_hints = ("住在哪里", "住哪", "住在", "地址", "城市", "所在地")
    if slot_type in {"place", "residence", "address"} or _contains_any(normalized, residence_hints):
        return MemoryQuerySpec(
            original_query=original,
            query_type="residence",
            domains=(),
            target_memory_types=("place", "profile", "identity"),
            expanded_query=_dedupe_join([original, "住在 地址 所在地 城市"]),
            strict_domain=False,
        )

    preference_hints = ("喜欢", "爱好", "喜好", "偏好", "不喜欢", "讨厌")
    is_preference = (
        slot_type == "preference"
        or intent_value == "memory_query" and _contains_any(normalized, preference_hints)
        or _contains_any(normalized, preference_hints)
    )
    if is_preference:
        domains = _detect_preference_domains(original)
        expansions = ["喜欢 不喜欢 讨厌 偏好"]
        if domains:
            for name, _, expansion in _DOMAIN_TERMS:
                if name in domains:
                    expansions.append(expansion)
        else:
            expansions.append("爱好 喜好 平时喜欢")
        return MemoryQuerySpec(
            original_query=original,
            query_type="preference",
            domains=domains,
            target_memory_types=("preference",),
            expanded_query=_dedupe_join([original, *expansions]),
            strict_domain=bool(domains),
        )

    return MemoryQuerySpec(
        original_query=original,
        query_type="unknown",
        domains=(),
        target_memory_types=(),
        expanded_query=original,
        strict_domain=False,
    )


def classify_memory_content_domains(content: str) -> tuple[str, ...]:
    value = _normalize_text(content)
    domains: list[str] = []
    if _contains_any(value, _FRUIT_TERMS):
        domains.extend(["fruit", "food"])
    if _contains_any(value, _FOOD_TERMS):
        domains.append("food")
    if _contains_any(value, _DRINK_TERMS):
        domains.append("drink")
    if _contains_any(value, _MUSIC_TERMS) or value.startswith(("用户喜欢听", "用户爱听", "用户常听")):
        domains.append("music")
    if _contains_any(value, _GAME_TERMS) or value.startswith(("用户喜欢玩", "用户爱玩")):
        domains.append("game")
    ordered = ("fruit", "food", "drink", "music", "game")
    found = set(domains)
    return tuple(name for name in ordered if name in found)


def memory_matches_query_spec(spec: MemoryQuerySpec, item: dict[str, Any]) -> bool:
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    memory_type = str(item.get("memory_type") or metadata.get("memory_type") or item.get("type") or "").strip()
    if spec.target_memory_types and memory_type and memory_type not in spec.target_memory_types:
        return False
    if spec.strict_domain and memory_type == "preference":
        content = str(item.get("content") or item.get("memory") or item.get("memory_text") or item.get("text") or "")
        content_domains = set(classify_memory_content_domains(content))
        return bool(set(spec.domains) & content_domains)
    return True
