from __future__ import annotations

import re


ASSISTANT_NAME_VARIANTS = ["小伴", "小帮", "小班", "小半"]

INTERRUPT_PHRASES = [
    "停一下",
    "暂停",
    "别说了",
    "不用了",
    "取消",
    "等一下",
    "闭嘴",
    "安静",
]

COMMAND_PHRASES = [
    "帮我",
    "打开",
    "关闭",
    "播放",
    "暂停",
    "继续",
    "查一下",
    "问一下",
    "解释",
    "翻译",
    "提醒我",
    "设置",
    "调高",
    "调低",
    "导航",
    "搜索",
]


def normalize_text(text: str) -> str:
    text = str(text or "").strip().lower()
    return re.sub(r"[\s，。！？、,.!?;；:：\"'“”‘’]", "", text)


def contains_any(text: str, phrases: list[str]) -> bool:
    normalized = normalize_text(text)
    return any(normalize_text(phrase) in normalized for phrase in phrases)


def wake_aliases(wake_word: str) -> tuple[str, ...]:
    aliases = {wake_word}
    aliases.update(ASSISTANT_NAME_VARIANTS)
    aliases.update(f"{variant}{variant}" for variant in ASSISTANT_NAME_VARIANTS)
    return tuple(aliases)


def contains_wake_word(text: str, wake_word: str) -> bool:
    normalized = normalize_text(text)
    return any(normalize_text(alias) in normalized for alias in wake_aliases(wake_word))


def strip_wake_word(text: str, wake_word: str) -> str:
    stripped = str(text or "")
    for alias in sorted(wake_aliases(wake_word), key=len, reverse=True):
        stripped = re.sub(re.escape(alias), "", stripped)
    return stripped.strip(" ，。！？、,.!?;；:：")


def looks_addressed_to_assistant(text: str, *, tts_playing: bool) -> bool:
    normalized = normalize_text(text)
    if not normalized:
        return False
    if any(variant in normalized for variant in ASSISTANT_NAME_VARIANTS):
        return True
    if tts_playing and contains_any(normalized, INTERRUPT_PHRASES):
        return True
    if contains_any(normalized, COMMAND_PHRASES):
        return True
    return len(normalized) > 2


def is_only_stop_command(text: str) -> bool:
    normalized = normalize_text(text)
    return normalized in {normalize_text(phrase) for phrase in INTERRUPT_PHRASES}


def is_exit_intent(text: str) -> bool:
    normalized = normalize_text(text)
    return any(word in normalized for word in ("退出", "结束对话", "休眠", "回到待机", "再见"))
