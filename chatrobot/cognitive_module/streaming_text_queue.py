"""Streaming text segmentation queue for LLM tokens -> TTS sentences."""
from __future__ import annotations

import logging
import os
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, List, Optional


logger = logging.getLogger(__name__)

STRONG_PUNCTUATION = "。！？!?\n"
MEDIUM_PUNCTUATION = "；;"
WEAK_PUNCTUATION = "，,"
TINY_PUNCTUATION = "、"
SPLIT_PUNCTUATION_RE = re.compile(r"([。！？!?；;，,、\n])")
SHORT_REPLY_SEGMENTS = {
    "好的。",
    "好的!",
    "好的！",
    "明白了。",
    "明白了!",
    "明白了！",
    "可以的。",
    "可以的!",
    "可以的！",
    "别担心。",
    "别担心!",
    "别担心！",
    "没问题。",
    "没问题!",
    "没问题！",
    "我知道了。",
    "我知道了!",
    "我知道了！",
}


def _env_int(name: str, default: int, low: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(low, int(raw))
    except ValueError:
        logger.warning("invalid integer env %s=%r; using default=%s", name, raw, default)
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass
class TextSegmentQueue:
    min_chars: Optional[int] = None
    max_chars: Optional[int] = None
    target_chars: Optional[int] = None
    first_min_chars: Optional[int] = None
    first_target_chars: Optional[int] = None
    first_max_chars: Optional[int] = None
    _buffer: str = ""
    _segments: Deque[str] = field(default_factory=deque)
    _segment_reasons: Deque[str] = field(default_factory=deque)
    _finished: bool = False
    _emitted_count: int = 0
    allow_comma_split: Optional[bool] = None
    force_split_max_chars: Optional[int] = None
    last_popped_reason: str = ""

    def __post_init__(self) -> None:
        provided_max_chars = self.max_chars is not None
        provided_target_chars = self.target_chars is not None
        provided_first_max_chars = self.first_max_chars is not None
        provided_first_target_chars = self.first_target_chars is not None
        min_chars = _env_int("TTS_SEGMENT_MIN_CHARS", 20)
        max_chars = _env_int("TTS_SEGMENT_MAX_CHARS", 80)
        target_chars = _env_int("TTS_SEGMENT_TARGET_CHARS", 45)
        first_min = _env_int("TTS_FIRST_SEGMENT_MIN_CHARS", 6)
        first_target = _env_int("TTS_FIRST_SEGMENT_TARGET_CHARS", 18)
        first_max = _env_int("TTS_FIRST_SEGMENT_MAX_CHARS", 35)
        force_max = _env_int("TTS_FORCE_SPLIT_MAX_CHARS", 100)
        self.allow_comma_split = _env_bool("TTS_ALLOW_COMMA_SPLIT", False) if self.allow_comma_split is None else bool(self.allow_comma_split)
        force_value = int(self.force_split_max_chars if self.force_split_max_chars is not None else force_max)

        if self.min_chars is not None:
            min_value = int(self.min_chars)
        elif provided_max_chars:
            min_value = min(min_chars, int(self.max_chars or max_chars))
        else:
            min_value = min_chars
        self.min_chars = max(1, int(min_value))
        self.max_chars = max(self.min_chars, int(self.max_chars if self.max_chars is not None else max_chars))
        self.force_split_max_chars = max(self.max_chars, force_value)
        self.target_chars = int(self.target_chars if self.target_chars is not None else target_chars)
        self.target_chars = max(self.min_chars, min(self.target_chars, self.max_chars))

        self.first_min_chars = max(1, int(self.first_min_chars if self.first_min_chars is not None else first_min))
        if provided_first_max_chars:
            first_max_value = self.first_max_chars
        elif provided_max_chars:
            first_max_value = min(first_max, self.max_chars)
        else:
            first_max_value = first_max
        self.first_max_chars = max(self.first_min_chars, int(first_max_value))
        if provided_first_target_chars:
            first_target_value = self.first_target_chars
        elif provided_target_chars:
            first_target_value = min(first_target, self.target_chars)
        else:
            first_target_value = first_target
        self.first_target_chars = int(first_target_value)
        self.first_target_chars = max(self.first_min_chars, min(self.first_target_chars, self.first_max_chars))

    def push(self, text: str) -> List[str]:
        if not text:
            return []
        self._buffer += str(text)
        self._flush_ready(final=False)
        return list(self._segments)

    def append(self, text: str) -> List[str]:
        return self.push(text)

    def pop(self) -> Optional[str]:
        if self._segments:
            self.last_popped_reason = self._segment_reasons.popleft() if self._segment_reasons else ""
            return self._segments.popleft()
        if self._finished and self._buffer.strip():
            segment = self._buffer.strip()
            self._buffer = ""
            self.last_popped_reason = "final_buffer"
            return segment
        return None

    def pop_ready(self) -> Optional[str]:
        return self.pop()

    def finish(self) -> List[str]:
        self._finished = True
        self._flush_ready(final=True)
        return list(self._segments)

    def drain(self) -> List[str]:
        if not self._finished:
            self.finish()
        out: List[str] = []
        while True:
            segment = self.pop()
            if segment is None:
                break
            out.append(segment)
        return out

    def empty(self) -> bool:
        return not self._segments and not self._buffer.strip()

    def _flush_ready(self, *, final: bool) -> None:
        while self._buffer:
            segment, rest, ready, reason = self._next_segment(self._buffer, final=final)
            if not ready:
                break
            self._segments.append(segment)
            self._segment_reasons.append(reason)
            self._log_split(segment, reason)
            self._emitted_count += 1
            self._buffer = rest

    def _next_segment(self, text: str, *, final: bool) -> tuple[str, str, bool, str]:
        stripped = text.lstrip()
        leading_trim = len(text) - len(stripped)
        if leading_trim:
            text = stripped
        if not text:
            return "", "", False, ""

        min_len, target_len, max_len = self._active_limits()

        matches = list(SPLIT_PUNCTUATION_RE.finditer(text))
        for match in matches:
            punct = match.group(1)
            end = match.end()
            segment = text[:end].strip()
            seg_len = len(segment)
            if punct in STRONG_PUNCTUATION:
                if (
                    seg_len >= min_len
                    or self._is_short_reply(segment)
                    or (self._emitted_count > 0 and end == len(text) and seg_len >= int(self.first_min_chars or 1))
                ):
                    return segment, text[end:], True, "strong_punctuation"
                continue
            if punct in MEDIUM_PUNCTUATION:
                if seg_len >= min_len:
                    return segment, text[end:], True, "medium_punctuation"
                continue
            if punct in WEAK_PUNCTUATION:
                if self.allow_comma_split and seg_len >= target_len:
                    return segment, text[end:], True, "weak_punctuation"
                continue
            if punct in TINY_PUNCTUATION:
                if self.allow_comma_split and seg_len >= self._tiny_punctuation_threshold(target_len):
                    return segment, text[end:], True, "tiny_punctuation"
                continue

        force_max = int(self.force_split_max_chars or max_len)
        if len(text) >= force_max:
            cut = self._soft_cut(text, force_max, min_len=min_len, include_soft=True)
            if cut is None:
                cut = force_max
            return text[:cut].strip(), text[cut:], True, "force_split_max_chars"

        if len(text) >= max_len:
            cut = self._soft_cut(text, max_len, min_len=min_len)
            if cut is None:
                cut = max_len
            return text[:cut].strip(), text[cut:], True, "max_chars"

        if len(text) >= target_len:
            cut = self._soft_cut(text, target_len, min_len=min_len, include_soft=self.allow_comma_split or self._emitted_count == 0)
            if cut is not None:
                return text[:cut].strip(), text[cut:], True, "target_chars"
        if (
            self._emitted_count == 0
            and text[-1:] in (WEAK_PUNCTUATION + TINY_PUNCTUATION)
            and len(text.strip()) >= self._tiny_punctuation_threshold(target_len)
        ):
            return text.strip(), "", True, "first_segment_soft_tail"

        if final:
            return text.strip(), "", True, "final_flush"
        return "", text, False, ""

    def _active_limits(self) -> tuple[int, int, int]:
        if self._emitted_count == 0:
            return int(self.first_min_chars), int(self.first_target_chars), int(self.first_max_chars)
        return int(self.min_chars), int(self.target_chars), int(self.max_chars)

    def _log_split(self, segment: str, reason: str) -> None:
        logger.debug(
            "tts text split reason=%s length=%d first_segment=%s text_preview=%s",
            reason,
            len(segment),
            self._emitted_count == 0,
            segment[:80],
        )

    @staticmethod
    def _is_short_reply(segment: str) -> bool:
        normalized = re.sub(r"\s+", "", segment or "")
        return normalized in SHORT_REPLY_SEGMENTS

    @staticmethod
    def _tiny_punctuation_threshold(target_len: int) -> int:
        return max(1, int(target_len * 0.9))

    @staticmethod
    def _soft_cut(text: str, limit: int, *, min_len: int = 1, include_soft: bool = False) -> Optional[int]:
        separators = ("。", "！", "？", "!", "?", "；", ";", "\n")
        if include_soft:
            separators = separators + ("，", ",", "、", " ")
        for sep in separators:
            idx = text.rfind(sep, 0, limit)
            if idx + 1 >= min_len:
                return idx + 1
        return None


def split_streaming_text(text: str, max_chars: int = 80, target_chars: Optional[int] = None) -> List[str]:
    queue = TextSegmentQueue(max_chars=max_chars, target_chars=target_chars)
    queue.push(text)
    return queue.drain()


def iter_segments(chunks: Iterable[str], max_chars: int = 80, target_chars: Optional[int] = None) -> Iterable[str]:
    queue = TextSegmentQueue(max_chars=max_chars, target_chars=target_chars)
    for chunk in chunks:
        queue.push(chunk)
        while True:
            segment = queue.pop_ready()
            if segment is None:
                break
            yield segment
    for segment in queue.drain():
        yield segment
