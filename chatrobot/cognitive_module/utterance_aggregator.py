"""Short-turn utterance aggregation before the main chat graph."""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple


LLMCall = Callable[..., Tuple[str, str]]

RISK_KEYWORDS = (
    "胸口很痛",
    "胸口痛",
    "胸口疼",
    "胸口闷",
    "喘不过气",
    "喘不上气",
    "呼吸困难",
    "救命",
    "摔倒",
    "跌倒",
    "站不起来",
    "失去意识",
)

CANCEL_KEYWORDS = ("算了", "不用了", "取消", "先不说了", "不问了")


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _json_object_from_text(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(raw[start : end + 1])
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@dataclass
class UtteranceBuffer:
    segments: List[str] = field(default_factory=list)
    updated_at: float = 0.0


class UtteranceAggregator:
    def __init__(
        self,
        llm_call: LLMCall,
        *,
        max_segments: int = 10,
        history_turns: int = 10,
        pending_expires_ms: int = 3000,
        llm_timeout_s: int = 8,
    ) -> None:
        self._llm_call = llm_call
        self.max_segments = max(1, int(max_segments or 10))
        self.history_turns = max(0, int(history_turns or 10))
        self.pending_expires_ms = max(500, int(pending_expires_ms or 3000))
        self.llm_timeout_s = max(1, int(llm_timeout_s or 8))
        self._buffers: Dict[str, UtteranceBuffer] = {}
        self._lock = threading.Lock()

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._buffers.pop(str(session_id or "default"), None)

    def decide(
        self,
        session_id: str,
        text: str,
        *,
        working_context: Optional[Mapping[str, Any]] = None,
        recent_turns: Optional[List[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        sid = str(session_id or "default")
        clean = _compact_text(text)
        if not clean:
            return self._decision("ready", "", 1.0, "empty_text", 0.0, "empty")

        if self._looks_like_risk(clean):
            self.clear(sid)
            return self._decision("ready", clean, 1.0, "high_risk_bypass", 0.0, "risk_bypass")

        if self._looks_like_cancel(clean):
            self.clear(sid)
            return self._decision("ready", clean, 1.0, "cancel_bypass", 0.0, "cancel_bypass")

        segments = self._append_segment(sid, clean)
        merged_hint = "".join(segments)
        prompt = self._build_prompt(
            segments,
            working_context=working_context or {},
            recent_turns=recent_turns or [],
        )
        started = time.perf_counter()
        try:
            raw, meta = self._llm_call(prompt, retries=1, interval_s=0, timeout_s=self.llm_timeout_s)
        except TypeError:
            try:
                raw, meta = self._llm_call(prompt, retries=1, interval_s=0)
            except TypeError:
                raw, meta = self._llm_call(prompt)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            self.clear(sid)
            return self._fail_open(merged_hint, elapsed_ms, f"llm_error:{exc}")

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        parsed = _json_object_from_text(raw)
        if not parsed:
            self.clear(sid)
            return self._fail_open(merged_hint, elapsed_ms, f"invalid_json {meta}")

        status = str(parsed.get("status") or "").strip().lower()
        merged_text = _compact_text(parsed.get("merged_text") or merged_hint)
        if status not in {"ready", "wait", "clarify"}:
            self.clear(sid)
            return self._fail_open(merged_hint, elapsed_ms, f"invalid_status:{status}")
        if not merged_text:
            self.clear(sid)
            return self._fail_open(merged_hint, elapsed_ms, "empty_merged_text")

        confidence = self._float(parsed.get("confidence"), 0.0)
        reason = _compact_text(parsed.get("reason") or status)
        should_reply = bool(parsed.get("should_reply", status in {"ready", "clarify"}))
        if status in {"ready", "clarify"}:
            self.clear(sid)
        return self._decision(
            status,
            merged_text,
            confidence,
            reason,
            elapsed_ms,
            "llm",
            should_reply=should_reply,
            llm_meta=str(meta or ""),
            raw_output=str(raw or "")[:600],
            segments=segments,
        )

    def _append_segment(self, session_id: str, text: str) -> List[str]:
        now = time.time()
        with self._lock:
            buf = self._buffers.get(session_id)
            if not buf:
                buf = UtteranceBuffer()
            buf.segments.append(text)
            buf.segments = buf.segments[-self.max_segments :]
            buf.updated_at = now
            self._buffers[session_id] = buf
            return list(buf.segments)

    @staticmethod
    def _looks_like_risk(text: str) -> bool:
        return any(word in text for word in RISK_KEYWORDS)

    @staticmethod
    def _looks_like_cancel(text: str) -> bool:
        clean = text.strip(" ，。！？!?")
        return any(word == clean or word in clean for word in CANCEL_KEYWORDS)

    @staticmethod
    def _float(value: Any, default: float) -> float:
        try:
            return float(value)
        except Exception:
            return default

    def _fail_open(self, merged_text: str, elapsed_ms: float, reason: str) -> Dict[str, Any]:
        return self._decision("ready", merged_text, 0.0, f"fail_open:{reason}", elapsed_ms, "fail_open")

    @staticmethod
    def _decision(
        status: str,
        merged_text: str,
        confidence: float,
        reason: str,
        elapsed_ms: float,
        source: str,
        *,
        should_reply: Optional[bool] = None,
        llm_meta: str = "",
        raw_output: str = "",
        segments: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        reply = status in {"ready", "clarify"} if should_reply is None else bool(should_reply)
        return {
            "status": status,
            "merged_text": merged_text,
            "confidence": round(float(confidence), 3),
            "reason": reason,
            "should_reply": reply,
            "elapsed_ms": round(float(elapsed_ms or 0.0), 2),
            "source": source,
            "llm_meta": llm_meta,
            "raw_output": raw_output,
            "segments": list(segments or []),
            "node_timings": [{"node": "utterance_aggregation.llm", "elapsed_ms": round(float(elapsed_ms or 0.0), 2)}],
        }

    def _build_prompt(
        self,
        segments: List[str],
        *,
        working_context: Mapping[str, Any],
        recent_turns: List[Mapping[str, Any]],
    ) -> str:
        context = {
            "current_segments": segments[-self.max_segments :],
            "merged_hint": "".join(segments[-self.max_segments :]),
            "working_context": working_context,
            "recent_turns": recent_turns[-self.history_turns :] if self.history_turns else [],
        }
        return (
            "你是聊天机器人在正式回复前的断句整合判断器。用户多为老人，说话可能很慢，"
            "ASR/VAD 可能把同一句话切成多个片段。\n"
            "请只输出一个 JSON 对象，不要输出解释文字。\n"
            "判断规则：\n"
            "1. current_segments 是同一次用户说话的断句历史，不是多轮完整对话。\n"
            "2. 如果这些片段已经能整合为一条可回复输入，status=ready。\n"
            "3. 如果明显还缺主语、地点、询问目标、动作或关键槽位，status=wait。\n"
            "4. 如果上下文显示当前短句是在回答上一轮追问，也可以 status=ready。\n"
            "5. merged_text 必须是准备交给正式对话流程的用户文本。\n"
            "JSON schema: {\"status\":\"ready|wait|clarify\",\"merged_text\":\"...\",\"confidence\":0.0,\"reason\":\"...\",\"should_reply\":true}\n"
            f"输入上下文：\n{json.dumps(context, ensure_ascii=False)}"
        )
