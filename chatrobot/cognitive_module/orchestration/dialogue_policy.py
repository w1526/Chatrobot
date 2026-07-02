"""Dialogue policy and critic prompt helpers.

This module deliberately contains no business keyword router. It only defines
the structured contract for asking the configured core LLM to choose and review
the next conversational action.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping


VALID_ACTIONS = {"respond", "retrieve_memory", "use_tool", "create_reminder", "clarify", "high_risk"}
VALID_VERDICTS = {"approve", "revise"}


@dataclass(frozen=True)
class PolicyDecision:
    next_action: str = "respond"
    dialogue_act: str = "chat"
    confidence: str = "medium"
    user_meaning: str = ""
    reason: str = ""
    response_style: str = ""
    tool_name: str = ""
    tool_query: str = ""
    memory_query: str = ""
    clarification_question: str = ""
    slots: dict[str, Any] | None = None
    missing_slots: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CriticDecision:
    verdict: str = "approve"
    reason: str = ""
    corrected_next_action: str = ""
    corrected_response_style: str = ""
    corrected_question: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def json_object_from_text(text: Any) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _clean_action(value: Any) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    aliases = {
        "answer": "respond",
        "final": "respond",
        "final_answer": "respond",
        "memory": "retrieve_memory",
        "search_memory": "retrieve_memory",
        "tool": "use_tool",
        "call_tool": "use_tool",
        "tool_call": "use_tool",
        "search": "use_tool",
        "web_search": "use_tool",
        "search_web": "use_tool",
        "use_external_tool": "use_tool",
        "ask_user": "clarify",
        "emergency": "high_risk",
        "reject_high_risk": "high_risk",
    }
    action = aliases.get(raw, raw)
    return action if action in VALID_ACTIONS else "respond"


def normalize_policy(obj: Mapping[str, Any] | None) -> PolicyDecision:
    data = dict(obj or {})
    slots = data.get("slots")
    missing_slots = data.get("missing_slots")
    return PolicyDecision(
        next_action=_clean_action(data.get("next_action") or data.get("action")),
        dialogue_act=str(data.get("dialogue_act") or data.get("intent") or "chat").strip() or "chat",
        confidence=str(data.get("confidence") or "medium").strip() or "medium",
        user_meaning=str(data.get("user_meaning") or data.get("meaning") or "").strip(),
        reason=str(data.get("reason") or "").strip(),
        response_style=str(data.get("response_style") or data.get("response_plan") or "").strip(),
        tool_name=str(data.get("tool_name") or data.get("tool") or "").strip(),
        tool_query=str(data.get("tool_query") or data.get("query") or "").strip(),
        memory_query=str(data.get("memory_query") or "").strip(),
        clarification_question=str(data.get("clarification_question") or data.get("question") or "").strip(),
        slots=dict(slots) if isinstance(slots, Mapping) else {},
        missing_slots=[str(slot) for slot in (missing_slots or []) if str(slot or "").strip()]
        if isinstance(missing_slots, list)
        else [],
    )


def normalize_critic(obj: Mapping[str, Any] | None) -> CriticDecision:
    data = dict(obj or {})
    verdict = str(data.get("verdict") or "approve").strip().lower()
    if verdict not in VALID_VERDICTS:
        verdict = "approve"
    return CriticDecision(
        verdict=verdict,
        reason=str(data.get("reason") or "").strip(),
        corrected_next_action=_clean_action(data.get("corrected_next_action") or data.get("next_action"))
        if data.get("corrected_next_action") or data.get("next_action")
        else "",
        corrected_response_style=str(data.get("corrected_response_style") or data.get("response_style") or "").strip(),
        corrected_question=str(data.get("corrected_question") or data.get("clarification_question") or "").strip(),
    )


def apply_critic(policy: PolicyDecision, critic: CriticDecision) -> tuple[PolicyDecision, str]:
    if critic.verdict != "revise":
        return policy, "policy"
    action = critic.corrected_next_action or policy.next_action
    return (
        PolicyDecision(
            next_action=action,
            dialogue_act=policy.dialogue_act,
            confidence=policy.confidence,
            user_meaning=policy.user_meaning,
            reason=critic.reason or policy.reason,
            response_style=critic.corrected_response_style or policy.response_style,
            tool_name=policy.tool_name if action in {"use_tool", "create_reminder"} else "",
            tool_query=policy.tool_query if action in {"use_tool", "create_reminder"} else "",
            memory_query=policy.memory_query if action == "retrieve_memory" else "",
            clarification_question=critic.corrected_question if action == "clarify" else "",
            slots=dict(policy.slots or {}),
            missing_slots=list(policy.missing_slots or []),
        ),
        "critic_revision",
    )


def compact_observation(value: Any, limit: int = 1200) -> str:
    if not value:
        return "无"
    try:
        text = json.dumps(value, ensure_ascii=False)
    except Exception:
        text = str(value)
    return text[:limit] + ("..." if len(text) > limit else "")


def build_policy_prompt(
    *,
    clock: str,
    user_text: str,
    normalized_text: str,
    persona_block: str,
    emotion: str,
    working_context: Mapping[str, Any],
    memory_results: Any,
    tool_results: Any,
    sensor_risk_context: Any,
    memory_rounds: int,
    tool_rounds: int,
    max_memory_rounds: int,
    max_tool_rounds: int,
) -> str:
    return (
        "Dialogue Policy：你是对话策略员，只判断下一步动作，不要输出最终自然语言回复。\n"
        "你和最终回复使用同一个核心 LLM，但当前角色只负责策略判断。\n"
        "请只输出一行 JSON，不要 Markdown。\n"
        "可用 next_action：respond、retrieve_memory、use_tool、create_reminder、clarify、high_risk。\n"
        "默认应选择 respond；只有用户明确需要记忆、工具、提醒、必要追问或高风险干预时才选择其他动作。\n"
        "clarify 只能在不追问就无法完成用户明确请求时使用；不要因为普通问候、嗯、哦、好的而追问。\n"
        "use_tool/create_reminder/retrieve_memory 必须给出 tool_query 或 memory_query；respond 时这些字段留空。\n"
        "当 next_action=clarify 时，dialogue_act 必须是被追问的真实任务意图，并填写 slots 和 missing_slots；"
        "missing_slots 只能使用该意图的必填槽位名，不要输出 llm_clarification。\n"
        "JSON 字段：next_action, dialogue_act, confidence, user_meaning, reason, response_style, "
        "tool_name, tool_query, memory_query, clarification_question, slots, missing_slots。\n"
        f"当前时间: {clock}\n"
        f"{persona_block}"
        f"用户文本: {user_text}\n"
        f"归一化文本: {normalized_text}\n"
        f"情绪参考: {emotion}\n"
        f"工作上下文: {compact_observation(working_context)}\n"
        f"已执行记忆观察: {compact_observation(memory_results)}\n"
        f"已执行工具观察: {compact_observation(tool_results)}\n"
        f"传感器/高风险上下文: {compact_observation(sensor_risk_context)}\n"
        f"轮次: memory={memory_rounds}/{max_memory_rounds}, tool={tool_rounds}/{max_tool_rounds}\n"
    )


def build_critic_prompt(
    *,
    user_text: str,
    normalized_text: str,
    persona_block: str,
    policy_decision: Mapping[str, Any],
    working_context: Mapping[str, Any],
) -> str:
    return (
        "Dialogue Critic：你是对话审稿人，复核策略员的下一步动作是否像真人对话、是否答非所问、是否误触发工具/记忆/追问。\n"
        "请只输出一行 JSON，不要 Markdown。\n"
        "如果策略合理，输出 verdict=approve。若不合理，输出 verdict=revise，并给 corrected_next_action。\n"
        "尤其注意：普通问候、寒暄、嗯、哦、好的，通常应该 respond；不应机械 clarify。\n"
        "保留高风险优先原则；不要把真实高风险降级。\n"
        "JSON 字段：verdict, reason, corrected_next_action, corrected_response_style, corrected_question。\n"
        f"{persona_block}"
        f"用户文本: {user_text}\n"
        f"归一化文本: {normalized_text}\n"
        f"工作上下文: {compact_observation(working_context)}\n"
        f"策略员决策: {json.dumps(dict(policy_decision or {}), ensure_ascii=False)}\n"
    )
