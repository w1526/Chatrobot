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


VALID_ACTIONS = {"respond", "respond_final", "retrieve_memory", "use_tool", "create_reminder", "clarify", "high_risk"}
VALID_VERDICTS = {"approve", "revise"}
VALID_RISK_LEVELS = {"none", "low", "medium", "high", "normal"}


@dataclass(frozen=True)
class PolicyDecision:
    next_action: str = "respond"
    dialogue_act: str = "chat"
    confidence: str = "medium"
    user_meaning: str = ""
    reason: str = ""
    risk_level: str = ""
    risk_reason: str = ""
    response_style: str = ""
    tool_name: str = ""
    tool_query: str = ""
    memory_query: str = ""
    clarification_question: str = ""
    slots: dict[str, Any] | None = None
    missing_slots: list[str] | None = None
    final_response: str = ""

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
        "direct_respond": "respond_final",
        "direct_response": "respond_final",
        "respond_direct": "respond_final",
        "answer_final": "respond_final",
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
    risk_level = str(data.get("risk_level") or "").strip().lower()
    if risk_level not in VALID_RISK_LEVELS:
        risk_level = ""
    return PolicyDecision(
        next_action=_clean_action(data.get("next_action") or data.get("action")),
        dialogue_act=str(data.get("dialogue_act") or data.get("intent") or "chat").strip() or "chat",
        confidence=str(data.get("confidence") or "medium").strip() or "medium",
        user_meaning=str(data.get("user_meaning") or data.get("meaning") or "").strip(),
        reason=str(data.get("reason") or "").strip(),
        risk_level=risk_level,
        risk_reason=str(data.get("risk_reason") or "").strip(),
        response_style=str(data.get("response_style") or data.get("response_plan") or "").strip(),
        tool_name=str(data.get("tool_name") or data.get("tool") or "").strip(),
        tool_query=str(data.get("tool_query") or data.get("query") or "").strip(),
        memory_query=str(data.get("memory_query") or "").strip(),
        clarification_question=str(data.get("clarification_question") or data.get("question") or "").strip(),
        slots=dict(slots) if isinstance(slots, Mapping) else {},
        missing_slots=[str(slot) for slot in (missing_slots or []) if str(slot or "").strip()]
        if isinstance(missing_slots, list)
        else [],
        final_response=str(data.get("final_response") or data.get("answer") or data.get("response") or "").strip(),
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
            risk_level="high" if action == "high_risk" else policy.risk_level,
            risk_reason=policy.risk_reason,
            response_style=critic.corrected_response_style or policy.response_style,
            tool_name=policy.tool_name if action in {"use_tool", "create_reminder"} else "",
            tool_query=policy.tool_query if action in {"use_tool", "create_reminder"} else "",
            memory_query=policy.memory_query if action == "retrieve_memory" else "",
            clarification_question=critic.corrected_question if action == "clarify" else "",
            slots=dict(policy.slots or {}),
            missing_slots=list(policy.missing_slots or []),
            final_response=policy.final_response if action == "respond_final" else "",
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
        "Dialogue Policy：你是老人陪伴机器人系统的统一 LLM 决策中枢。\n"
        "你的任务是根据用户输入、上下文、记忆观察、工具观察和风险信息，判断下一步动作。"
        "你和最终回复使用同一个核心 LLM，但只有 next_action=respond_final 时，final_response 才是本轮最终回复；"
        "其它动作只输出策略字段，final_response 必须为空。\n"
        "请只输出一行合法 JSON，不要 Markdown，不要解释，不要输出 JSON 以外的文字。\n"
        "可用 next_action：respond_final、respond、retrieve_memory、use_tool、create_reminder、clarify、high_risk。\n"
        "可用 dialogue_act：greeting, chat, emotion_share, health_state_share, health_consult, health_emergency, "
        "weather_query, reminder_create, memory_query, memory_update, memory_candidate, self_disclosure, "
        "preference_share, content_request, cancel。\n"
        "重要边界：retrieve_memory 只表示记忆检索，不表示记忆写入；"
        "用户表达新的稳定信息、偏好、家庭关系、生活习惯时，dialogue_act 可为 memory_candidate/self_disclosure/preference_share/memory_update，"
        "但不要因此选择 retrieve_memory，记忆写入由独立 memory_writer 算法处理；"
        "respond 不是最终回复，只表示当前无需继续调用记忆、工具、提醒或高风险模块；"
        "只有 respond_final 可以填写 final_response。\n"
        "respond_final 只允许用于简单问候、普通闲聊、轻度情绪陪伴，并且必须同时满足："
        "dialogue_act 属于 greeting/chat/emotion_share；missing_slots=[]；不需要记忆检索；不需要工具；不需要提醒；"
        "不涉及天气、新闻、实时事实、赛事赛果；不涉及健康咨询、身体不适或安全风险；"
        "不涉及内容服务或动作执行；不承接上轮未完成任务；risk_level 为 none 或 low；"
        "可以安全自然地直接回复，且不会编造记忆、天气、新闻、工具结果。\n"
        "以下情况禁止 respond_final：天气、新闻、实时事实、世界杯、赛事赛果、提醒、健康咨询、身体不适、记忆查询、"
        "内容服务、动作执行、缺槽任务、承接上轮任务、ASR 明显不可靠、传感器风险、需要工具或长期记忆的信息。\n"
        "动作选择优先级：1. 有 high 风险 -> high_risk；2. 明确查询长期记忆且记忆轮次未满 -> retrieve_memory；"
        "3. 创建提醒且 reminder_content 和 time 完整 -> create_reminder；4. 创建提醒但缺 reminder_content 或 time -> clarify；"
        "5. 需要天气、搜索、内容服务、动作执行、健康辅助处理 -> use_tool；6. 明确任务缺少必填槽位 -> clarify；"
        "7. 满足快路径条件 -> respond_final；8. 其它情况 -> respond。\n"
        "槽位规则：slots 填已识别槽位；missing_slots 只能填下列当前代码支持的必填槽位名，"
        "不能输出自然语言描述，不能输出 llm_clarification。\n"
        "必填槽位：weather_query：city；reminder_create：reminder_content, time；content_request：content_type；"
        "memory_query：query_type；health_consult：symptom。"
        "health_state_share/memory_update/memory_candidate/self_disclosure/preference_share 没有必填槽位，可在 slots 中填写 symptom、content、memory_type 等已识别信息。\n"
        "槽位判断补充：“明天会不会下雨”：date=tomorrow；如果当前输入没有城市且上下文/记忆没有可靠默认城市，city 缺失；"
        "“提醒我吃药”：reminder_content=吃药，缺 time；“等会儿提醒我一下”：缺 reminder_content，可把 time 识别为 等会儿；"
        "“放点东西听”：缺 content_type；“我上次喜欢啥歌”：memory_query，query_type=preference，target=喜欢的歌；"
        "“我头有点晕”：health_state_share 或 health_consult，symptom=头晕，不要因缺持续时间而判 symptom 缺失。\n"
        "工具规则：当 next_action=use_tool 时，tool_name 只能为 weather_tool、content_service、web_search、action_executor、health_tool；"
        "weather_tool 映射天气；content_service 映射音乐、有声书、广播、故事等；web_search 映射新闻、实时事实、赛事赛果、联网搜索；"
        "action_executor 映射系统动作；health_tool 映射健康辅助处理。"
        "当 next_action=create_reminder 时，tool_name 必须为 reminder_tool，tool_query 必须包含提醒时间和提醒内容；"
        "若提醒时间或内容缺失，必须选择 clarify。\n"
        "风险规则：risk_level 只能为 none, low, medium, high。none=普通问候、闲聊、无风险任务；"
        "low=轻微负面情绪、轻度孤独、抱怨但无危险倾向；"
        "medium=头晕、心慌、明显不舒服、持续疼痛、强烈低落、轻中度传感器异常，禁止 respond_final；"
        "high=明确求救、胸痛、严重胸闷、喘不过气、呼吸困难、摔倒无法起身、意识不清、说话含糊、单侧无力、嘴歪、"
        "疑似中风、自伤自杀倾向、严重传感器异常，必须 high_risk。\n"
        f"轮次控制：memory={memory_rounds}/{max_memory_rounds}，tool={tool_rounds}/{max_tool_rounds}。"
        "若记忆轮次已满，不要再 retrieve_memory；若工具轮次已满，不要再 use_tool；"
        "已有足够 memory_results 或 tool_results 时，选择 respond，不要重复调用；high_risk 不受轮次限制。\n"
        "输出 JSON 字段固定如下，不能增加或删除："
        "{\"next_action\":\"\",\"dialogue_act\":\"\",\"confidence\":0.0,\"user_meaning\":\"\",\"reason\":\"\","
        "\"risk_level\":\"\",\"risk_reason\":\"\",\"response_style\":\"\",\"tool_name\":\"\",\"tool_query\":\"\","
        "\"memory_query\":\"\",\"clarification_question\":\"\",\"slots\":{},\"missing_slots\":[],\"final_response\":\"\"}\n"
        "字段约束：respond_final：final_response 必填，其它执行字段为空，missing_slots=[]；"
        "respond：final_response/tool_name/tool_query/memory_query/clarification_question 为空；"
        "retrieve_memory：memory_query 必填，其它执行字段为空；"
        "use_tool：tool_name 和 tool_query 必填，memory_query/final_response/clarification_question 为空；"
        "create_reminder：tool_name=reminder_tool，tool_query 必填，final_response/memory_query/clarification_question 为空；"
        "clarify：clarification_question 必填，missing_slots 非空，final_response/tool_name/tool_query/memory_query 为空；"
        "high_risk：risk_level=high，risk_reason 必填，final_response/tool_name/tool_query/memory_query/clarification_question 为空。\n"
        "输入：\n"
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
