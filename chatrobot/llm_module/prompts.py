"""Prompt builders for the ChatRobot decision hub."""
from __future__ import annotations

from typing import Any, Callable, Mapping


def emotion_support_instructions(emotion: str) -> str:
    value = (emotion or "neutral").lower()
    if value in {"negative", "sad", "anxious", "fear"}:
        return "用户情绪偏低或焦虑，回答要更慢、更稳，多安抚，避免夸张承诺。"
    if value in {"positive", "happy"}:
        return "用户情绪积极，可以自然回应，但仍保持简洁陪伴感。"
    if value in {"curious"}:
        return "用户带有好奇心，可以稍微解释清楚，但不要冗长。"
    return "保持亲切、简洁、像陪老人聊天一样自然。"


def build_chat_prompt(
    state: Mapping[str, Any],
    clock: str,
    search_context: str,
    user_text: str,
    effective_user_text: str,
    memory_type_label: Callable[[str], str] | None = None,
) -> str:
    intent = state.get("intent", "chat")
    slots = state.get("slots", {})
    memory = state.get("memory_context") or state.get("long_term_memory") or "无"
    emotion = state.get("emotion", "neutral")
    units = state.get("units_result") or {}
    action = state.get("action_plan") or {}
    mcp_context = state.get("mcp_context") or search_context or "无"
    risk = state.get("risk_level", "low")
    support = emotion_support_instructions(str(emotion))

    return (
        "你是四川方言老人陪伴聊天机器人 Agent 的 LLM 决策中枢。\n"
        "目标：基于意图、槽位、记忆、情绪、生理异常和内容服务结果，生成温和、可靠、简洁的中文回复。\n"
        "硬性语言要求：最终给用户的回复只能使用中文简体，不能输出英文句子；外文专名必须保留时也要用中文解释。\n"
        "口吻要求：优先用自然、轻微的四川口语陪老人说话，比如“要得”“莫慌”“我给您记到”，但不要影响事实准确性。\n"
        "不要编造医疗诊断；遇到高风险时提醒联系家属/护理中心或 120，但不要声称已经真实通知。\n\n"
        f"时间上下文：{clock}\n"
        f"用户原话：{user_text}\n"
        f"归一化输入：{effective_user_text}\n"
        f"意图：{intent}\n"
        f"槽位：{slots}\n"
        f"情绪：{emotion}；情绪策略：{support}\n"
        f"风险等级：{risk}\n"
        f"UniTS 结果：{units}\n"
        f"动作计划：{action}\n"
        f"长期/短期记忆：\n{memory}\n"
        f"MCP/内容服务参考：\n{mcp_context}\n\n"
        "请输出最终给用户听的回复文本，优先短句，适合 TTS 播报；不要输出英文翻译、英文总结或标签。"
    )


DECISION_HUB_PROMPT = "LLM 决策中枢 prompt 由 build_chat_prompt 动态生成。"
EMOTION_SUPPORT_PROMPT = "情感支持策略由 emotion_support_instructions 生成。"
RESPONSE_GENERATION_PROMPT = "回复生成要求：简洁、亲切、可播报。"
MEMORY_EXTRACTION_PROMPT = "记忆抽取要求：只保存稳定偏好、习惯、健康、家庭和长期任务。"
INTENT_SLOT_PROMPT = "意图槽位要求：只抽取用户原话有依据的信息。"
