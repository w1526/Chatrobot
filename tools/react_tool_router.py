"""ReACT tool routing helpers.

The router is intentionally deterministic and side-effect light. It converts
the LLM decision-center state into a stable tool plan, then the graph executes
the selected tool node and injects the structured result back into the center.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Mapping

try:
    from .reminder_tool import looks_like_reminder_tool_request
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_tool import looks_like_reminder_tool_request


REALTIME_HINTS = (
    "今年",
    "去年",
    "最近",
    "最新",
    "现在",
    "刚刚",
    "目前",
    "当前",
    "新闻",
    "冠军",
    "比赛",
    "排名",
    "政策",
    "养老金",
    "开门",
    "营业",
    "附近",
    "医院",
    "天气",
    "气温",
    "澳网",
    "斯诺克",
    "世锦赛",
)

MCP_CONTENT_MAP = {
    "天气": "weather",
    "气温": "weather",
    "新闻": "news",
    "音乐": "music",
    "听歌": "music",
    "故事": "story",
    "龙门阵": "story",
    "笑话": "joke",
    "防诈骗": "anti_fraud",
    "反诈": "anti_fraud",
    "健康科普": "health_knowledge",
    "养生": "health_knowledge",
    "节日": "calendar",
    "农历": "calendar",
    "空气质量": "air_quality",
    "生活建议": "life_advice",
    "家属留言": "family_message",
    "附近": "nearby_service",
}

ACTION_HINTS = (
    "提醒我",
    "帮我提醒",
    "设个提醒",
    "创建提醒",
    "播放",
    "通知家属",
    "联系家属",
    "给家里人发",
)


def route_react_tool(state: Mapping[str, Any]) -> Dict[str, Any]:
    text = str(state.get("normalized_text") or state.get("user_text") or state.get("raw_user_text") or "").strip()
    decision = state.get("decision_result") if isinstance(state.get("decision_result"), Mapping) else {}
    slots = state.get("slots") if isinstance(state.get("slots"), Mapping) else {}
    intent = str(state.get("intent") or decision.get("intent") or "chat")
    hint = str(decision.get("tool_hint") or "")
    raw_hint = str(decision.get("tool_hint") or "")
    query = str(decision.get("tool_query") or text).strip()
    if not query or query in {"tavily_search", "mcp_content", "action_executor"}:
        query = text

    if any(h in text for h in ACTION_HINTS) or intent in {"set_reminder", "reminder", "reminder_create", "contact_family"} or looks_like_reminder_tool_request(text):
        return _plan("action_executor", "action.execute", query, "用户请求执行本地动作", intent=intent)

    content_type = _detect_content_type(text, slots)
    if content_type and content_type in {"anti_fraud", "story", "joke", "health_knowledge", "music", "calendar", "life_advice", "family_message"}:
        return _plan("mcp_content", f"content.{content_type}", query, "适合本地/MCP内容服务", content_type, intent)

    if "tavily" in hint.lower() or "bocha" in hint.lower() or _needs_tavily(text):
        return _plan("tavily_search", "bocha.web_search", query, "问题涉及实时或外部事实", intent=intent)

    if content_type:
        return _plan("mcp_content", f"content.{content_type}", query, "内容服务或附近服务请求", content_type, intent)

    if bool(decision.get("need_tool")):
        return _plan("tavily_search", "bocha.web_search", query, "LLM决策中心要求外部工具", intent=intent)

    return {
        "need_tool": False,
        "tool_type": "none",
        "tool_name": "none",
        "query": "",
        "content_type": "",
        "reason": "no_tool_needed",
        "risk_level": str(state.get("risk_level") or "normal"),
        "tavily_configured": bool(os.getenv("BOCHA_API_KEY", "").strip()),
    }


def _plan(
    tool_type: str,
    tool_name: str,
    query: str,
    reason: str,
    content_type: str = "",
    intent: str = "chat",
) -> Dict[str, Any]:
    return {
        "need_tool": tool_type != "none",
        "tool_type": tool_type,
        "tool_name": tool_name,
        "query": query,
        "content_type": content_type,
        "reason": reason,
        "risk_level": "normal",
        "intent": intent,
        "tavily_configured": bool(os.getenv("BOCHA_API_KEY", "").strip()),
    }


def _needs_tavily(text: str) -> bool:
    if not text:
        return False
    if any(h in text for h in REALTIME_HINTS):
        return True
    if re.search(r"(谁|哪里|家乡|结果|比分|获得|夺冠|冠军|第几|排名).*(今年|去年|最近|昨天|今天|最新)", text):
        return True
    return False


def _detect_content_type(text: str, slots: Mapping[str, Any]) -> str:
    for key, value in MCP_CONTENT_MAP.items():
        if key in text:
            return value
    raw = str(slots.get("content_type") or "").strip()
    aliases = {
        "story": "story",
        "music": "music",
        "joke": "joke",
        "news": "news",
        "weather": "weather",
        "anti_fraud": "anti_fraud",
        "health": "health_knowledge",
    }
    if raw in aliases:
        return aliases[raw]
    return ""
