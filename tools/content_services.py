"""Content service wrappers for weather, news, music, stories and relaxing content."""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Mapping

try:
    import requests
except Exception:  # pragma: no cover - optional dependency
    requests = None  # type: ignore

try:
    from .search_web import search_web as _tavily_search_web
except Exception:
    from search_web import search_web as _tavily_search_web


BOCHA_API_KEY = os.getenv("BOCHA_API_KEY", "").strip()
BOCHA_MAX_RESULTS = max(1, min(10, int(os.getenv("BOCHA_MAX_RESULTS", os.getenv("TAVILY_MAX_RESULTS", "3")))))
BOCHA_HTTP_TIMEOUT = max(3, int(os.getenv("BOCHA_HTTP_TIMEOUT", os.getenv("TAVILY_HTTP_TIMEOUT", "15"))))
TAVILY_API_KEY = BOCHA_API_KEY
TAVILY_SEARCH_DEPTH = "basic"
TAVILY_MAX_RESULTS = BOCHA_MAX_RESULTS
TAVILY_HTTP_TIMEOUT = BOCHA_HTTP_TIMEOUT
CONTENT_REAL_HTTP_ENABLED = os.getenv("CONTENT_REAL_HTTP_ENABLED", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def should_search(text: str) -> bool:
    t = text or ""
    hints = (
        "天气",
        "气温",
        "新闻",
        "头条",
        "热点",
        "音乐",
        "听歌",
        "故事",
        "摆个故事",
        "舒缓",
        "推荐点",
        "今天听",
        "搜索",
        "查一下",
    )
    return any(h in t for h in hints)


def fetch_baidu_weather(location: str, session_id: str = "", user_text: str = "") -> Dict[str, Any]:
    """Return weather data.

    Real HTTP is disabled by default. The offline response keeps the contract
    stable for graph tests without pretending to be authoritative.
    """
    city = (location or "本地").strip()
    if CONTENT_REAL_HTTP_ENABLED and requests is not None:
        # Placeholder for a real provider. Kept conservative because this
        # rebuild step must not depend on external network availability.
        pass
    return {
        "ok": True,
        "provider": "offline_weather_stub",
        "city": city,
        "date": "今天",
        "summary": f"{city}天气服务已接入占位结果；正式环境请配置真实天气提供方。",
        "temperature": "",
        "humidity": "",
        "wind": "",
        "url": "",
        "session_id": session_id,
        "user_text": user_text,
    }


def build_weather_context_from_baidu(data: Mapping[str, Any]) -> str:
    if not data:
        return ""
    city = data.get("city") or data.get("location") or "本地"
    summary = data.get("summary") or "暂无天气摘要"
    parts = [f"天气服务({data.get('provider', 'weather_provider')}): {city} - {summary}"]
    for key, label in (("temperature", "温度"), ("humidity", "湿度"), ("wind", "风况")):
        value = data.get(key)
        if value:
            parts.append(f"{label}: {value}")
    return "\n".join(parts)


def build_weather_answer_from_baidu(data: Mapping[str, Any], requested_date: str | None = None) -> str:
    if not data or not data.get("ok"):
        return ""
    date = requested_date or data.get("date") or "今天"
    city = data.get("city") or "本地"
    summary = data.get("summary") or "天气结果暂不可用"
    return f"{city}{date}的天气：{summary}"


def tavily_search(query: str, session_id: str = "", user_text: str = "") -> Dict[str, Any]:
    return search_web(query, session_id=session_id, user_text=user_text)


def search_web(query: str, session_id: str = "", user_text: str = "") -> Dict[str, Any]:
    if not CONTENT_REAL_HTTP_ENABLED:
        return _offline_search_result(query, session_id, user_text, error="CONTENT_REAL_HTTP_ENABLED disabled")
    result = _tavily_search_web(
        query,
        max_results=TAVILY_MAX_RESULTS,
        bocha_api_key=TAVILY_API_KEY,
        timeout=TAVILY_HTTP_TIMEOUT,
        requests_module=requests,
    )
    result["provider"] = result.get("provider") or "bocha"
    result["tool_name"] = "bocha.web_search"
    return result


def build_search_context_from_tavily(data: Mapping[str, Any]) -> str:
    answer = str(data.get("answer") or "").strip()
    results = data.get("results") or []
    lines: List[str] = []
    if answer:
        lines.append(f"搜索摘要: {answer}")
    for idx, item in enumerate(results[:5], 1):
        if not isinstance(item, Mapping):
            continue
        title = item.get("title") or f"结果{idx}"
        content = item.get("content") or item.get("snippet") or ""
        url = item.get("url") or ""
        line = f"{idx}. {title}: {content}"
        if url:
            line += f" ({url})"
        lines.append(line)
    if not lines and data.get("error"):
        lines.append(f"搜索服务暂不可用: {data.get('error')}")
    return "\n".join(lines)


def get_news(topic: str = "") -> Dict[str, Any]:
    topic_text = topic or "适合老人关注的今日新闻"
    return _offline_search_result(f"{topic_text} 新闻", "", topic_text, service="news")


def recommend_music(query: str = "") -> Dict[str, Any]:
    mood = query or "舒缓"
    return {
        "ok": True,
        "provider": "offline_music_stub",
        "results": [
            {"title": "轻柔民乐", "content": f"适合现在听的{mood}音乐，节奏慢一些。"},
            {"title": "经典老歌", "content": "可选择熟悉旋律，便于陪伴和放松。"},
        ],
    }


def get_story(topic: str = "") -> Dict[str, Any]:
    subject = topic or "四川老街"
    return {
        "ok": True,
        "provider": "offline_story_stub",
        "answer": f"可以讲一个关于{subject}的温和小故事，语速放慢，适合陪伴场景。",
        "results": [{"title": "故事建议", "content": f"{subject}、邻里、家常、回忆。"}],
    }


def get_relaxing_content(query: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "provider": "offline_relaxing_stub",
        "answer": "推荐一段舒缓呼吸引导：慢慢吸气，停一小会儿，再慢慢呼气，配合轻音乐。",
        "results": [
            {"title": "呼吸放松", "content": "4秒吸气，2秒停顿，6秒呼气。"},
            {"title": "舒缓内容", "content": query or "轻音乐、自然声、慢节奏故事。"},
        ],
    }


def get_anti_fraud_story(query: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "provider": "offline_anti_fraud_stub",
        "answer": (
            "王大爷接到电话，说医保卡异常，要他马上转钱。"
            "他没有慌，先挂电话，再打官方电话核实，发现是骗局。"
            "以后遇到要验证码、要转账、说家人出事的电话，先停一停，问问家人或社区。"
        ),
        "results": [{"title": "防诈骗小故事", "content": query or "电话诈骗、验证码、转账提醒"}],
    }


def get_joke(query: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "provider": "offline_joke_stub",
        "answer": "老张说自己记性好，出门买菜忘了买菜，倒把邻居的笑声带回来了。",
        "results": [{"title": "轻松笑话", "content": query or "适合老人听的轻松笑话"}],
    }


def content_by_intent(intent: str, query: str, slots: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    slots = dict(slots or {})
    content_type = str(slots.get("content_type") or "").strip()
    if content_type in {"anti_fraud", "防诈骗", "反诈"}:
        return get_anti_fraud_story(query)
    if content_type in {"joke", "笑话"}:
        return get_joke(query)
    if content_type in {"health_knowledge", "健康科普"}:
        return {
            "ok": True,
            "provider": "offline_health_knowledge_stub",
            "answer": "健康科普要以医生建议为准：规律作息、按医嘱用药，胸闷气短等急症要及时就医。",
            "results": [{"title": "健康科普", "content": query}],
        }
    if intent in {"query_weather", "weather_query"}:
        return fetch_baidu_weather(str(slots.get("location") or slots.get("city") or query or "本地"))
    if intent == "news_query":
        return get_news(str(slots.get("topic") or query))
    if intent in {"music_query", "music_request"}:
        return recommend_music(query)
    if intent in {"story_request", "content_request"}:
        content_type = str(slots.get("content_type") or "").strip()
        if content_type in {"story", "故事"}:
            return get_story(query)
        if content_type in {"music", "song", "歌曲"}:
            return recommend_music(query)
        if content_type in {"soothing", "relaxing", "舒缓"}:
            return get_relaxing_content(query)
        return get_story(query)
    if intent == "relaxing_content":
        return get_relaxing_content(query)
    return tavily_search(query)


def _offline_search_result(
    query: str,
    session_id: str = "",
    user_text: str = "",
    *,
    service: str = "search",
    error: str = "",
) -> Dict[str, Any]:
    return {
        "ok": True,
        "provider": f"offline_{service}_stub",
        "answer": f"已收到内容服务请求：{query}。当前为离线占位结果，正式环境可配置 Bocha/天气/新闻服务。",
        "results": [
            {
                "title": "离线内容服务占位",
                "url": "",
                "content": f"query={query}; user_text={user_text}; generated_at={datetime.now().isoformat(timespec='seconds')}",
            }
        ],
        "session_id": session_id,
        "error": error,
    }
