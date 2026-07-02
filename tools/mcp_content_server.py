"""Tiny JSON-lines MCP-like content server.

This is intentionally dependency-free. Each stdin line is a JSON object:
{"tool":"content.weather","arguments":{"location":"成都"}}
The server writes one JSON response per line to stdout.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, Mapping

try:
    from .content_services import (
        content_by_intent,
        fetch_baidu_weather,
        get_news,
        get_relaxing_content,
        get_story,
        recommend_music,
        tavily_search,
    )
except Exception:
    from content_services import (
        content_by_intent,
        fetch_baidu_weather,
        get_news,
        get_relaxing_content,
        get_story,
        recommend_music,
        tavily_search,
    )


def tool_weather(args: Mapping[str, Any]) -> Dict[str, Any]:
    return fetch_baidu_weather(str(args.get("location") or args.get("city") or "本地"))


def tool_news(args: Mapping[str, Any]) -> Dict[str, Any]:
    return get_news(str(args.get("topic") or args.get("query") or ""))


def tool_music(args: Mapping[str, Any]) -> Dict[str, Any]:
    return recommend_music(str(args.get("query") or args.get("mood") or ""))


def tool_story(args: Mapping[str, Any]) -> Dict[str, Any]:
    return get_story(str(args.get("topic") or args.get("query") or ""))


def tool_relaxing(args: Mapping[str, Any]) -> Dict[str, Any]:
    return get_relaxing_content(str(args.get("query") or ""))


def tool_search(args: Mapping[str, Any]) -> Dict[str, Any]:
    return tavily_search(str(args.get("query") or ""))


TOOLS: Dict[str, Callable[[Mapping[str, Any]], Dict[str, Any]]] = {
    "content.weather": tool_weather,
    "content.news": tool_news,
    "content.music": tool_music,
    "content.story": tool_story,
    "content.relaxing": tool_relaxing,
    "content.search": tool_search,
}


def list_tools() -> Dict[str, Any]:
    return {
        "tools": [
            {"name": name, "description": f"ChatRobot {name} tool"}
            for name in sorted(TOOLS)
        ]
    }


def handle_request(request: Mapping[str, Any]) -> Dict[str, Any]:
    tool = str(request.get("tool") or request.get("name") or "")
    if tool in {"tools/list", "list_tools"}:
        return {"ok": True, "result": list_tools()}
    args = request.get("arguments") or request.get("args") or {}
    if tool not in TOOLS:
        return {"ok": False, "error": f"unknown tool: {tool}", "available": sorted(TOOLS)}
    try:
        return {"ok": True, "tool": tool, "result": TOOLS[tool](args if isinstance(args, Mapping) else {})}
    except Exception as exc:
        return {"ok": False, "tool": tool, "error": str(exc)}


def serve_stdio() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            response = handle_request(request)
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()

