"""Local MCP content client facade.

For this rebuild step the default implementation calls local content service
functions directly. A stdio JSON-lines bridge can be added later without
changing the public function names used by graph.py.
"""
from __future__ import annotations

from typing import Any, Dict

try:
    from .content_services import fetch_baidu_weather, tavily_search
except Exception:
    from content_services import fetch_baidu_weather, tavily_search


class MCPContentClientError(RuntimeError):
    pass


def mcp_fetch_baidu_weather(location: str, session_id: str = "", user_text: str = "") -> Dict[str, Any]:
    try:
        return fetch_baidu_weather(location, session_id=session_id, user_text=user_text)
    except Exception as exc:
        raise MCPContentClientError(str(exc)) from exc


def mcp_tavily_search(query: str, session_id: str = "", user_text: str = "") -> Dict[str, Any]:
    try:
        return tavily_search(query, session_id=session_id, user_text=user_text)
    except Exception as exc:
        raise MCPContentClientError(str(exc)) from exc


class LocalMCPContentClient:
    def call_tool(self, name: str, arguments: Dict[str, Any] | None = None) -> Dict[str, Any]:
        args = dict(arguments or {})
        if name in {"content.weather", "weather"}:
            return mcp_fetch_baidu_weather(str(args.get("location") or args.get("city") or "本地"))
        if name in {"content.search", "search"}:
            return mcp_tavily_search(str(args.get("query") or ""))
        raise MCPContentClientError(f"unknown content tool: {name}")

