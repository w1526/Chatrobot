"""Tavily-backed web search helpers."""
from __future__ import annotations

import time
from typing import Any, Dict, Mapping


def search_web(
    query: str,
    *,
    max_results: int = 5,
    tavily_api_key: str = "",
    search_depth: str = "basic",
    timeout: int = 15,
    requests_module: Any = None,
) -> Dict[str, Any]:
    """Search through Tavily and return the legacy tool shape."""
    q = str(query or "").strip()
    mr = max(1, min(10, int(max_results or 5)))
    result: Dict[str, Any] = {
        "ok": False,
        "provider": "tavily",
        "query": q,
        "answer": "",
        "results": [],
        "http_status": None,
        "error": None,
        "elapsed_ms": 0,
    }
    api_key = str(tavily_api_key or "").strip()
    if not api_key:
        result["error"] = "TAVILY_API_KEY missing"
        return result
    if requests_module is None:
        result["error"] = "requests unavailable"
        return result

    payload = {
        "api_key": api_key,
        "query": q,
        "search_depth": str(search_depth or "basic").strip() or "basic",
        "max_results": mr,
        "include_answer": True,
        "include_raw_content": False,
    }
    t0 = time.time()
    try:
        response = requests_module.post("https://api.tavily.com/search", json=payload, timeout=timeout)
        elapsed = int((time.time() - t0) * 1000)
        result["elapsed_ms"] = elapsed
        result["http_status"] = getattr(response, "status_code", None)
        status_code = getattr(response, "status_code", 200)
        if status_code != 200:
            text = str(getattr(response, "text", "") or "")
            result["error"] = f"HTTP {status_code}: {text[:500]}"
            return result
        data = response.json()
    except Exception as exc:
        result["elapsed_ms"] = int((time.time() - t0) * 1000)
        result["error"] = str(exc)
        return result

    result["answer"] = str(_mapping_get(data, "answer", "") or "").strip()
    rows = []
    for item in list(_mapping_get(data, "results", []) or [])[:mr]:
        if not isinstance(item, Mapping):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        content = str(item.get("content") or item.get("snippet") or "").strip()
        if not (title or url or content):
            continue
        engine = str(item.get("engine") or item.get("source") or "").strip()
        rows.append(
            {
                "title": title,
                "url": url,
                "content": content,
                "snippet": content,
                "source": "tavily",
                "engine": engine,
            }
        )
    if not rows and not result["answer"]:
        result["error"] = "Tavily returned no results"
        return result

    result["ok"] = True
    result["results"] = rows
    return result


def _mapping_get(data: Any, key: str, default: Any = None) -> Any:
    if isinstance(data, Mapping):
        return data.get(key, default)
    return default
