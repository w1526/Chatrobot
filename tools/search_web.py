"""Bocha-backed web search helpers."""
from __future__ import annotations

import time
from typing import Any, Dict, Mapping


def search_web(
    query: str,
    *,
    max_results: int = 5,
    bocha_api_key: str = "",
    tavily_api_key: str = "",
    search_depth: str = "basic",
    timeout: int = 15,
    requests_module: Any = None,
) -> Dict[str, Any]:
    """Search through Bocha and return the legacy tool shape."""
    q = str(query or "").strip()
    mr = max(1, min(10, int(max_results or 5)))
    result: Dict[str, Any] = {
        "ok": False,
        "provider": "bocha",
        "query": q,
        "answer": "",
        "results": [],
        "http_status": None,
        "error": None,
        "elapsed_ms": 0,
    }
    api_key = str(bocha_api_key or tavily_api_key or "").strip()
    if not api_key:
        result["error"] = "BOCHA_API_KEY missing"
        return result
    if requests_module is None:
        result["error"] = "requests unavailable"
        return result

    payload = {
        "query": q,
        "summary": True,
        "count": mr,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    t0 = time.time()
    try:
        response = requests_module.post(
            "https://api.bocha.cn/v1/web-search",
            headers=headers,
            json=payload,
            timeout=timeout,
        )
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

    service_code = _mapping_get(data, "code", None)
    if service_code not in (None, 0, 200, "0", "200"):
        message = _mapping_get(data, "msg", None) or _mapping_get(data, "message", "")
        result["error"] = f"Bocha API error {service_code}: {str(message)[:500]}"
        return result

    payload_data = _mapping_get(data, "data", data)
    result["answer"] = str(
        _mapping_get(data, "answer", None)
        or _mapping_get(data, "summary", None)
        or _mapping_get(payload_data, "answer", None)
        or _mapping_get(payload_data, "summary", "")
        or ""
    ).strip()
    rows = []
    for item in _bocha_result_values(payload_data, data)[:mr]:
        if not isinstance(item, Mapping):
            continue
        title = str(item.get("name") or item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        content = str(
            item.get("summary")
            or item.get("content")
            or item.get("snippet")
            or item.get("description")
            or ""
        ).strip()
        if not (title or url or content):
            continue
        engine = str(item.get("siteName") or item.get("site_name") or item.get("engine") or item.get("source") or "").strip()
        rows.append(
            {
                "title": title,
                "url": url,
                "content": content,
                "snippet": content,
                "source": "bocha",
                "engine": engine,
                "score": item.get("score"),
            }
        )
    if not rows and not result["answer"]:
        result["error"] = "Bocha returned no results"
        return result

    result["ok"] = True
    result["results"] = rows
    return result


def _bocha_result_values(payload_data: Any, root_data: Any) -> list[Any]:
    candidates = []
    if isinstance(payload_data, Mapping):
        web_pages = payload_data.get("webPages") or payload_data.get("web_pages") or {}
        if isinstance(web_pages, Mapping):
            candidates.append(web_pages.get("value"))
        candidates.extend(
            [
                payload_data.get("results"),
                payload_data.get("items"),
                payload_data.get("value"),
            ]
        )
    if isinstance(root_data, Mapping):
        candidates.extend([root_data.get("results"), root_data.get("items")])
    for candidate in candidates:
        if isinstance(candidate, list):
            return candidate
    return []


def _mapping_get(data: Any, key: str, default: Any = None) -> Any:
    if isinstance(data, Mapping):
        return data.get(key, default)
    return default
