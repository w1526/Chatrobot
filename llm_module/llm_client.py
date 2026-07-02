"""LLM client used by cognitive_module.graph.

Remote calls are disabled by default. This keeps rebuild smoke tests offline
while preserving a configurable HTTP client for the deployed service.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Iterable, Iterator, Tuple

try:
    import requests
except Exception:  # pragma: no cover
    requests = None  # type: ignore


LLM_SERVICE_URL = os.getenv("LLM_SERVICE_URL", "http://llm_service:8000").strip().rstrip("/")
LLM_CLIENT_REAL_HTTP_ENABLED = os.getenv("LLM_CLIENT_REAL_HTTP_ENABLED", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
LLM_CLIENT_TIMEOUT = max(3, int(os.getenv("LLM_CLIENT_TIMEOUT", "60")))
LLM_CLIENT_RETRIES = max(1, min(5, int(os.getenv("LLM_CLIENT_RETRIES", "2"))))


def call_llm_with_retry(prompt: str, *, retries: int | None = None) -> Tuple[str, str]:
    attempts = retries or LLM_CLIENT_RETRIES
    if not LLM_CLIENT_REAL_HTTP_ENABLED or requests is None:
        return _fallback_answer(prompt), "offline_fallback"
    last_error = ""
    for idx in range(attempts):
        try:
            resp = requests.post(
                f"{LLM_SERVICE_URL}/v1/chat/completions",
                json={"prompt": prompt},
                timeout=LLM_CLIENT_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            answer = str(data.get("answer") or data.get("text") or data.get("response") or "").strip()
            if not answer and isinstance(data.get("choices"), list):
                answer = str(data["choices"][0].get("message", {}).get("content", "")).strip()
            return answer or _fallback_answer(prompt), f"http_ok attempt={idx + 1}"
        except Exception as exc:
            last_error = str(exc)
            time.sleep(0.2 * (idx + 1))
    return _fallback_answer(prompt), f"http_failed fallback error={last_error[:160]}"


def iter_llm_stream_token_text(prompt: str) -> Iterator[str]:
    if not LLM_CLIENT_REAL_HTTP_ENABLED or requests is None:
        yield _fallback_answer(prompt)
        return
    try:
        with requests.post(
            f"{LLM_SERVICE_URL}/v1/chat/completions/stream",
            json={"prompt": prompt},
            stream=True,
            timeout=LLM_CLIENT_TIMEOUT,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                piece = data.get("text") or data.get("delta") or data.get("content")
                if piece:
                    yield str(piece)
    except Exception:
        yield _fallback_answer(prompt)


def _fallback_answer(prompt: str) -> str:
    text = prompt or ""
    if "喘不过气" in text or "胸口闷" in text:
        return "我听到你现在不太舒服，先慢慢坐稳，尽量放松呼吸。我会按高风险流程生成本地提醒记录。"
    if "天气" in text:
        return "我可以帮你查天气；当前是离线兜底回复，正式环境会接入天气内容服务。"
    if "故事" in text:
        return "要得，我给你准备一个慢慢摆的小故事，听起轻松一点。"
    if "舒缓" in text or "音乐" in text:
        return "我给你推荐舒缓一点的内容，节奏慢些，适合现在放松。"
    if "提醒我" in text or "设个提醒" in text or "创建提醒" in text:
        return "好的，我会根据你说的时间和事情生成提醒计划。"
    return "你刚才说的我收到了，我会顺着这个话题继续帮你想。"
