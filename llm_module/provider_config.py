"""Shared OpenAI-compatible LLM provider configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping


DASHSCOPE_BASE_URL_DEFAULT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEEPSEEK_BASE_URL_DEFAULT = "https://api.deepseek.com"
DEEPSEEK_MODEL_DEFAULT = "deepseek-v4-flash"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _timeout_env(name: str, fallback_name: str, default: int) -> int:
    raw = _env(name) or _env(fallback_name) or str(default)
    try:
        return max(1, int(raw))
    except ValueError:
        return default


def normalize_provider_name(value: str, *, default: str = "dashscope") -> str:
    original = (value or default).strip().lower()
    raw = original.replace("_", "-")
    if raw in {"deepseek", "deepseek-v4-flash", "deepseek-v4-pro"}:
        return "deepseek"
    if raw in {"dashscope", "qwen", "qwen3", "qwen-max", "qwen3-max", "qwen3.7max", "qwen3.7-max"}:
        return "dashscope"
    if raw in {"zhipu-glm", "zhipu"}:
        return "zhipu_glm"
    if raw in {"qwen25-text", "qwen2.5", "qwen2.5-text", "local"}:
        return "qwen25_text"
    return original or default


def selected_chat_backend() -> str:
    for name in ("CHATROBOT_LLM_PROVIDER", "LLM_PROVIDER", "LLM_BACKEND"):
        value = _env(name)
        if value:
            return normalize_provider_name(value)
    return "dashscope"


def _selected_compatible_backend(env_name: str) -> str:
    explicit = _env(env_name)
    if explicit:
        backend = normalize_provider_name(explicit)
        return backend if backend in {"dashscope", "deepseek"} else "dashscope"
    chat_backend = selected_chat_backend()
    return chat_backend if chat_backend in {"dashscope", "deepseek"} else "dashscope"


@dataclass(frozen=True)
class OpenAICompatibleProviderConfig:
    backend: str
    model: str
    api_key: str
    api_key_name: str
    base_url: str
    timeout: int

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def missing_key_error(self) -> str:
        return f"{self.api_key_name} missing"

    def build_payload(
        self,
        *,
        messages: list[dict[str, str]],
        stream: bool,
        temperature: float,
        max_tokens: int,
        response_format: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max(1, int(max_tokens)),
            "stream": bool(stream),
        }
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if self.backend == "deepseek":
            payload["thinking"] = {"type": "disabled"}
        elif self.backend == "dashscope":
            payload["enable_thinking"] = False
        return payload


def _dashscope_model(*, purpose: str) -> str:
    if purpose == "chat":
        return _env("DASHSCOPE_LLM_MODEL") or _env("LLM_MODEL_ID") or "qwen3.6-flash"
    if purpose == "intent":
        return _env("INTENT_LLM_MODEL") or _env("DASHSCOPE_INTENT_MODEL") or "qwen3-30b-a3b"
    return _env("SCOPEMEM_DASHSCOPE_MODEL") or _env("SCOPEMEM_MODEL") or _env("INTENT_LLM_MODEL") or "qwen-turbo"


def _deepseek_model(*, purpose: str) -> str:
    if purpose == "intent":
        return _env("DEEPSEEK_INTENT_MODEL") or _env("DEEPSEEK_LLM_MODEL") or DEEPSEEK_MODEL_DEFAULT
    if purpose == "scopemem":
        return (
            _env("SCOPEMEM_DEEPSEEK_MODEL")
            or _env("DEEPSEEK_SCOPEMEM_MODEL")
            or _env("DEEPSEEK_LLM_MODEL")
            or DEEPSEEK_MODEL_DEFAULT
        )
    return _env("DEEPSEEK_LLM_MODEL") or _env("DEEPSEEK_MODEL") or DEEPSEEK_MODEL_DEFAULT


def _provider_config(backend: str, *, purpose: str) -> OpenAICompatibleProviderConfig:
    backend = normalize_provider_name(backend)
    if backend == "deepseek":
        return OpenAICompatibleProviderConfig(
            backend="deepseek",
            model=_deepseek_model(purpose=purpose),
            api_key=_env("DEEPSEEK_API_KEY"),
            api_key_name="DEEPSEEK_API_KEY",
            base_url=(_env("DEEPSEEK_BASE_URL") or DEEPSEEK_BASE_URL_DEFAULT).rstrip("/"),
            timeout=_timeout_env("DEEPSEEK_HTTP_TIMEOUT", "LLM_HTTP_TIMEOUT", 120),
        )
    return OpenAICompatibleProviderConfig(
        backend="dashscope",
        model=_dashscope_model(purpose=purpose),
        api_key=_env("DASHSCOPE_API_KEY"),
        api_key_name="DASHSCOPE_API_KEY",
        base_url=(_env("DASHSCOPE_BASE_URL") or DASHSCOPE_BASE_URL_DEFAULT).rstrip("/"),
        timeout=_timeout_env("DASHSCOPE_HTTP_TIMEOUT", "LLM_HTTP_TIMEOUT", 120),
    )


def get_chat_provider_config() -> OpenAICompatibleProviderConfig:
    backend = selected_chat_backend()
    if backend not in {"dashscope", "deepseek"}:
        backend = "dashscope"
    return _provider_config(backend, purpose="chat")


def get_intent_provider_config() -> OpenAICompatibleProviderConfig:
    return _provider_config(_selected_compatible_backend("INTENT_LLM_BACKEND"), purpose="intent")


def get_scopemem_provider_config() -> OpenAICompatibleProviderConfig:
    return _provider_config(_selected_compatible_backend("SCOPEMEM_LLM_BACKEND"), purpose="scopemem")
