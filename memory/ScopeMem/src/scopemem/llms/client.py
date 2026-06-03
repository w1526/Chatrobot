import json
import os
from typing import Any

import requests


def get_llm_provider() -> str:
    return os.getenv("SCOPEMEM_LLM_PROVIDER", "ollama").strip().lower()


def get_default_model(provider: str | None = None) -> str:
    selected = (provider or get_llm_provider()).strip().lower()
    if os.getenv("SCOPEMEM_MODEL"):
        return os.getenv("SCOPEMEM_MODEL", "")
    if selected == "openai":
        return os.getenv("SCOPEMEM_OPENAI_MODEL", "gpt-4o-mini")
    return os.getenv("SCOPEMEM_OLLAMA_MODEL", "gemma4:latest")


class ChatClient:
    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        timeout: float = 180.0,
        max_retries: int = 2,
    ):
        self.provider = (provider or get_llm_provider()).strip().lower()
        self.model = model or get_default_model(self.provider)
        self.timeout = timeout
        self.max_retries = max_retries
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self._openai_client = None

        if self.provider == "openai":
            from openai import OpenAI

            self._openai_client = OpenAI(
                api_key=self.openai_api_key,
                base_url=self.openai_base_url,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[str, dict[str, int]]:
        if self.provider == "openai":
            return self._chat_openai(messages, model=model, temperature=temperature, response_format=response_format)
        return self._chat_ollama(messages, model=model, temperature=temperature, response_format=response_format, timeout=timeout)

    def chat_text(self, messages: list[dict[str, str]], **kwargs) -> str:
        text, _usage = self.chat(messages, **kwargs)
        return text

    def _chat_openai(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None,
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> tuple[str, dict[str, int]]:
        params: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format:
            params["response_format"] = response_format
        completion = self._openai_client.chat.completions.create(**params)
        usage = getattr(completion, "usage", None)
        return completion.choices[0].message.content or "", {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }

    def _chat_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None,
        temperature: float,
        response_format: dict[str, Any] | None,
        timeout: float | None,
    ) -> tuple[str, dict[str, int]]:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if response_format and response_format.get("type") == "json_object":
            payload["format"] = "json"

        response = requests.post(
            f"{self.ollama_base_url}/api/chat",
            json=payload,
            timeout=timeout or self.timeout,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            selected_model = model or self.model
            body = getattr(response, "text", "") or ""
            hint = (
                f"Ollama request failed for model '{selected_model}'. "
                f"Check `ollama list`, or run `ollama pull {selected_model}`, "
                "or set SCOPEMEM_MODEL to an installed model."
            )
            detail = f" Response body: {body[:500]}" if body else ""
            raise RuntimeError(hint + detail) from exc
        data = response.json()
        content = data.get("message", {}).get("content")
        if content is None:
            raise ValueError(f"Unexpected Ollama response: {json.dumps(data, ensure_ascii=False)[:500]}")
        prompt_tokens = int(data.get("prompt_eval_count", 0) or 0)
        completion_tokens = int(data.get("eval_count", 0) or 0)
        return content, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": int(data.get("total_tokens", 0) or (prompt_tokens + completion_tokens)),
        }
