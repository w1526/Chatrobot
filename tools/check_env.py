#!/usr/bin/env python3
"""Validate ChatRobot .env combinations without printing secrets."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"
DEFAULT_SECRET_VALUES = {
    "",
    "change-me",
    "change-me-before-production",
    "chatrobot-dev-secret-change-me",
}
PRODUCTION_ENV_VALUES = {"prod", "production", "release"}


def parse_env(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            data[key] = value
    return data


def is_true(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on", "开"}


def is_production(env: dict[str, str]) -> bool:
    if is_true(env.get("CHATROBOT_PRODUCTION"), False):
        return True
    return any(
        str(env.get(name, "")).strip().lower() in PRODUCTION_ENV_VALUES
        for name in ("CHATROBOT_ENV", "APP_ENV", "ENVIRONMENT", "NODE_ENV")
    )


def normalize_llm_backend(value: str | None) -> str:
    raw = str(value or "dashscope").strip().lower().replace("_", "-")
    if raw in {"deepseek", "deepseek-v4-flash"}:
        return "deepseek"
    if raw in {"dashscope", "qwen", "qwen3", "qwen-max", "qwen3-max", "qwen3.7max", "qwen3.7-max"}:
        return "dashscope"
    if raw in {"zhipu-glm", "zhipu"}:
        return "zhipu_glm"
    if raw in {"qwen25-text", "qwen2.5", "local"}:
        return "qwen25_text"
    return raw


def add(items: list[tuple[str, str]], level: str, message: str) -> None:
    items.append((level, message))


def validate(env: dict[str, str]) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []

    if not env:
        add(items, "ERROR", ".env not found or empty. Copy .env.example to .env first.")
        return items

    auth_enabled = is_true(env.get("AUTH_ENABLED"), True)
    allow_anonymous = is_true(env.get("AUTH_ALLOW_ANONYMOUS"), False)
    single_user = is_true(env.get("SINGLE_USER_MODE"), False)
    production = is_production(env)
    secret = env.get("AUTH_TOKEN_SECRET", "")

    if production:
        add(items, "OK", "Production mode detected; enforcing strict auth startup checks.")
        if not auth_enabled:
            add(items, "ERROR", "Production mode forbids AUTH_ENABLED=0.")
        if allow_anonymous:
            add(items, "ERROR", "Production mode forbids AUTH_ALLOW_ANONYMOUS=1.")
        if single_user:
            add(items, "ERROR", "Production mode forbids SINGLE_USER_MODE=true.")
        if secret in DEFAULT_SECRET_VALUES:
            add(items, "ERROR", "Production mode forbids empty or development AUTH_TOKEN_SECRET values.")

    if auth_enabled:
        add(items, "OK", "AUTH_ENABLED=1, registration/login is enabled.")
        if secret in DEFAULT_SECRET_VALUES or len(secret) < 32:
            add(items, "ERROR", "AUTH_TOKEN_SECRET is missing, default, or shorter than 32 characters.")
        if single_user:
            add(items, "ERROR", "AUTH_ENABLED=1 should be paired with SINGLE_USER_MODE=false for user data isolation.")
        if allow_anonymous:
            add(items, "WARN", "AUTH_ALLOW_ANONYMOUS=1 allows unauthenticated business access.")
    else:
        add(items, "WARN", "AUTH_ENABLED=0, frontend will skip registration/login.")

    llm_backend = normalize_llm_backend(env.get("CHATROBOT_LLM_PROVIDER") or env.get("LLM_PROVIDER") or env.get("LLM_BACKEND"))
    if llm_backend == "deepseek":
        if not env.get("DEEPSEEK_API_KEY"):
            add(items, "ERROR", "DEEPSEEK_API_KEY is required when LLM_BACKEND=deepseek.")
        else:
            add(items, "OK", "DEEPSEEK_API_KEY is set for the chat LLM.")

    dashscope_needed = llm_backend == "dashscope" or env.get("ASR_BACKEND", "dashscope") == "dashscope" or is_true(env.get("TTS_ENABLED"), True)
    if dashscope_needed and not env.get("DASHSCOPE_API_KEY"):
        add(items, "ERROR", "DASHSCOPE_API_KEY is required by the current LLM/ASR/TTS settings.")
    elif env.get("DASHSCOPE_API_KEY"):
        add(items, "OK", "DASHSCOPE_API_KEY is set.")

    if is_true(env.get("MCP_CONTENT_SEARCH_ENABLED"), False):
        if not env.get("BOCHA_API_KEY"):
            add(items, "WARN", "MCP_CONTENT_SEARCH_ENABLED=1 but BOCHA_API_KEY is empty; web search will fail.")
        else:
            add(items, "OK", "Bocha content search is configured.")

    digital_enabled = is_true(env.get("DIGITAL_HUMAN_ENABLED"), False)
    mode = env.get("DIGITAL_HUMAN_2D", "none")
    if digital_enabled:
        if mode not in {"FlashHead", "MuseTalk", "mock", "none", "flashhead_2d", "musetalk", "musetalk_v15"}:
            add(items, "WARN", f"DIGITAL_HUMAN_2D={mode} is unusual; expected FlashHead, MuseTalk, mock, or none.")
        if not env.get("VISION_GPUS"):
            add(items, "WARN", "DIGITAL_HUMAN_ENABLED=1 but VISION_GPUS is empty.")
        add(items, "OK", f"Digital human is enabled with mode {mode}.")
    else:
        add(items, "OK", "Digital human is disabled for lighter startup.")

    for name in ("REDIS_PORT", "LLM_PORT", "SPEECH_PORT", "COGNITIVE_PORT", "VISION_PORT", "FRONTEND_PORT"):
        value = env.get(name, "")
        if value and not re.fullmatch(r"\d{2,5}", value):
            add(items, "ERROR", f"{name} must be a numeric port, got {value!r}.")

    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate ChatRobot .env settings.")
    parser.add_argument("--quiet-ok", action="store_true", help="Only print warnings/errors and the final summary.")
    args = parser.parse_args()

    items = validate(parse_env(ENV_PATH))
    errors = [message for level, message in items if level == "ERROR"]
    warnings = [message for level, message in items if level == "WARN"]

    for level, message in items:
        if args.quiet_ok and level == "OK":
            continue
        print(f"[{level}] {message}")

    print(f"[SUMMARY] {len(errors)} error(s), {len(warnings)} warning(s).")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
