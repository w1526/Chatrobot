"""Runtime configuration shared by the split cognitive modules."""
from __future__ import annotations

import os
from pathlib import Path


def _bool_env(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int, low: int | None = None, high: int | None = None) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


ASR_URL = os.getenv("ASR_SERVICE_URL", "http://speech_service:8001").strip().rstrip("/")
SPEECH_SERVICE_URL = os.getenv("SPEECH_SERVICE_URL", ASR_URL).strip().rstrip("/")
SENSEVOICE_EMOTION_URL = os.getenv("SENSEVOICE_EMOTION_URL", SPEECH_SERVICE_URL).strip().rstrip("/")
SENSEVOICE_EMOTION_TIMEOUT = _int_env("SENSEVOICE_EMOTION_TIMEOUT", 120, 5)
CHAT_AUDIO_ASR_EMOTION_PARALLEL = _bool_env("CHAT_AUDIO_ASR_EMOTION_PARALLEL", "1")
AUDIO_CHUNK_MAX_BYTES = _int_env("AUDIO_CHUNK_MAX_BYTES", 24 * 1024 * 1024, 1024)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
INTENT_LLM_MODEL = os.getenv("INTENT_LLM_MODEL", "qwen3-30b-a3b").strip()

MEMORY_INIT_ASYNC = _bool_env("MEMORY_INIT_ASYNC", "1")
MEM0_WRITE_ASYNC = _bool_env("MEM0_WRITE_ASYNC", "1")
MEMORY_TOP_K = _int_env("MEMORY_TOP_K", 5, 1, 20)

HIGH_RISK_ALERT_LOG_PATH = Path(
    os.getenv("HIGH_RISK_ALERT_LOG_PATH", "/tmp/chatrobot/logs/high_risk_alerts.jsonl")
)

DEVICE_AUDIO_WAKE_WORD = os.getenv("DEVICE_AUDIO_WAKE_WORD", "小伴小伴").strip() or "小伴小伴"
DEVICE_AUDIO_SAMPLE_RATE = _int_env("DEVICE_AUDIO_SAMPLE_RATE", 16_000, 8_000, 48_000)
DEVICE_AUDIO_FRAME_MS = _int_env("DEVICE_AUDIO_FRAME_MS", 20, 10, 200)
DEVICE_AUDIO_KWS_MODEL_DIR = os.getenv(
    "DEVICE_AUDIO_KWS_MODEL_DIR",
    str(Path(os.getenv("MODEL_ROOT", "models")) / "speech" / "sherpa-onnx-kws"),
).strip()
