"""Centralized long-term memory configuration."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDING_MODEL_PATH = PROJECT_ROOT / "models" / "embedding" / "bge-small-zh-v1.5"


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(high, value))


def _float_env(name: str, default: float, low: float, high: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(high, value))


MEMORY_BACKEND = os.getenv("MEMORY_BACKEND", "scopemem").strip().lower() or "scopemem"
EMBEDDING_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    os.getenv("MEMORY_EMBEDDING_MODEL_PATH", str(DEFAULT_EMBEDDING_MODEL_PATH)),
).strip() or str(DEFAULT_EMBEDDING_MODEL_PATH)
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0").strip()
MEMORY_INDEX_NAME = os.getenv("MEMORY_INDEX_NAME", "chatrobot_memories").strip() or "chatrobot_memories"
MEMORY_TOP_K = _int_env("MEMORY_TOP_K", 5, 1, 20)
MEMORY_MIN_SCORE = _float_env("MEMORY_MIN_SCORE", 0.45, 0.0, 1.0)
MEMORY_VECTOR_DIM = _int_env("MEMORY_VECTOR_DIM", 512, 32, 4096)
MEMORY_DISTANCE_METRIC = os.getenv("MEMORY_DISTANCE_METRIC", "COSINE").strip().upper() or "COSINE"
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local_bge").strip().lower() or "local_bge"
MEMORY_LLM_EXTRACT_ENABLED = os.getenv("MEMORY_LLM_EXTRACT_ENABLED", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
MEMORY_LLM_EXTRACT_MIN_CONFIDENCE = _float_env("MEMORY_LLM_EXTRACT_MIN_CONFIDENCE", 0.55, 0.0, 1.0)


def as_dict() -> Dict[str, Any]:
    return {
        "memory_backend": MEMORY_BACKEND,
        "embedding_model_path": EMBEDDING_MODEL_PATH,
        "redis_url": REDIS_URL,
        "memory_index_name": MEMORY_INDEX_NAME,
        "memory_top_k": MEMORY_TOP_K,
        "memory_min_score": MEMORY_MIN_SCORE,
        "memory_vector_dim": MEMORY_VECTOR_DIM,
        "memory_distance_metric": MEMORY_DISTANCE_METRIC,
        "embedding_provider": EMBEDDING_PROVIDER,
        "memory_llm_extract_enabled": MEMORY_LLM_EXTRACT_ENABLED,
        "memory_llm_extract_min_confidence": MEMORY_LLM_EXTRACT_MIN_CONFIDENCE,
    }
