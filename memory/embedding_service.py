"""Embedding provider with local BGE or DashScope embeddings."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from . import memory_config
except Exception:  # pragma: no cover - import fallback for direct script usage
    memory_config = None  # type: ignore

logger = logging.getLogger(__name__)


DEFAULT_MODEL_PATH = os.getenv(
    "EMBEDDING_MODEL_PATH",
    os.getenv(
        "MEMORY_EMBEDDING_MODEL_PATH",
        getattr(memory_config, "EMBEDDING_MODEL_PATH", "/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/embedding/bge-small-zh-v1.5"),
    ),
).strip()
DEFAULT_PROVIDER = os.getenv("EMBEDDING_PROVIDER", getattr(memory_config, "EMBEDDING_PROVIDER", "local_bge")).strip().lower()
DEFAULT_VECTOR_DIM = max(32, int(os.getenv("MEMORY_VECTOR_DIM", str(getattr(memory_config, "MEMORY_VECTOR_DIM", 512)))))
DEFAULT_DASHSCOPE_MODEL = os.getenv("DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v3").strip()
DEFAULT_DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_EMBEDDING_BASE_URL",
    os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
).strip().rstrip("/")


class EmbeddingService:
    def __init__(
        self,
        provider: Optional[str] = None,
        model_path: Optional[str] = None,
        vector_dim: Optional[int] = None,
    ) -> None:
        self.requested_provider = (provider or DEFAULT_PROVIDER).lower()
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
        self.vector_dim = int(vector_dim or DEFAULT_VECTOR_DIM)
        self.provider = self.requested_provider
        self.ok = False
        self.degraded = False
        self.reason = ""
        self._model = None
        self._dashscope_enabled = False

        self._init_provider()

    def _init_provider(self) -> None:
        errors: List[str] = []
        if self.requested_provider in {"local_bge", "bge", "local", "auto"}:
            if self.model_path.exists():
                try:
                    from sentence_transformers import SentenceTransformer  # type: ignore

                    self._model = SentenceTransformer(str(self.model_path))
                    self.vector_dim = int(self._model.get_sentence_embedding_dimension())
                    self.provider = "bge-small-zh-v1.5"
                    self.ok = True
                    self.degraded = False
                    self.reason = ""
                    logger.info("embedding backend: local bge model at %s dim=%s", self.model_path, self.vector_dim)
                    return
                except Exception as exc:
                    message = f"local model load failed: {exc}"
                    if self.requested_provider != "auto":
                        self.reason = message
                        raise RuntimeError(message) from exc
                    errors.append(message)
            elif self.requested_provider in {"local_bge", "bge", "local"}:
                self.reason = f"local model path missing: {self.model_path}"
                raise RuntimeError(self.reason)
            else:
                errors.append(f"local model path missing: {self.model_path}")

        if self.requested_provider in {"dashscope", "auto"}:
            api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
            if api_key:
                self.provider = "dashscope"
                self._dashscope_enabled = True
                self.ok = True
                self.degraded = False
                self.reason = ""
                logger.info("embedding backend: dashscope compatible mode %s", DEFAULT_DASHSCOPE_BASE_URL)
                return
            if self.requested_provider == "dashscope":
                self.reason = "DASHSCOPE_API_KEY missing"
                raise RuntimeError(self.reason)
            errors.append("DASHSCOPE_API_KEY missing")

        self.reason = "; ".join(errors) if errors else f"unknown embedding provider: {self.requested_provider}"
        raise RuntimeError(f"embedding backend unavailable: {self.reason}")

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        payload = [str(text or "") for text in texts]
        if self._model is not None:
            vecs = self._model.encode(payload, normalize_embeddings=True)
            return [[float(v) for v in vec] for vec in vecs]
        if self._dashscope_enabled:
            try:
                return self._embed_dashscope(payload)
            except Exception as exc:
                self.reason = f"dashscope embedding failed: {exc}"
                self.ok = False
                raise RuntimeError(self.reason) from exc
        raise RuntimeError("embedding backend is not initialized")

    def _embed_dashscope(self, texts: Sequence[str]) -> List[List[float]]:
        import requests

        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DASHSCOPE_API_KEY missing")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        result: List[List[float]] = []
        batch_size = 16
        for offset in range(0, len(texts), batch_size):
            batch = list(texts[offset : offset + batch_size])
            resp = requests.post(
                f"{DEFAULT_DASHSCOPE_BASE_URL}/embeddings",
                headers=headers,
                json={"model": DEFAULT_DASHSCOPE_MODEL, "input": batch},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            items = data.get("data") or []
            if not items:
                raise RuntimeError("dashscope embeddings response missing data")
            items = sorted(items, key=lambda x: int(x.get("index", 0)))
            for item in items:
                vec = [float(v) for v in (item.get("embedding") or [])]
                if not vec:
                    raise RuntimeError("dashscope embeddings response missing embedding vector")
                result.append(vec)
        if result:
            self.vector_dim = len(result[0])
        return result

    def health_check(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "vector_dim": self.vector_dim,
            "degraded": self.degraded,
            "reason": self.reason,
            "model_path": str(self.model_path),
        }
