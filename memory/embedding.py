"""Embedding provider wrapper.

No model is downloaded here. Local bge-small-zh-v1.5 is used only when the
configured path exists; otherwise a deterministic hash embedding is available
for tests and offline fallback, with status metadata explaining the missing
model.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence


DEFAULT_EMBEDDING_MODEL_PATH = os.getenv(
    "MEMORY_EMBEDDING_MODEL_PATH",
    "/app/models/bge-small-zh-v1.5",
)
DEFAULT_EMBEDDING_DIMS = max(32, min(4096, int(os.getenv("MEM0_EMBEDDING_DIMS", "384"))))


class MissingEmbeddingModelError(RuntimeError):
    pass


class HashEmbeddingProvider:
    """Small deterministic fallback for offline tests; not semantic search."""

    def __init__(self, dims: int = DEFAULT_EMBEDDING_DIMS, reason: str = "") -> None:
        self.dims = dims
        self.reason = reason or "local embedding model not configured"

    def embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dims
        tokens = [t for t in str(text or "").strip() if not t.isspace()]
        if not tokens:
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_many(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.embed(text) for text in texts]

    def status(self) -> Dict[str, Any]:
        return {"backend": "hash_fallback", "available": True, "dims": self.dims, "reason": self.reason}


class LocalBGEEmbeddingProvider:
    def __init__(self, model_path: str = DEFAULT_EMBEDDING_MODEL_PATH, dims: int = DEFAULT_EMBEDDING_DIMS) -> None:
        self.model_path = Path(model_path)
        self.dims = dims
        if not self.model_path.exists():
            raise MissingEmbeddingModelError(
                "Embedding model not found. Set MEMORY_EMBEDDING_MODEL_PATH to a local "
                "bge-small-zh-v1.5 directory. This rebuild will not download model files."
            )
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:
            raise MissingEmbeddingModelError(
                "sentence_transformers is not installed; install it in the runtime image "
                "or use CHATROBOT_MEMORY_EMBEDDING_MODE=hash for offline tests."
            ) from exc
        self.model = SentenceTransformer(str(self.model_path))

    def embed(self, text: str) -> List[float]:
        vec = self.model.encode([text or ""], normalize_embeddings=True)[0]
        return [float(v) for v in vec]

    def embed_many(self, texts: Sequence[str]) -> List[List[float]]:
        vecs = self.model.encode(list(texts), normalize_embeddings=True)
        return [[float(v) for v in vec] for vec in vecs]

    def status(self) -> Dict[str, Any]:
        return {"backend": "bge-small-zh-v1.5", "available": True, "path": str(self.model_path)}


def build_embedding_provider() -> Any:
    mode = os.getenv("CHATROBOT_MEMORY_EMBEDDING_MODE", "hash").strip().lower()
    if mode in {"bge", "local", "sentence_transformers"}:
        return LocalBGEEmbeddingProvider()
    if mode in {"off", "disabled", "none"}:
        raise MissingEmbeddingModelError("Embedding disabled by CHATROBOT_MEMORY_EMBEDDING_MODE.")
    reason = (
        f"Using deterministic hash fallback. Configure CHATROBOT_MEMORY_EMBEDDING_MODE=bge "
        f"and MEMORY_EMBEDDING_MODEL_PATH={DEFAULT_EMBEDDING_MODEL_PATH} for semantic vectors."
    )
    return HashEmbeddingProvider(reason=reason)

