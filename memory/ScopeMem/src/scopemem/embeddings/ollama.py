import os
from typing import Any

import requests


class OllamaEmbedder:
    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        *,
        dims: int = 768,
        base_url: str | None = None,
        timeout: float = 60.0,
    ):
        self.model_name = model_name
        self.dims = dims
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        vector = self._embed_with_modern_endpoint(text or "")
        if len(vector) != self.dims:
            raise ValueError(
                f"Ollama embedding model {self.model_name!r} returned {len(vector)} dimensions; "
                f"ScopeMemConfig.embedding_dims is {self.dims}."
            )
        return vector

    def _embed_with_modern_endpoint(self, text: str) -> list[float]:
        response = requests.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model_name, "input": text},
            timeout=self.timeout,
        )
        if response.status_code == 404:
            return self._embed_with_legacy_endpoint(text)
        response.raise_for_status()
        data = response.json()
        embeddings = data.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            return _coerce_vector(embeddings[0])
        if "embedding" in data:
            return _coerce_vector(data["embedding"])
        raise ValueError(f"Unexpected Ollama embedding response: {str(data)[:500]}")

    def _embed_with_legacy_endpoint(self, text: str) -> list[float]:
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model_name, "prompt": text},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if "embedding" not in data:
            raise ValueError(f"Unexpected Ollama embedding response: {str(data)[:500]}")
        return _coerce_vector(data["embedding"])


def _coerce_vector(value: Any) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"Unexpected Ollama embedding vector: {str(value)[:200]}")
    return [float(item) for item in value]
