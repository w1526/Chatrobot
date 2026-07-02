from .ollama import OllamaEmbedder
from .sentence_transformer import SentenceTransformerEmbedder


def build_embedder(provider: str, model_name: str, *, dims: int):
    selected = str(provider or "ollama").strip().replace("-", "_").lower()
    if selected in {"ollama", "ollama_embed", "ollama_embedding"}:
        return OllamaEmbedder(model_name, dims=dims)
    if selected in {"sentence_transformer", "sentence_transformers", "sbert"}:
        return SentenceTransformerEmbedder(model_name, dims=dims)
    raise ValueError(f"Unknown ScopeMem embedding provider: {provider}")


__all__ = ["OllamaEmbedder", "SentenceTransformerEmbedder", "build_embedder"]
