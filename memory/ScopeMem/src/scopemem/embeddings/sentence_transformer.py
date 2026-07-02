from functools import cached_property


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, *, dims: int):
        self.model_name = model_name
        self.dims = dims

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.model_name)

    def embed(self, text: str) -> list[float]:
        vector = self.model.encode(text or "", normalize_embeddings=True)
        values = [float(item) for item in vector.tolist()]
        if len(values) != self.dims:
            return values
        return values
