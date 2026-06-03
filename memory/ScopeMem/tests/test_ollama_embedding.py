from scopemem.embeddings.ollama import OllamaEmbedder


def test_ollama_embedder_uses_modern_endpoint(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"embeddings": [[0.1, 0.2, 0.3]]}

    def fake_post(url, *, json, timeout):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return Response()

    monkeypatch.setattr("scopemem.embeddings.ollama.requests.post", fake_post)

    embedder = OllamaEmbedder("nomic-embed-text:test", dims=3, base_url="http://ollama.local", timeout=7)

    assert embedder.embed("hello") == [0.1, 0.2, 0.3]
    assert calls == [
        {
            "url": "http://ollama.local/api/embed",
            "json": {"model": "nomic-embed-text:test", "input": "hello"},
            "timeout": 7,
        }
    ]


def test_embedding_factory_supports_ollama_and_sentence_transformer():
    from scopemem.embeddings import OllamaEmbedder, SentenceTransformerEmbedder, build_embedder

    assert isinstance(build_embedder("ollama", "nomic", dims=3), OllamaEmbedder)
    assert isinstance(build_embedder("sentence-transformer", "model", dims=3), SentenceTransformerEmbedder)
