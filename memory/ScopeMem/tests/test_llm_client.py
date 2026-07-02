def test_ollama_default_model_matches_local_chatbot_default(monkeypatch):
    from scopemem.llms import get_default_model

    monkeypatch.delenv("SCOPEMEM_MODEL", raising=False)
    monkeypatch.delenv("SCOPEMEM_OLLAMA_MODEL", raising=False)

    assert get_default_model("ollama") == "gemma4:latest"


def test_ollama_default_model_honors_environment(monkeypatch):
    from scopemem.llms import get_default_model

    monkeypatch.setenv("SCOPEMEM_MODEL", "gemma3:latest")

    assert get_default_model("ollama") == "gemma3:latest"


def test_ollama_404_mentions_model_and_pull_hint(monkeypatch):
    import pytest
    import requests

    from scopemem.llms import ChatClient

    class FakeResponse:
        text = '{"error":"model not found"}'

        def raise_for_status(self):
            raise requests.HTTPError("404 Client Error: Not Found", response=self)

    monkeypatch.setattr("scopemem.llms.client.requests.post", lambda *args, **kwargs: FakeResponse())

    client = ChatClient(provider="ollama", model="missing:model")
    with pytest.raises(RuntimeError) as exc_info:
        client.chat([{"role": "user", "content": "hello"}])

    message = str(exc_info.value)
    assert "missing:model" in message
    assert "ollama pull missing:model" in message
