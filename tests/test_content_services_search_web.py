from tools import content_services


class FakeBochaResponse:
    status_code = 200
    text = '{"code": 200, "data": {"webPages": {"value": [{"name": "内容搜索", "url": "https://example.test/content", "snippet": "摘要", "summary": "内容摘要"}]}}}'

    def json(self):
        return {
            "code": 200,
            "data": {
                "webPages": {
                    "value": [
                        {
                            "name": "内容搜索",
                            "url": "https://example.test/content",
                            "snippet": "摘要",
                            "summary": "内容摘要",
                        }
                    ]
                }
            },
        }


def test_content_tavily_wrapper_uses_bocha_http(monkeypatch):
    get_calls = []
    post_calls = []

    def fake_get(*args, **kwargs):
        get_calls.append((args, kwargs))
        raise AssertionError("SearXNG HTTP GET must not be called")

    def fake_post(*args, **kwargs):
        post_calls.append((args, kwargs))
        return FakeBochaResponse()

    monkeypatch.setattr(content_services, "TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(content_services.requests, "get", fake_get)
    monkeypatch.setattr(content_services.requests, "post", fake_post)

    result = content_services.tavily_search("内容联网搜索")

    assert result["ok"] is True
    assert result["provider"] == "bocha"
    assert result["results"][0]["content"] == "内容摘要"
    assert post_calls[0][0][0] == "https://api.bocha.cn/v1/web-search"
    assert post_calls[0][1]["json"]["query"] == "内容联网搜索"
    assert post_calls[0][1]["json"]["count"] == 3
    assert post_calls[0][1]["json"]["summary"] is True
    assert post_calls[0][1]["headers"]["Authorization"] == "Bearer test-key"
    assert get_calls == []
