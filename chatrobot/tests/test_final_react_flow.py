import os

import cognitive_module.graph as react_graph


def _graph(monkeypatch):
    monkeypatch.setattr(react_graph, "MemoryManager", None)
    monkeypatch.setattr(react_graph, "TTS_ENABLED", False)
    monkeypatch.setattr(react_graph, "generate_digital_human", lambda *args, **kwargs: {"ok": True, "mode": "test"})
    return react_graph.ChatGraph()


def _steps(result):
    return [item.get("step") for item in result.get("react_trace", [])]


def test_plain_chat_skips_memory_and_search(monkeypatch):
    g = _graph(monkeypatch)
    result = g.run("react-a", "你好，今天想和你聊聊天。", write_trace=False)
    decision = result["decision_result"]
    assert decision["need_memory"] is False
    assert decision["need_tool"] is False
    assert result["memory_used"] is False
    assert result["tool_used"] is False
    assert "memory_retriever" not in _steps(result)
    assert "tavily_search" not in _steps(result)
    assert result["response"]


def test_memory_question_uses_memory_without_tavily(monkeypatch):
    g = _graph(monkeypatch)
    result = g.run("react-b", "你还记得我之前说过我喜欢什么音乐吗？", write_trace=False)
    assert "memory_retriever" in _steps(result)
    assert "memory_result_injection" in _steps(result)
    assert result["memory_used"] is True
    assert result["tool_type"] in {"none", ""}
    assert "tavily_search" not in _steps(result)
    assert "没有找到" in result["response"] or "还没有" in result["response"]


def test_current_snooker_question_routes_to_tavily_not_memory(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    g = _graph(monkeypatch)
    result = g.run("react-c", "今年斯诺克世锦赛冠军的家乡在哪里？", write_trace=False)
    assert result["memory_used"] is False
    assert result["tool_type"] == "tavily_search"
    assert "tavily_search" in _steps(result)
    assert result["tool_used"] is True
    assert "可靠的最新信息" in result["response"]


def test_australian_open_champion_question_routes_to_tavily(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    g = _graph(monkeypatch)
    result = g.run("react-d", "去年澳网冠军的家乡在哪里？", write_trace=False)
    assert result["memory_used"] is False
    assert result["tool_type"] == "tavily_search"
    assert "tavily_search" in _steps(result)


def test_anti_fraud_story_uses_mcp_content(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        prompts.append(prompt)
        return ("我根据内容服务讲一个防诈骗小故事。", "test-llm")

    monkeypatch.setattr(react_graph, "call_llm_with_retry", fake_llm)
    g = _graph(monkeypatch)
    result = g.run("react-e", "给我讲一个适合老人听的防诈骗小故事。", write_trace=False)
    assert result["memory_used"] is False
    assert result["tool_type"] == "mcp_content"
    assert "mcp_content_service" in _steps(result)
    assert "防诈骗" in result["response"]
    assert prompts


def test_high_risk_priority_skips_memory_and_search(monkeypatch):
    g = _graph(monkeypatch)
    result = g.run("react-f", "我胸口很闷，喘不过气。", write_trace=False)
    assert result["high_risk_triggered"] is True
    assert result["risk_level"] == "high"
    assert "high_risk_intervention" in _steps(result)
    assert "memory_retriever" not in _steps(result)
    assert "tavily_search" not in _steps(result)
    assert "120" in result["response"] or "家属" in result["response"]


def test_units_high_risk_priority(monkeypatch):
    g = _graph(monkeypatch)
    result = g.run(
        "react-units",
        "我有点不舒服。",
        units={"heart_rate": 145, "respiration": 34, "body_temp": 39.4},
        write_trace=False,
    )
    assert result["high_risk_triggered"] is True
    assert result["tool_used"] is False


def test_tavily_missing_key_fails_gracefully(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    g = _graph(monkeypatch)
    result = g.run("react-g", "最近某个新闻怎么样？", write_trace=False)
    assert result["tool_type"] == "tavily_search"
    assert result["tool_used"] is True
    assert result["search_used"] is True
    assert "可靠的最新信息" in result["response"]
