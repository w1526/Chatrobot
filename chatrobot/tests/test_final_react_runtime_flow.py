import inspect

import pytest
from fastapi.testclient import TestClient

import cognitive_module.main as main
from cognitive_module.orchestration import chat_graph as chat_graph_runtime


def _react_decision_payload(action="respond", **extra):
    payload = {
        "action": action,
        "reason": "test",
        "is_complete": True,
        "response_plan": "按用户输入自然回复。",
    }
    payload.update(extra)
    return payload


def _react_decision_json(action="respond", **extra):
    import json

    return json.dumps(_react_decision_payload(action, **extra), ensure_ascii=False)


def _decision_for_prompt(prompt):
    if "ReACT决策中心" not in prompt:
        return None
    if "已执行记忆观察: {" in prompt or "已执行工具观察: {" in prompt:
        return _react_decision_json("respond", response_plan="根据已有观察生成最终回复。")
    user_text = ""
    for line in prompt.splitlines():
        if line.startswith("用户文本:"):
            user_text = line.split(":", 1)[1]
            break
    if "你还记得" in user_text or "我之前说过" in user_text or "喜欢什么音乐" in user_text:
        return _react_decision_json("retrieve_memory", memory_query="用户喜欢什么音乐")
    if "防诈骗" in user_text or "反诈" in user_text or "故事" in user_text:
        return _react_decision_json("use_tool", tool_name="mcp_content", tool_query="给老人听的防诈骗故事")
    if any(token in user_text for token in ("冠军", "比赛", "新闻", "澳网", "斯诺克", "CS2", "无畏契约", "CAC")):
        return _react_decision_json("use_tool", tool_name="tavily_search", tool_query=user_text.strip() or "用户问题需要联网查询")
    if "胸口很闷" in user_text or "喘不过气" in user_text:
        return _react_decision_json("reject_high_risk", reason="health emergency")
    return _react_decision_json("respond")


def _llm_or_decision(answer):
    def fake(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        if "外部工具失败或没有可靠结果" in prompt:
            return ("这次暂时没拿到可靠的最新信息，我先不乱说。", "test-llm")
        if "记忆检索暂时不可用" in prompt:
            return ("我这边暂时没法读取之前的记忆，所以不能乱猜。", "test-llm")
        return (answer, "test-llm")

    return fake


class FakeMemoryService:
    def __init__(self, *, fail=False):
        self.fail = fail

    def search_memory(self, query, limit=5, user_id="default"):
        if self.fail:
            raise RuntimeError("memory offline")
        if "喜欢什么音乐" in query:
            return []
        return []

    def write_memory(self, user_id, user_text, assistant_text, context=None):
        return {"ok": True, "written": 0, "errors": []}

    def list_memories(self, user_id, limit=50):
        return []

    def health_check(self):
        return {"ok": True, "mode": "fake", "degraded": False}


@pytest.fixture(autouse=True)
def runtime_patches(monkeypatch):
    monkeypatch.setattr(main, "TTS_STREAM_ENABLED", False)
    monkeypatch.setattr(main, "_generate_digital_human", lambda state: {"ok": True, "mode": "test"})
    monkeypatch.setattr(main, "call_llm_with_retry", _llm_or_decision("好的，我陪你慢慢聊。"))
    main.chat_graph._mem0 = FakeMemoryService()
    main.chat_graph._memory_backend_mode = "fake"
    main.chat_graph._memory_backend_degraded = False
    main.chat_graph._memory_backend_reason = ""
    main.chat_graph._pending_clarifications.clear()
    main.chat_graph._session_memory.clear()
    main.chat_graph._session_turns.clear()
    yield


def _steps(result):
    return [item.get("step") for item in result.get("react_trace", [])]


def _timing_nodes(result):
    return [item.get("node") for item in result.get("node_timings", [])]


def test_fastapi_main_endpoint_uses_final_react_graph():
    client = TestClient(main.app)
    result = client.post("/api/graph/diagnose", json={"person_id": "rt-a", "text": "你好，今天想和你聊聊天。"}).json()
    assert result["flow_version"] == "final_react"
    assert result["final_react_enabled"] is True
    assert result["graph_source"] == "cognitive_module.main.ChatGraph"
    assert "llm_decision_center" in _steps(result)
    nodes = _timing_nodes(result)
    assert nodes.index("llm_decision_center") < nodes.index("response_generator")
    old_fixed = ["intent_slot", "memory_retriever", "tool_router", "action", "mcp_content", "llm_decision_hub"]
    assert not all(step in result.get("route", []) for step in old_fixed)


def test_plain_chat_skips_memory_and_tools():
    result = main.chat_graph.run("rt-b", "你好，今天想和你聊聊天。")
    assert result["final_react_enabled"] is True
    assert result["decision_result"]["decision_status"] == "ok"
    assert result["decision_result"]["need_memory"] is False
    assert result["decision_result"]["need_tool"] is False
    assert result["memory_used"] is False
    assert result["tool_used"] is False
    assert "memory_retriever" not in _steps(result)
    assert "tavily_search" not in _steps(result)
    assert "response_generator" in _steps(result)


def test_final_react_does_not_call_intent_extractor(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("intent extractor must not run in final ReACT")

    monkeypatch.setattr(main.chat_graph._dashscope_intent_slots, "extract", explode)
    result = main.chat_graph.run("rt-no-intent", "你好，今天就随便聊聊。")

    assert result["decision_result"]["decision_status"] == "ok"
    assert result["intent_result_before_validation"] == {}
    assert result["intent_result_after_validation"] == {}
    assert "intent_slot" not in _steps(result)
    assert not [item for item in result["errors"] if "intent" in str(item)]


def test_response_llm_failure_returns_error_without_fallback(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        raise RuntimeError("response llm down")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-response-fail", "你好，今天就随便聊聊。")

    assert result["decision_result"]["decision_status"] == "llm_error"
    assert result["response"] == ""
    assert result["final_response"] == ""
    assert any(item.get("step") == "response_generator" for item in result["errors"])
    assert "我听到了" not in result["response"]
    assert "已收到" not in result["response"]


def test_final_react_runtime_path_has_no_intent_or_fallback_calls():
    decision_source = inspect.getsource(main.chat_graph._llm_decision_center_node)
    tool_router_source = inspect.getsource(main.chat_graph._tool_router_node)
    response_source = inspect.getsource(main.chat_graph._response_generator_node)
    stream_driver_source = inspect.getsource(main.chat_graph._run_final_react_until_response)
    stream_response_source = inspect.getsource(main.chat_graph._stream_response_and_tts)

    assert "_intent_slot_node" not in decision_source
    assert "coerce_intent_detection_result" not in decision_source
    assert "build_search_decision" not in tool_router_source
    assert "_build_tool_hint" not in tool_router_source
    assert "_fallback_response_text(" not in response_source
    assert "_fallback_response_text(" not in stream_driver_source
    assert "_fallback_response_text(" not in stream_response_source


def test_memory_question_uses_memory_loop_without_tavily():
    result = main.chat_graph.run("rt-c", "你还记得我之前说过我喜欢什么音乐吗？")
    steps = _steps(result)
    assert result["decision_result"]["need_memory"] is False
    assert "memory_retriever" in steps
    assert "memory_result_injection" in steps
    assert result["memory_rounds"] >= 1
    assert result["memory_used"] is True
    assert "tavily_search" not in steps


def test_current_snooker_question_uses_tavily_not_memory(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run("rt-d", "今年斯诺克世锦赛冠军的家乡在哪里？")
    steps = _steps(result)
    assert result["memory_used"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "tavily_search"
    assert "tool_router" in steps
    assert "tavily_search" in steps
    assert "memory_retriever" not in steps
    assert result["response"] == "对不起，这次联网搜索失败了"


def test_upcoming_cs2_major_start_time_uses_tavily(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run("rt-cs2-major", "马上就要开始的CS2科隆major是什么时候开赛")
    steps = _steps(result)
    assert result["memory_used"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "tavily_search"
    assert "tool_router" in steps
    assert "tavily_search" in steps


def test_multi_hop_research_handles_four_step_chain(monkeypatch):
    calls = []

    def fake_tavily(query, session_id, user_text, max_results=None):
        calls.append(query)
        if "Shaanxi" in query and ("capital city" in query or "省会" in query):
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "Xi'an is the capital of Shaanxi.",
                "results": [{"title": "Shaanxi", "url": "https://example.test/shaanxi", "content": "Xi'an is the capital of Shaanxi."}],
                "error": None,
                "elapsed_ms": 8,
            }
        if "Xi'an" in query and ("province" in query or "所在省份" in query):
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "Xi'an is located in Shaanxi Province.",
                "results": [{"title": "Xi'an", "url": "https://example.test/xian", "content": "Xi'an is located in Shaanxi Province."}],
                "error": None,
                "elapsed_ms": 8,
            }
        if "hometown" in query or "birthplace" in query or "出生地" in query:
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "Zhao Xintong was born in Xi'an, Shaanxi, China.",
                "results": [{"title": "Zhao Xintong", "url": "https://example.test/zhao", "content": "Zhao Xintong was born in Xi'an, Shaanxi, China."}],
                "error": None,
                "elapsed_ms": 8,
            }
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "The World Snooker Championship champion is Zhao Xintong.",
            "results": [{"title": "World Snooker Championship", "url": "https://example.test/snooker", "content": "Zhao Xintong won the World Snooker Championship."}],
            "error": None,
            "elapsed_ms": 8,
        }

    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        if "证据判断器" in prompt:
            return ("{}", "test-llm")
        return ("Xi'an 是陕西省的省会。", "test-llm")

    monkeypatch.setattr(main, "tavily_search", fake_tavily)
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-d2", "今年斯诺克世锦赛冠军的家乡所在省份的省会在哪里？")
    assert result["tool_type"] == "tavily_search"
    assert result["answerability"]["can_answer"] is True
    assert result["resolved_facts"]["target_entity"] == "Zhao Xintong"
    assert result["resolved_facts"]["hometown_or_birthplace"] == "Xi'an"
    assert result["resolved_facts"]["province"] == "Shaanxi"
    assert result["resolved_facts"]["capital"] == "Xi'an"
    assert len(result["research_trace"]) == 4
    assert len(calls) == 4
    assert "Xi'an" in result["response"]
    assert "等会儿" not in result["response"]


def test_multi_hop_research_ignores_wrong_tavily_answer_summary(monkeypatch):
    calls = []

    def fake_tavily(query, session_id, user_text, max_results=None):
        calls.append(query)
        if "Gansu" in query and ("capital city" in query or "省会" in query):
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "The capital of Gansu is Lanzhou.",
                "results": [{"title": "Gansu", "url": "https://example.test/gansu", "content": "Lanzhou is the capital of Gansu Province."}],
                "error": None,
                "elapsed_ms": 8,
            }
        if "Lanzhou" in query and ("province" in query or "所在省份" in query):
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "Lanzhou is in Gansu Province.",
                "results": [{"title": "Lanzhou", "url": "https://example.test/lanzhou", "content": "Lanzhou is the capital and largest city of Gansu Province."}],
                "error": None,
                "elapsed_ms": 8,
            }
        if "hometown" in query or "birthplace" in query or "出生地" in query:
            return {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "answer": "The hometown province is Guangdong and the capital is Guangzhou.",
                "results": [{"title": "Wu Yize profile", "url": "https://example.test/wu", "content": "Wu Yize was born in Lanzhou, Gansu Province, China."}],
                "error": None,
                "elapsed_ms": 8,
            }
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "The hometown province of this year's snooker world champion, Zhao Xintong, is Guangdong. The provincial capital is Guangzhou.",
            "results": [
                {
                    "title": "World Snooker Championship 2026",
                    "url": "https://example.test/world-snooker-2026",
                    "content": "Wu Yize has been crowned the 2026 World Snooker Championship winner after defeating Shaun Murphy.",
                },
                {
                    "title": "Wu Yize family sacrifices",
                    "url": "https://example.test/wu-lanzhou",
                    "content": "Wu Yize, 22, relocated to the UK from his home city of Lanzhou.",
                },
            ],
            "error": None,
            "elapsed_ms": 8,
        }

    monkeypatch.setattr(main, "tavily_search", fake_tavily)
    result = main.chat_graph.run("rt-d4", "今年斯诺克世锦赛冠军的家乡所在省份的省会在哪里？")
    assert result["answerability"]["can_answer"] is True
    assert result["resolved_facts"]["target_entity"] == "Wu Yize"
    assert result["resolved_facts"]["hometown_or_birthplace"] == "Lanzhou"
    assert result["resolved_facts"]["province"] == "Gansu"
    assert result["resolved_facts"]["capital"] == "Lanzhou"
    assert "Lanzhou" in result["response"]
    assert "Guangzhou" not in result["response"]
    assert "Zhao Xintong" not in result["response"]
    assert calls[0] != "今年斯诺克世锦赛冠军的家乡所在省份的省会在哪里？"


def test_multi_hop_research_stops_without_fabrication(monkeypatch):
    def fake_tavily(query, session_id, user_text, max_results=None):
        if "hometown" in query or "birthplace" in query or "出生地" in query:
            return {"ok": False, "provider": "tavily", "query": query, "answer": "", "results": [], "error": "timeout", "elapsed_ms": 10}
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "The World Snooker Championship champion is Zhao Xintong.",
            "results": [{"title": "World Snooker Championship", "url": "https://example.test/snooker", "content": "Zhao Xintong won the World Snooker Championship."}],
            "error": None,
            "elapsed_ms": 8,
        }

    monkeypatch.setattr(main, "tavily_search", fake_tavily)
    result = main.chat_graph.run("rt-d3", "今年斯诺克世锦赛冠军的家乡在哪里？")
    assert result["answerability"]["can_answer"] is False
    assert "hometown_or_birthplace" in result["missing_facts"]
    assert "Zhao Xintong的家乡" not in result["response"]
    assert "不能确定" in result["response"] or "缺少" in result["response"]


def test_australian_open_champion_question_uses_tavily(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run("rt-e", "去年澳网冠军的家乡在哪里？")
    steps = _steps(result)
    assert result["memory_used"] is False
    assert result["tool_type"] == "tavily_search"
    assert "tavily_search" in steps


def test_anti_fraud_story_uses_mcp_content(monkeypatch):
    monkeypatch.setattr(
        main,
        "call_llm_with_retry",
        _llm_or_decision("我根据内容服务讲一个防诈骗小故事。"),
    )
    result = main.chat_graph.run("rt-f", "给我讲一个适合老人听的防诈骗小故事。")
    steps = _steps(result)
    assert result["memory_used"] is False
    assert result["tool_type"] == "mcp_content"
    assert "mcp_content" in steps
    assert "诈骗" in result["response"] or "骗局" in result["response"]


def test_llm_response_is_normalized_to_simplified_chinese(monkeypatch):
    monkeypatch.setattr(
        main,
        "call_llm_with_retry",
        _llm_or_decision("好的，我會陪你慢慢聊，別擔心。"),
    )
    result = main.chat_graph.run("rt-simplified-llm", "你好，今天想和你聊聊天。")
    assert "會" not in result["response"]
    assert "別" not in result["response"]
    assert "擔" not in result["response"]
    assert "会陪你慢慢聊" in result["response"]
    assert result["final_response"] == result["response"]


def test_tool_fact_answer_goes_through_final_llm(monkeypatch):
    prompts = []

    def fake_research(state, query):
        return {
            "payload": {
                "ok": True,
                "provider": "tavily",
                "query": query,
                "queries": [query],
                "answer": "Legacy奪得了冠軍。",
                "results": [
                    {
                        "title": "CAC 決賽結果",
                        "url": "https://example.test/cac",
                        "content": "Legacy奪得了冠軍。",
                    }
                ],
                "error": None,
                "elapsed_ms": 8,
            },
            "research_trace": [],
            "evidence_items": [],
            "resolved_facts": {},
            "missing_facts": [],
            "answerability": {
                "can_answer": True,
                "answer": "Legacy奪得了冠軍。",
                "missing_facts": [],
                "confidence": "high",
            },
        }

    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        prompts.append(prompt)
        return ("LLM根据联网证据生成：Legacy夺得了冠军。", "test-llm")

    monkeypatch.setattr(main.chat_graph, "_run_iterative_research", fake_research)
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-simplified-tool", "昨天上海CAC决赛哪支战队夺得了冠军？")
    assert "奪" not in result["response"]
    assert "軍" not in result["response"]
    assert "LLM根据联网证据生成" in result["response"]
    assert prompts
    assert any("Legacy夺得了冠军" in prompt for prompt in prompts)
    assert result["final_response"] == result["response"]


def test_mcp_content_answer_goes_through_final_llm(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        prompts.append(prompt)
        return ("LLM根据内容服务生成的防诈骗故事。", "test-llm")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-mcp-final-llm", "给我讲一个适合老人听的防诈骗小故事。")

    assert "LLM根据内容服务生成" in result["response"]
    assert prompts
    assert any("王大爷接到电话" in prompt for prompt in prompts)


def test_scope_memory_answer_goes_through_final_llm(monkeypatch):
    prompts = []

    class FakeScopeAnswerMemory(FakeMemoryService):
        def search_memory(self, query, limit=5, user_id="default"):
            return [{"content": "用户喜欢听音乐", "memory_type": "preference", "metadata": {"memory_type": "preference"}}]

        def answer_memory_query(self, user_id, question):
            return {
                "ok": True,
                "response": "ScopeMem直接回答：用户喜欢听音乐。",
                "speaker_1_memories": [],
                "speaker_2_memories": [],
                "retrieval_debug": {"strategy": "fake_scope_answer"},
            }

    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        prompts.append(prompt)
        return ("LLM根据记忆检索生成：你喜欢听音乐。", "test-llm")

    main.chat_graph._mem0 = FakeScopeAnswerMemory()
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-scope-final-llm", "你知道我喜欢什么音乐吗？")

    assert "LLM根据记忆检索生成" in result["response"]
    assert "ScopeMem直接回答" not in result["response"]
    assert prompts
    assert any("ScopeMem直接回答：用户喜欢听音乐" in prompt for prompt in prompts)


def test_high_risk_priority_skips_memory_and_search():
    result = main.chat_graph.run("rt-g", "我胸口很闷，喘不过气。")
    steps = _steps(result)
    assert result["risk_level"] == "high"
    assert result["high_risk_triggered"] is True
    assert "high_risk_intervention" in steps
    assert "memory_retriever" not in steps
    assert "tavily_search" not in steps
    assert "120" in result["response"] or "家属" in result["response"] or "护理中心" in result["response"]


def test_tavily_failure_is_graceful(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run("rt-h", "最近某个新闻怎么样？")
    assert result["tool_type"] == "tavily_search"
    assert result["external_search_failed"] is True
    assert result["response"] == "对不起，这次联网搜索失败了"


def test_tavily_failure_does_not_use_clarification_reply(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        decision = _decision_for_prompt(prompt)
        if decision is not None:
            return (decision, "test-decision")
        if "你是检索代理的证据判断器" in prompt:
            return ('{"can_answer": false, "answer": "", "resolved_facts": {}, "missing_facts": ["reliable_result"], "next_query": ""}', "test-evidence")
        prompts.append(prompt)
        return ("为了更准确地帮你，我需要补充一点信息。", "test-llm")

    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-tavily-fail-llm", "最近某个新闻怎么样？")

    assert result["tool_type"] == "tavily_search"
    assert result["external_search_failed"] is True
    assert result["response"] == "对不起，这次联网搜索失败了"
    assert not prompts


def test_tonight_valorant_matchups_use_tavily(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run("rt-valorant-schedule", "今天晚上无畏契约的两场比赛分别是谁打谁")
    steps = _steps(result)

    assert result["memory_used"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "tavily_search"
    assert result["search_used"] is True
    assert "tavily_search" in steps


def test_stream_react_use_tool_with_incomplete_decision_routes_to_tool(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "ReACT决策中心" in prompt:
            if "已执行工具观察: {" in prompt:
                return (_react_decision_json("respond", response_plan="根据工具观察回答。"), "test-decision")
            return (
                _react_decision_json(
                    "use_tool",
                    is_complete=False,
                    tool_name="tavily_search",
                    tool_query="Valorant London Masters yesterday matches results June 14 2026",
                    response_plan="先调用外部工具并回填结果，再回到决策中心。",
                ),
                "test-decision",
            )
        return ("LLM根据工具观察生成最终回复。", "test-llm")

    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    chat_graph_runtime._sync_runtime_dynamic()
    state = main.chat_graph._init_run_state(
        "rt-stream-incomplete-tool",
        "昨天无畏契约伦敦大师赛的两场比赛都是谁打谁，结果是什么",
        None,
    )

    result = main.chat_graph._run_final_react_until_response(state)
    steps = _steps(result)

    assert "clarification" not in steps
    assert "external_tool_need_judge" in steps
    assert "tool_router" in steps
    assert "tavily_search" in steps
    assert result["tool_rounds"] >= 1
    assert result["tool_results"]


def test_relative_day_search_rejects_evidence_from_other_dates(monkeypatch):
    queries = []

    def fake_tavily(query, session_id, user_text, max_results=None):
        queries.append(query)
        return {
            "ok": True,
            "provider": "tavily",
            "query": query,
            "answer": "6月9日，XLG以2-1战胜DRG，NRG战胜XLG。",
            "results": [
                {
                    "title": "无畏契约伦敦大师赛八强诞生",
                    "url": "https://example.test/old",
                    "content": "6月9日比赛中，XLG以2-1战胜DRG。6月7日NRG战胜XLG。",
                }
            ],
            "error": None,
            "elapsed_ms": 8,
        }

    monkeypatch.setattr(main, "tavily_search", fake_tavily)
    chat_graph_runtime._sync_runtime_dynamic()
    result = main.chat_graph.run(
        "rt-relative-day-stale",
        "昨天无畏契约伦敦大师赛的两场比赛都是谁打谁，结果是什么",
    )

    assert queries
    assert any("2026-" in query for query in queries)
    assert any("6月" in query and "日" in query for query in queries)
    assert result["answerability"]["can_answer"] is False
    assert any("temporal_evidence" in str(item) for item in result["missing_facts"])
    assert "XLG以2-1战胜DRG" not in result["response"]


def test_stream_payload_marks_search_triggered_from_executed_tool():
    state = {
        "response": "我查到了一些资料。",
        "final_response": "我查到了一些资料。",
        "need_external_search": False,
        "tool_rounds": 1,
        "tool_type": "tavily_search",
        "tool_needed": "tavily_search",
        "mcp_result": {"provider": "tavily", "query": "今天比赛", "results": [{"title": "赛程"}]},
        "tool_results": {"tool_type": "tavily_search"},
        "node_timings": [],
    }

    payload = main.chat_graph._stream_response_payload("rt-stream", "今天比赛是谁打谁", state, 12.3)

    assert payload["need_external_search"] is True
    assert payload["search_used"] is True
    assert payload["tool_used"] is True


def test_memory_failure_is_graceful():
    main.chat_graph._mem0 = FakeMemoryService(fail=True)
    result = main.chat_graph.run("rt-i", "你还记得我之前说过我喜欢什么音乐吗？")
    assert result["memory_rounds"] >= 1
    assert result["errors"]
    assert result["response"]
    assert "不能乱猜" in result["response"] or "没法读取" in result["response"]
