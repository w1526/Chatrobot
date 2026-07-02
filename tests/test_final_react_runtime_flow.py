import pytest
from fastapi.testclient import TestClient

import cognitive_module.main as main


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
    monkeypatch.setattr(main, "call_llm_with_retry", _default_fake_llm)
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


def _policy_json(action="respond", **extra):
    import json

    payload = {
        "next_action": action,
        "dialogue_act": "greeting" if action == "respond" else action,
        "confidence": "high",
        "user_meaning": "用户在自然寒暄",
        "reason": "用户没有提出工具、记忆或高风险请求",
        "response_style": "像当前家属角色自然接话，简短温和，可轻轻反问。",
        "tool_name": "",
        "tool_query": "",
        "memory_query": "",
        "clarification_question": "",
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _critic_json(verdict="approve", **extra):
    import json

    payload = {
        "verdict": verdict,
        "reason": "这个动作符合用户当前话语",
        "corrected_next_action": "",
        "corrected_response_style": "",
        "corrected_question": "",
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _prompt_user_text(prompt):
    import re

    match = re.search(r"用户文本: (.*)", prompt)
    return match.group(1).strip() if match else ""


def _policy_from_prompt(prompt):
    text = _prompt_user_text(prompt)
    if any(k in text for k in ("还记得", "之前说过", "喜欢什么音乐", "你知道我喜欢")):
        return _policy_json(
            "retrieve_memory",
            dialogue_act="memory_query",
            user_meaning="用户在询问历史记忆",
            reason="用户明确要求查询过去说过的个人信息",
            memory_query=text,
        )
    if "防诈骗" in text or "小故事" in text:
        return _policy_json(
            "use_tool",
            dialogue_act="content_request",
            user_meaning="用户想要适合老人听的内容",
            reason="用户请求内容服务生成故事",
            tool_name="mcp_content",
            tool_query=text,
        )
    if any(k in text for k in ("新闻", "冠军", "major", "Major", "决赛", "开赛", "澳网", "斯诺克", "CAC", "CS2", "最近", "去年", "今年", "昨天")):
        return _policy_json(
            "use_tool",
            dialogue_act="current_fact_query",
            user_meaning="用户在询问需要外部事实支持的问题",
            reason="问题涉及赛事、新闻或时间敏感事实，需要外部工具",
            tool_name="tavily_search",
            tool_query=text,
        )
    return _policy_json("respond")


def _default_fake_llm(prompt, *args, **kwargs):
    staged = _dialogue_stage_response(prompt)
    if staged is not None:
        return staged
    if "证据判断器" in prompt:
        return ("{}", "test-llm")
    if "联网答案参考" in prompt and "Lanzhou" in prompt:
        return ("Lanzhou 是 Gansu 省的省会。", "test-llm")
    return ("好的，我陪你慢慢聊。", "test-llm")


def _dialogue_stage_response(prompt):
    if "Dialogue Policy" in prompt:
        return (_policy_from_prompt(prompt), "test-policy")
    if "Dialogue Critic" in prompt:
        return (_critic_json("approve"), "test-critic")
    return None


def test_policy_contract_accepts_respond_final_fast_path():
    from cognitive_module.orchestration.dialogue_policy import build_policy_prompt, normalize_policy

    decision = normalize_policy(
        {
            "next_action": "respond_final",
            "dialogue_act": "greeting",
            "final_response": "好呀，我在呢，咱们慢慢聊。",
            "missing_slots": [],
            "slots": {},
        }
    )

    assert decision.next_action == "respond_final"
    assert decision.final_response == "好呀，我在呢，咱们慢慢聊。"

    prompt = build_policy_prompt(
        clock="2026-07-02 10:00",
        user_text="你好，今天想聊聊天",
        normalized_text="你好，今天想聊聊天",
        persona_block="",
        emotion="neutral",
        working_context={},
        memory_results={},
        tool_results={},
        sensor_risk_context={},
        memory_rounds=0,
        tool_rounds=0,
        max_memory_rounds=1,
        max_tool_rounds=1,
    )

    assert "respond_final" in prompt
    assert "final_response" in prompt
    assert "世界杯" in prompt


def test_policy_prompt_uses_eldercare_contract_with_runtime_slot_names():
    from cognitive_module.orchestration.dialogue_policy import build_policy_prompt

    prompt = build_policy_prompt(
        clock="2026-07-02 10:00",
        user_text="明天会不会下雨",
        normalized_text="查询明天天气",
        persona_block="",
        emotion="neutral",
        working_context={},
        memory_results={},
        tool_results={},
        sensor_risk_context={},
        memory_rounds=0,
        tool_rounds=0,
        max_memory_rounds=1,
        max_tool_rounds=1,
    )

    assert "老人陪伴机器人系统的统一 LLM 决策中枢" in prompt
    assert "动作选择优先级" in prompt
    assert "risk_level" in prompt
    assert "risk_reason" in prompt
    assert "weather_tool" in prompt
    assert "content_service" in prompt
    assert "web_search" in prompt
    assert "reminder_tool" in prompt
    assert "weather_query：city" in prompt
    assert "reminder_create：reminder_content, time" in prompt
    assert "memory_query：query_type" in prompt
    assert "weather_query：location, date" not in prompt


def test_policy_normalizes_new_risk_fields():
    from cognitive_module.orchestration.dialogue_policy import normalize_policy

    decision = normalize_policy(
        {
            "next_action": "use_tool",
            "dialogue_act": "weather_query",
            "confidence": 0.8,
            "risk_level": "medium",
            "risk_reason": "用户提到身体不适，不能快路径。",
            "tool_name": "weather_tool",
            "tool_query": "成都 明天 天气",
        }
    )

    assert decision.confidence == "0.8"
    assert decision.risk_level == "medium"
    assert decision.risk_reason == "用户提到身体不适，不能快路径。"


def test_new_policy_tool_names_route_to_existing_tool_types():
    graph = main.chat_graph

    assert graph._tool_type_from_policy("weather_tool", "use_tool") == "mcp_content"
    assert graph._tool_type_from_policy("content_service", "use_tool") == "mcp_content"
    assert graph._tool_type_from_policy("health_tool", "use_tool") == "mcp_content"
    assert graph._tool_type_from_policy("web_search", "use_tool") == "tavily_search"
    assert graph._tool_type_from_policy("reminder_tool", "create_reminder") == "action_executor"


def test_policy_high_risk_action_is_honored_without_keyword_rescue(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "high_risk",
                    dialogue_act="health_emergency",
                    risk_level="high",
                    risk_reason="policy_high_risk",
                    user_meaning="用户表达了需要进入高风险干预的状态。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            raise AssertionError("default runtime must not call dialogue critic")
        return ("不该进入普通回复生成。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-policy-high-risk", "我现在很难受")

    assert result["risk_level"] == "high"
    assert result["decision_result"]["risk_reason"] == "policy_high_risk"
    assert "high_risk_intervention" in _timing_nodes(result)
    assert result["decision_result"]["next_action"] == "high_risk"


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
    assert "dialogue_policy" in _steps(result)
    assert "dialogue_critic" not in _steps(result)
    assert result["decision_result"]["need_memory"] is False
    assert result["decision_result"]["need_tool"] is False
    assert result["decision_result"]["dialogue_act"] == "greeting"
    assert result["decision_result"]["final_decision_source"] == "policy"
    assert result["memory_used"] is False
    assert result["tool_used"] is False
    assert "memory_retriever" not in _steps(result)
    assert "tavily_search" not in _steps(result)
    assert "response_generator" in _steps(result)


def test_simple_chat_respond_final_fast_path_skips_second_llm(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        prompts.append(prompt)
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond_final",
                    dialogue_act="greeting",
                    final_response="好呀，我在呢，咱们慢慢聊。",
                    slots={},
                    missing_slots=[],
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            raise AssertionError("default runtime must not call dialogue critic")
        raise AssertionError(f"respond_final must not call another LLM prompt: {prompt[:80]}")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-fast-final", "你好，今天想聊聊天")

    assert len(prompts) == 1
    assert result["decision_result"]["next_action"] == "respond_final"
    assert result["decision_result"]["final_response"] == "好呀，我在呢，咱们慢慢聊。"
    assert result["response"] == "好呀，我在呢，咱们慢慢聊。"
    assert result["final_response"] == result["response"]
    assert result["memory_used"] is False
    assert result["tool_used"] is False
    assert "dialogue_critic" not in _steps(result)
    assert "memory_retriever" not in _steps(result)
    assert "tool_router" not in _steps(result)
    assert "response_generator" in _steps(result)
    assert "response_generator.llm" not in _timing_nodes(result)


def test_policy_missing_slots_force_clarification_even_if_action_responds(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond",
                    dialogue_act="weather_query",
                    slots={"date": "today"},
                    missing_slots=["city"],
                    clarification_question="你想查询哪个城市的天气？",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            raise AssertionError("default runtime must not call dialogue critic")
        return ("不该进入最终回复生成。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-policy-missing-force-clarify", "今天天气怎么样")

    assert result["intent"] == "weather_query"
    assert result["requires_clarification"] is True
    assert result["missing_slots"] == ["city"]
    assert result["pending_clarification"]["missing_slots"] == ["city"]
    assert "clarification" in _steps(result)
    assert "response_generator.llm" not in _timing_nodes(result)


def test_weather_tool_policy_without_city_forces_clarification(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "use_tool",
                    dialogue_act="weather_query",
                    slots={"date": "today", "city": "Shanghai"},
                    missing_slots=[],
                    tool_name="weather_lookup",
                    tool_query="Shanghai今天天气预报",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            raise AssertionError("default runtime must not call dialogue critic")
        return ("不该进入最终回复生成。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-weather-tool-missing-city", "今天天气怎么样")

    assert result["intent"] == "weather_query"
    assert result["requires_clarification"] is True
    assert result["missing_slots"] == ["city"]
    assert result["tool_used"] is False
    assert "clarification" in _steps(result)


def test_world_cup_score_misclassified_as_chat_is_rescued_to_search(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond",
                    dialogue_act="chat",
                    user_meaning="模型误把世界杯赛果当成闲聊。",
                    reason="测试工具兜底必须生效。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            raise AssertionError("default runtime must not call dialogue critic")
        if "证据判断器" in prompt:
            return ("{}", "test-evidence")
        return ("我这边暂时没拿到可靠的最新信息，先不乱说。", "test-response")

    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-world-cup-search-rescue", "昨天世界杯的赛果怎么样？")

    assert result["tool_used"] is True
    assert result["tool_type"] == "tavily_search"
    assert any(
        item.get("step") == "external_tool_need_judge" and item.get("need_tool") is True
        for item in result["react_trace"]
    )
    assert "tool_router" in _steps(result)
    assert "tavily_search" in _steps(result)
    assert result["decision_result"]["next_action"] != "respond_final"


def test_critic_revises_bad_clarify_for_greeting(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        prompts.append(prompt)
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "clarify",
                    dialogue_act="ambiguous",
                    reason="需要补充信息",
                    response_style="提出澄清问题。",
                    clarification_question="为了更准确地帮你，我需要补充一点信息。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (
                _critic_json(
                    "revise",
                    reason="用户只是问候，追问会显得机械和答非所问。",
                    corrected_next_action="respond",
                    corrected_response_style="像家属一样自然打招呼，可轻轻问候今天状态。",
                ),
                "test-critic",
            )
        return ("我在呢，今天想轻松聊两句吗？", "test-response")

    monkeypatch.setenv("CHATROBOT_DIALOGUE_CRITIC_ENABLED", "1")
    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-critic-greeting", "你好")

    assert result["decision_result"]["next_action"] == "respond"
    assert result["decision_result"]["final_decision_source"] == "critic_revision"
    assert result["requires_clarification"] is False
    assert "clarification" not in _steps(result)
    assert "为了更准确" not in result["response"]
    assert "Dialogue Policy" in prompts[0]
    assert "Dialogue Critic" in prompts[1]


def test_critic_tool_call_alias_normalizes_to_use_tool():
    from cognitive_module.orchestration.dialogue_policy import apply_critic, normalize_critic, normalize_policy

    policy = normalize_policy(
        {
            "next_action": "respond",
            "dialogue_act": "weather_query_confirm",
            "tool_name": "get_weather",
            "tool_query": "location:上海",
        }
    )
    critic = normalize_critic(
        {
            "verdict": "revise",
            "reason": "用户补充了查询城市，应继续调用工具。",
            "corrected_next_action": "tool_call",
        }
    )

    final, source = apply_critic(policy, critic)

    assert critic.corrected_next_action == "use_tool"
    assert final.next_action == "use_tool"
    assert final.tool_name == "get_weather"
    assert final.tool_query == "location:上海"
    assert source == "critic_revision"


def test_critic_search_alias_normalizes_to_use_tool():
    from cognitive_module.orchestration.dialogue_policy import apply_critic, normalize_critic, normalize_policy

    policy = normalize_policy(
        {
            "next_action": "respond",
            "dialogue_act": "chat",
            "tool_name": "tavily_search",
            "tool_query": "昨天世界杯的战果怎么样 最新 结果 数据",
        }
    )
    critic = normalize_critic(
        {
            "verdict": "revise",
            "reason": "用户询问实时事实，应调用搜索工具。",
            "corrected_next_action": "search",
        }
    )

    final, source = apply_critic(policy, critic)

    assert critic.corrected_next_action == "use_tool"
    assert final.next_action == "use_tool"
    assert final.tool_name == "tavily_search"
    assert final.tool_query == "昨天世界杯的战果怎么样 最新 结果 数据"
    assert source == "critic_revision"


def test_critic_chat_alias_normalizes_to_respond():
    from cognitive_module.orchestration.dialogue_policy import apply_critic, normalize_critic, normalize_policy

    policy = normalize_policy(
        {
            "next_action": "clarify",
            "dialogue_act": "greeting",
            "clarification_question": "需要我帮你查什么？",
        }
    )
    critic = normalize_critic(
        {
            "verdict": "revise",
            "reason": "用户只是闲聊，应该自然回应。",
            "corrected_next_action": "chat",
        }
    )

    final, source = apply_critic(policy, critic)

    assert critic.corrected_next_action == "respond"
    assert final.next_action == "respond"
    assert final.clarification_question == ""
    assert source == "critic_revision"


def test_decision_center_recovers_active_task_slot_answer_without_weather_hardcode(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        prompts.append(prompt)
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond",
                    dialogue_act="weather_query_confirm",
                    user_meaning="用户补充了天气查询的城市。",
                    reason="上下文显示正在处理天气任务，用户给出了地点。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (
                _critic_json(
                    "revise",
                    reason="用户补充了缺失槽位，应继续原任务并调用工具。",
                    corrected_next_action="tool_call",
                ),
                "test-critic",
            )
        return ("上海今天气温约26度，出门注意防晒。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    main.chat_graph._session_working_context["rt-active-task-weather"] = {
        "active_task": {
            "intent": "weather_query",
            "missing_slots": ["city"],
            "filled_slots": {},
            "question": "你想查询哪个城市的天气？",
            "created_turn_id": 1,
            "last_turn_id": 1,
            "ttl_turns": 2,
        }
    }

    result = main.chat_graph.run("rt-active-task-weather", "上海。")

    assert result["intent"] == "weather_query"
    assert result["slots"]["city"] == "上海"
    assert result["requires_clarification"] is False
    assert result["need_tool"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "mcp_content"
    assert result["tool_query"] == ""
    assert result["mcp_request"]["query"] == "上海今天天气预报"
    assert result["mcp_result"]["query"] == "上海今天天气预报"
    assert "tool_router" in _steps(result)
    assert "mcp_content" in _steps(result)
    assert any("工作上下文" in prompt for prompt in prompts if "Dialogue Policy" in prompt)


def test_completed_pending_weather_forces_tool_even_if_policy_responds(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond",
                    dialogue_act="chat",
                    user_meaning="模型误把补槽回答当普通回复。",
                    reason="测试后端必须恢复原任务并继续执行。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("上海今天多云，气温适中。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    main.chat_graph._session_working_context["rt-pending-weather-force-tool"] = {
        "active_task": {
            "intent": "weather_query",
            "missing_slots": ["city"],
            "filled_slots": {"date": "today"},
            "question": "你想查询哪个城市的天气？",
            "created_turn_id": 1,
            "last_turn_id": 1,
            "ttl_turns": 2,
        }
    }

    result = main.chat_graph.run("rt-pending-weather-force-tool", "上海的")

    assert result["intent"] == "weather_query"
    assert result["slots"]["city"] == "上海"
    assert result["requires_clarification"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "mcp_content"
    assert result["mcp_request"]["query"] == "上海今天天气预报"
    assert "mcp_content" in _steps(result)
    assert "llm_clarification" not in str(result["decision_result"])


def test_weather_policy_rescue_keeps_real_missing_slot_for_followup(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "respond",
                    dialogue_act="greeting",
                    user_meaning="模型误判为普通闲聊。",
                    reason="测试 policy 未主动识别天气查询。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("你想查询哪个城市的天气？", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-weather-rescue-slot", "今天天气怎么样")

    assert result["intent"] == "weather_query"
    assert result["requires_clarification"] is True
    assert result["missing_slots"] == ["city"]
    assert result["working_context_after"]["active_task"]["missing_slots"] == ["city"]
    assert result["decision_result"]["final_decision_source"] == "deterministic_weather_rescue"


def test_policy_clarify_recomputes_weather_missing_slots(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "clarify",
                    dialogue_act="weather_query",
                    slots={"date": "today"},
                    missing_slots=["llm_clarification"],
                    clarification_question="你想查询哪个城市的天气？",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("你想查询哪个城市的天气？", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-policy-weather-clarify", "今天天气怎么样")

    assert result["intent"] == "weather_query"
    assert result["slots"] == {"date": "today"}
    assert result["missing_slots"] == ["city"]
    assert result["pending_clarification"]["missing_slots"] == ["city"]
    assert result["working_context_after"]["active_task"]["missing_slots"] == ["city"]
    assert "llm_clarification" not in result["missing_slots"]


@pytest.mark.parametrize(
        ("session_id", "text", "dialogue_act", "policy_slots", "expected_missing", "expected_slots"),
        [
            ("rt-policy-reminder-clarify", "提醒我吃药", "reminder_create", {}, ["time"], {"reminder_content": "吃药"}),
            ("rt-policy-health-clarify", "我想咨询一下身体情况", "health_consult", {}, ["symptom"], {}),
            ("rt-policy-content-clarify", "给我放点东西", "content_request", {}, ["content_type"], {}),
        ],
    )
def test_policy_clarify_writes_schema_backed_pending(
    monkeypatch,
    session_id,
    text,
    dialogue_act,
    policy_slots,
    expected_missing,
    expected_slots,
):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "clarify",
                    dialogue_act=dialogue_act,
                    slots=policy_slots,
                    missing_slots=["llm_clarification"],
                    clarification_question="我还需要补充一点信息。",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("我还需要补充一点信息。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run(session_id, text)

    assert result["intent"] == dialogue_act
    assert result["missing_slots"] == expected_missing
    for key, value in expected_slots.items():
        assert result["slots"][key] == value
    assert result["pending_clarification"]["intent"] == dialogue_act
    assert result["pending_clarification"]["missing_slots"] == expected_missing
    assert result["working_context_after"]["active_task"]["intent"] == dialogue_act
    assert result["working_context_after"]["active_task"]["missing_slots"] == expected_missing
    assert "llm_clarification" not in result["working_context_after"]["active_task"]["missing_slots"]


def test_unstructured_policy_clarify_does_not_write_active_task(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (
                _policy_json(
                    "clarify",
                    dialogue_act="chat",
                    missing_slots=["llm_clarification"],
                    clarification_question="你是想继续聊这个话题吗？",
                ),
                "test-policy",
            )
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("你是想继续聊这个话题吗？", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)

    result = main.chat_graph.run("rt-policy-chat-clarify", "这个怎么说")

    assert result["intent"] == "chat"
    assert result["missing_slots"] == []
    assert result["pending_clarification"] == {}
    assert "active_task" not in result["working_context_after"]


def test_plain_dialogue_prompt_omits_irrelevant_system_noise(monkeypatch):
    prompts = []

    def fake_llm(prompt, *args, **kwargs):
        prompts.append(prompt)
        if "Dialogue Policy" in prompt:
            return (_policy_json("respond"), "test-policy")
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("我在呢，咱们慢慢聊。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-clean-prompt", "你好")

    response_prompt = prompts[-1]
    assert result["response"] == "我在呢，咱们慢慢聊。"
    assert "UniTS传感器风险上下文" not in response_prompt
    assert "MCP/检索参考" not in response_prompt
    assert "Action result" not in response_prompt
    assert "像当前家属角色自然接话" in response_prompt


def test_plain_dialogue_does_not_force_yaode_prefix(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        if "Dialogue Policy" in prompt:
            return (_policy_json("respond"), "test-policy")
        if "Dialogue Critic" in prompt:
            return (_critic_json("approve"), "test-critic")
        return ("好的，我在。", "test-response")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-no-yaode", "你好")

    assert result["response"] == "好的，我在。"
    assert not result["response"].startswith("要得，")


def test_memory_writer_fallback_does_not_use_heard_you_phrase():
    state = main.chat_graph._memory_writer_node(
        {
            "session_id": "rt-memory-fallback",
            "user_text": "你好",
            "route": [],
            "intent": "chat",
            "slots": {},
        }
    )

    assert state["response"]
    assert "我听到了" not in state["response"]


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
    assert "可靠的最新信息" in result["response"] or "暂时没拿到" in result["response"]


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
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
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
    def fake_llm(prompt, *args, **kwargs):
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
        return ("我根据内容服务讲一个防诈骗小故事。", "test-llm")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
    result = main.chat_graph.run("rt-f", "给我讲一个适合老人听的防诈骗小故事。")
    steps = _steps(result)
    assert result["memory_used"] is False
    assert result["tool_type"] == "mcp_content"
    assert "mcp_content" in steps
    assert "诈骗" in result["response"] or "骗局" in result["response"]


def test_llm_response_is_normalized_to_simplified_chinese(monkeypatch):
    def fake_llm(prompt, *args, **kwargs):
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
        return ("好的，我會陪你慢慢聊，別擔心。", "test-llm")

    monkeypatch.setattr(main, "call_llm_with_retry", fake_llm)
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
        prompts.append(prompt)
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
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
        prompts.append(prompt)
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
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
        prompts.append(prompt)
        staged = _dialogue_stage_response(prompt)
        if staged is not None:
            return staged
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
    assert result["response"]
    assert "暂时" in result["response"] or "可靠" in result["response"]


def test_memory_failure_is_graceful():
    main.chat_graph._mem0 = FakeMemoryService(fail=True)
    result = main.chat_graph.run("rt-i", "你还记得我之前说过我喜欢什么音乐吗？")
    assert result["memory_rounds"] >= 1
    assert result["errors"]
    assert result["response"]
    assert "不能乱猜" in result["response"] or "没法读取" in result["response"]
