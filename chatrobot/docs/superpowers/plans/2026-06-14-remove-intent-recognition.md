# Remove Intent Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove runtime dependence on the current intent recognition and slot extraction layer while keeping text chat, audio chat, memory retrieval, reminders, external search, high-risk handling, TTS, and digital-human streaming functional.

**Architecture:** Replace the intent classifier as the decision source with a deterministic flow policy that routes by observable request features: high-risk signals, memory lookup phrases, local action phrases, content/weather/search needs, and plain chat fallback. Keep compatibility fields such as `intent`, `slots`, and `decision_result` in responses for frontend and tests, but mark them as flow-policy compatibility data rather than LLM intent output. Physically deleting the old intent modules comes after the runtime no longer imports or calls them.

**Tech Stack:** Python, FastAPI, LangGraph, pytest, existing `tools.react_tool_router`, existing reminder/content/search services, React frontend status panels.

---

## Scope And Safety Rules

- Work on branch `intent-removal`.
- Do not stage or revert the unrelated dirty files already present in the working tree.
- Functional removal comes first: no runtime call to `DashScopeIntentSlotExtractor.extract`, `_dashscope_fallback_intent_slots`, or `coerce_intent_detection_result`.
- Keep old public response keys during the first pass: `intent`, `slots`, `missing_slots`, `need_clarification`, `decision_result`, `react_trace`, and `node_timings`.
- Do not remove ASR normalization, memory retrieval, reminder actions, Tavily search, TTS, or digital-human flow.
- Treat flow health as more important than physical deletion. Remove dead files only after focused tests pass.

## File Map

- Create: `cognitive_module/orchestration/flow_policy.py`
  - Owns no-intent routing decisions.
  - Provides a small typed decision object and conversion to legacy-compatible state fields.
- Modify: `cognitive_module/orchestration/chat_graph.py`
  - Replace classifier-backed `_intent_slot_node` use inside `_llm_decision_center_node`.
  - Keep graph shape and streaming driver intact.
  - Stop central intent-slot clarification from gating normal conversation.
- Modify: `tools/react_tool_router.py`
  - Strengthen dynamic fact and sports/esports routing phrases so ASR-noisy questions trigger Tavily.
- Modify: `cognitive_module/tests/test_search_routing.py`
  - Point search-routing tests at the new flow policy or graph behavior instead of `build_search_decision`.
- Modify: `tests/test_final_react_runtime_flow.py`
  - Add no-intent regression tests for plain chat, memory, Tavily, and ASR-noisy esports queries.
- Optional after backend passes: `frontend/src/hooks/useChatRobot.ts`
  - Rename the user-facing status title from `意图识别` to `流程决策`.
  - Edit carefully because this file already has unrelated dirty changes.
- Cleanup candidate only after tests pass: `cognitive_module/intent_contract.py`, `cognitive_module/intent.py`, intent-related duplicate helpers in `cognitive_module/main.py`
  - Remove only if `rg "IntentSlot|intent_contract|_dashscope_fallback_intent_slots|coerce_intent_detection_result"` shows no runtime imports.

---

### Task 1: Add Characterization Tests For No-Intent Runtime

**Files:**
- Modify: `tests/test_final_react_runtime_flow.py`
- Modify: `cognitive_module/tests/test_search_routing.py`

- [ ] **Step 1: Add a test proving the classifier is not called**

Add this test near the existing runtime flow tests:

```python
def test_plain_chat_does_not_call_intent_extractor(monkeypatch):
    class BombIntentExtractor:
        def extract(self, *args, **kwargs):
            raise AssertionError("intent extractor should not be called")

    monkeypatch.setattr(main.chat_graph, "_dashscope_intent_slots", BombIntentExtractor())
    result = main.chat_graph.run("rt-no-intent", "你好，今天想和你聊聊天。")

    assert result["final_react_enabled"] is True
    assert result["decision_result"]["next_action"] == "respond"
    assert result["tool_used"] is False
    assert result["memory_used"] is False
    assert not any(
        item.get("step") == "llm_decision_center.intent_slot"
        for item in result.get("errors", [])
    )
```

- [ ] **Step 2: Add a test for the screenshot-style ASR-noisy esports query**

Add this test:

```python
def test_asr_noisy_valorant_result_question_uses_tavily(monkeypatch):
    monkeypatch.setattr(main, "TAVILY_API_KEY", "")
    result = main.chat_graph.run(
        "rt-valorant-noisy",
        "昨天无畏契约噢伦敦大师赛哪两支队伍伍赢了?",
    )
    steps = _steps(result)

    assert result["memory_used"] is False
    assert result["tool_used"] is True
    assert result["tool_type"] == "tavily_search"
    assert "tool_router" in steps
    assert "tavily_search" in steps
    assert "无畏契约" in result["mcp_search_query"]
```

- [ ] **Step 3: Add a flow-policy search routing test**

In `cognitive_module/tests/test_search_routing.py`, add:

```python
from cognitive_module.orchestration.flow_policy import build_flow_decision


def test_flow_policy_routes_yesterday_esports_winner_question_to_search():
    decision = build_flow_decision(
        user_text="昨天无畏契约伦敦大师赛哪两支队伍赢了?",
        normalized_text="昨天无畏契约伦敦大师赛哪两支队伍赢了?",
    )

    assert decision.need_tool is True
    assert decision.tool_type == "tavily_search"
    assert "无畏契约" in decision.tool_query
    assert decision.reason == "dynamic_fact_search"
```

- [ ] **Step 4: Run tests and confirm they fail before implementation**

Run:

```bash
python3 -m pytest tests/test_final_react_runtime_flow.py::test_plain_chat_does_not_call_intent_extractor tests/test_final_react_runtime_flow.py::test_asr_noisy_valorant_result_question_uses_tavily cognitive_module/tests/test_search_routing.py::test_flow_policy_routes_yesterday_esports_winner_question_to_search -q
```

Expected: fail because `flow_policy.py` does not exist and the graph still calls the intent extractor.

- [ ] **Step 5: Commit only test changes**

```bash
git add tests/test_final_react_runtime_flow.py cognitive_module/tests/test_search_routing.py
git commit -m "test: characterize no-intent flow routing"
```

---

### Task 2: Introduce Flow Policy

**Files:**
- Create: `cognitive_module/orchestration/flow_policy.py`
- Modify: `tools/react_tool_router.py`
- Test: `cognitive_module/tests/test_search_routing.py`

- [ ] **Step 1: Create the decision module**

Create `cognitive_module/orchestration/flow_policy.py`:

```python
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping

try:
    from tools.react_tool_router import route_react_tool
except Exception:
    from react_tool_router import route_react_tool


@dataclass(frozen=True)
class FlowDecision:
    normalized_text: str
    compatibility_intent: str = "chat"
    slots: Dict[str, Any] = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    is_complete: bool = True
    need_memory: bool = False
    need_tool: bool = False
    tool_type: str = "none"
    tool_needed: str = "none"
    tool_hint: str = ""
    tool_query: str = ""
    should_execute_action: bool = False
    should_write_memory: bool = False
    memory_query: str = ""
    reason: str = "plain_chat"


MEMORY_QUERY_HINTS = (
    "你还记得",
    "你记得",
    "我之前说过",
    "之前说过",
    "我的爱好",
    "我喜欢什么",
    "我叫什么",
)

ACTION_HINTS = (
    "提醒我",
    "帮我提醒",
    "设个提醒",
    "创建提醒",
    "通知家属",
    "联系家属",
    "播放",
)

DYNAMIC_FACT_HINTS = (
    "昨天",
    "前天",
    "今天",
    "今晚",
    "最近",
    "最新",
    "现在",
    "目前",
    "比赛",
    "赛程",
    "结果",
    "比分",
    "赢了",
    "胜利",
    "冠军",
    "排名",
    "大师赛",
    "无畏契约",
    "瓦罗兰特",
    "VCT",
    "CS2",
    "斯诺克",
)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "").strip())


def _looks_like_dynamic_fact(text: str) -> bool:
    raw = _compact(text)
    if not raw:
        return False
    if any(hint in raw for hint in DYNAMIC_FACT_HINTS):
        return True
    return bool(re.search(r"(哪两支|谁|哪个|多少|第几).{0,24}(赢|胜|冠军|比分|结果|排名)", raw))


def _compat_intent_for_tool(tool_type: str, text: str) -> str:
    raw = _compact(text)
    if tool_type == "action_executor":
        return "chat"
    if any(k in raw for k in ("天气", "气温", "下雨", "空气质量")):
        return "weather_query"
    return "chat"


def build_flow_decision(
    user_text: str,
    normalized_text: str = "",
    *,
    state: Mapping[str, Any] | None = None,
) -> FlowDecision:
    text = str(normalized_text or user_text or "").strip()
    raw = _compact(text)
    if not raw:
        return FlowDecision(normalized_text="", reason="empty_input")

    if any(hint in raw for hint in MEMORY_QUERY_HINTS):
        return FlowDecision(
            normalized_text=text,
            compatibility_intent="memory_query",
            need_memory=True,
            memory_query=text,
            reason="memory_query_hint",
        )

    route_state = {
        "normalized_text": text,
        "user_text": user_text,
        "intent": "chat",
        "slots": {},
        "decision_result": {},
        **dict(state or {}),
    }
    route = route_react_tool(route_state)
    tool_type = str(route.get("tool_type") or "none")
    if tool_type != "none":
        query = str(route.get("query") or text).strip()
        return FlowDecision(
            normalized_text=text,
            compatibility_intent=_compat_intent_for_tool(tool_type, text),
            need_tool=True,
            tool_type=tool_type,
            tool_needed=tool_type,
            tool_hint=tool_type,
            tool_query=query,
            should_execute_action=tool_type == "action_executor",
            reason=str(route.get("reason") or "tool_route"),
        )

    if _looks_like_dynamic_fact(text):
        return FlowDecision(
            normalized_text=text,
            compatibility_intent="chat",
            need_tool=True,
            tool_type="tavily_search",
            tool_needed="tavily_search",
            tool_hint="tavily_search",
            tool_query=text,
            reason="dynamic_fact_search",
        )

    return FlowDecision(normalized_text=text)


def decision_to_legacy_payload(decision: FlowDecision) -> Dict[str, Any]:
    return {
        "intent": decision.compatibility_intent,
        "slots": dict(decision.slots),
        "missing_slots": list(decision.missing_slots),
        "is_complete": bool(decision.is_complete),
        "need_memory": bool(decision.need_memory),
        "memory_query": decision.memory_query,
        "need_tool": bool(decision.need_tool),
        "tool_hint": decision.tool_hint,
        "tool_type": decision.tool_type,
        "tool_needed": decision.tool_needed,
        "tool_query": decision.tool_query,
        "should_execute_action": bool(decision.should_execute_action),
        "should_write_memory": bool(decision.should_write_memory),
        "flow_policy_reason": decision.reason,
        "intent_source": "flow_policy_compat",
    }
```

- [ ] **Step 2: Strengthen `tools/react_tool_router.py` dynamic hints**

Update `REALTIME_HINTS` to include:

```python
"昨天",
"前天",
"今晚",
"赛程",
"结果",
"比分",
"赢了",
"胜利",
"大师赛",
"无畏契约",
"瓦罗兰特",
"VCT",
"CS2",
```

Update `_needs_tavily` with:

```python
if re.search(r"(哪两支|谁|哪个|多少|第几).{0,24}(赢|胜|冠军|比分|结果|排名)", text):
    return True
```

- [ ] **Step 3: Run flow-policy tests**

Run:

```bash
python3 -m pytest cognitive_module/tests/test_search_routing.py -q
```

Expected: the new flow-policy test passes, and existing search routing tests either pass or are updated in Task 5 to stop depending on `main.build_search_decision`.

- [ ] **Step 4: Commit flow policy**

```bash
git add cognitive_module/orchestration/flow_policy.py tools/react_tool_router.py cognitive_module/tests/test_search_routing.py
git commit -m "feat: add no-intent flow policy"
```

---

### Task 3: Bypass Intent Extractor In ChatGraph

**Files:**
- Modify: `cognitive_module/orchestration/chat_graph.py`
- Test: `tests/test_final_react_runtime_flow.py`

- [ ] **Step 1: Import the flow policy**

Add near other orchestration imports:

```python
try:
    from cognitive_module.orchestration.flow_policy import build_flow_decision, decision_to_legacy_payload
except Exception:
    from orchestration.flow_policy import build_flow_decision, decision_to_legacy_payload
```

- [ ] **Step 2: Add a state initializer helper**

Add this method before `_llm_decision_center_node`:

```python
def _flow_policy_node(self, state: ChatState) -> ChatState:
    session_id = state.get("session_id", "default")
    text = state.get("user_text", "")
    turn_id = self._session_turns.get(session_id, 0) + 1
    self._session_turns[session_id] = turn_id

    decision = build_flow_decision(
        user_text=text,
        normalized_text=state.get("normalized_text") or text,
        state=state,
    )
    legacy = decision_to_legacy_payload(decision)

    state["raw_text"] = text
    state["turn_id"] = turn_id
    state["intent"] = legacy["intent"]
    state["intent_source"] = legacy["intent_source"]
    state["slots"] = legacy["slots"]
    state["missing_slots"] = legacy["missing_slots"]
    state["normalized_text"] = decision.normalized_text
    state["is_complete"] = legacy["is_complete"]
    state["need_clarification"] = False
    state["requires_clarification"] = False
    state["clarification_question"] = ""
    state["pending_clarification"] = {}
    state["utterance_type"] = "request" if decision.need_tool or decision.need_memory else "unknown"
    state["should_execute_action"] = legacy["should_execute_action"]
    state["should_write_memory"] = legacy["should_write_memory"]
    state["memory_candidates"] = []
    state["intent_result_before_validation"] = {}
    state["intent_result_after_validation"] = {
        "intent": legacy["intent"],
        "slots": legacy["slots"],
        "missing_slots": legacy["missing_slots"],
        "source": "flow_policy_compat",
    }
    state["schema_validation"] = {
        "intent_recognition_removed": True,
        "flow_policy_reason": legacy["flow_policy_reason"],
    }
    state["flow_policy_decision"] = legacy
    state["need_memory"] = legacy["need_memory"]
    state["memory_query"] = legacy["memory_query"]
    state["need_tool"] = legacy["need_tool"]
    state["tool_hint"] = legacy["tool_hint"]
    state["tool_type"] = legacy["tool_type"]
    state["tool_needed"] = legacy["tool_needed"]
    state["tool_query"] = legacy["tool_query"]
    state["decision_result"] = {
        "normalized_text": decision.normalized_text,
        "intent": legacy["intent"],
        "intent_source": "flow_policy_compat",
        "slots": legacy["slots"],
        "is_complete": True,
        "clarification_question": "",
        "need_memory": legacy["need_memory"],
        "memory_query": legacy["memory_query"],
        "need_tool": legacy["need_tool"],
        "tool_hint": legacy["tool_hint"],
        "tool_type": legacy["tool_type"],
        "tool_query": legacy["tool_query"],
        "risk_level": state.get("risk_level", "normal"),
        "risk_reason": state.get("risk_reason", ""),
        "next_action": "respond",
        "response_plan": self._build_response_plan("respond"),
        "flow_policy_reason": legacy["flow_policy_reason"],
    }
    self._pending_clarifications.pop(session_id, None)
    return state
```

- [ ] **Step 3: Replace the classifier call in `_llm_decision_center_node`**

Replace:

```python
if not state.get('intent_result_after_validation'):
    try:
        state = self._intent_slot_node(state)
    except Exception as exc:
        ...
```

with:

```python
if not state.get("intent_result_after_validation"):
    state = self._flow_policy_node(state)
```

- [ ] **Step 4: Preserve policy tool decisions in `_llm_decision_center_node`**

After `tool_already_injected = ...`, set:

```python
policy = state.get("flow_policy_decision") if isinstance(state.get("flow_policy_decision"), dict) else {}
policy_wants_memory = bool(policy.get("need_memory"))
policy_wants_tool = bool(policy.get("need_tool"))
```

Replace memory/tool request checks with:

```python
memory_requested = bool(policy_wants_memory or self._should_retrieve_memory(text))
...
tool_requested = bool(policy_wants_tool or self._should_use_external_tool(text, state))
if not high_risk and is_complete and not need_memory and not memory_requested and tool_requested:
    ...
```

When building `decision`, use policy-backed fields:

```python
"tool_hint": str(policy.get("tool_hint") or self._build_tool_hint(text, state)),
"tool_type": str(policy.get("tool_type") or state.get("tool_type") or ""),
"tool_query": str(policy.get("tool_query") or (text if need_tool else state.get("tool_query", ""))),
```

- [ ] **Step 5: Run no-intent runtime tests**

Run:

```bash
python3 -m pytest tests/test_final_react_runtime_flow.py::test_plain_chat_does_not_call_intent_extractor tests/test_final_react_runtime_flow.py::test_asr_noisy_valorant_result_question_uses_tavily -q
```

Expected: both pass.

- [ ] **Step 6: Commit graph bypass**

```bash
git add cognitive_module/orchestration/chat_graph.py tests/test_final_react_runtime_flow.py
git commit -m "feat: bypass intent extractor in chat graph"
```

---

### Task 4: Remove Intent-Driven Clarification As A Gate

**Files:**
- Modify: `cognitive_module/orchestration/chat_graph.py`
- Test: `tests/test_final_react_runtime_flow.py`

- [ ] **Step 1: Make completeness policy-driven**

Keep `_completeness_judge_node`, but ensure it does not use missing intent slots:

```python
def _completeness_judge_node(self, state: ChatState) -> ChatState:
    state["is_complete"] = True
    state["need_clarification"] = False
    state["requires_clarification"] = False
    self._append_react_trace(state, "completeness_judge", is_complete=True, source="flow_policy")
    return state
```

- [ ] **Step 2: Add reminder clarification regression**

Add:

```python
def test_reminder_without_time_reaches_action_tool_not_intent_clarify():
    result = main.chat_graph.run("rt-reminder-no-time", "提醒我吃药")
    steps = _steps(result)

    assert "clarification" not in steps
    assert "action" in steps
    assert result["tool_used"] is True
```

This keeps clarification inside the reminder tool layer instead of the removed central intent layer.

- [ ] **Step 3: Run reminder and runtime tests**

Run:

```bash
python3 -m pytest tests/test_final_react_runtime_flow.py::test_reminder_without_time_reaches_action_tool_not_intent_clarify tests/test_reminder_tool_integration.py -q
```

Expected: pass. If the exact response text differs, assert route/tool behavior rather than wording.

- [ ] **Step 4: Commit clarification gate removal**

```bash
git add cognitive_module/orchestration/chat_graph.py tests/test_final_react_runtime_flow.py
git commit -m "refactor: move clarification out of intent gate"
```

---

### Task 5: Update Legacy Search Tests And Compatibility Fields

**Files:**
- Modify: `cognitive_module/tests/test_search_routing.py`
- Modify: `tests/test_final_react_runtime_flow.py`
- Possibly modify: `cognitive_module/orchestration/chat_graph.py`

- [ ] **Step 1: Replace `main.build_search_decision` test dependency**

Change tests like:

```python
decision = main.build_search_decision("chat", {}, text, text)
```

to:

```python
decision = build_flow_decision(user_text=text, normalized_text=text)
```

Then assert:

```python
self.assertTrue(decision.need_tool)
self.assertEqual(decision.tool_type, "tavily_search")
self.assertEqual(decision.reason, "dynamic_fact_search")
```

- [ ] **Step 2: Assert compatibility payload remains available**

Add:

```python
def test_no_intent_flow_keeps_frontend_compatibility_fields():
    result = main.chat_graph.run("rt-compat", "你好，今天想和你聊聊天。")

    assert "intent" in result
    assert "slots" in result
    assert "decision_result" in result
    assert result["decision_result"]["intent_source"] == "flow_policy_compat"
    assert result["schema_validation"]["intent_recognition_removed"] is True
```

- [ ] **Step 3: Run focused compatibility tests**

Run:

```bash
python3 -m pytest cognitive_module/tests/test_search_routing.py tests/test_final_react_runtime_flow.py -q
```

Expected: pass.

- [ ] **Step 4: Commit test migration**

```bash
git add cognitive_module/tests/test_search_routing.py tests/test_final_react_runtime_flow.py cognitive_module/orchestration/chat_graph.py
git commit -m "test: migrate routing checks to flow policy"
```

---

### Task 6: Optional Frontend Label Cleanup

**Files:**
- Modify: `frontend/src/hooks/useChatRobot.ts`
- Test: `tests/test_frontend_chat_static.py`

- [ ] **Step 1: Inspect current dirty changes before editing**

Run:

```bash
git diff -- frontend/src/hooks/useChatRobot.ts
```

Expected: understand existing user changes and avoid overwriting them.

- [ ] **Step 2: Rename status label only**

Change:

```ts
intent: '意图识别',
```

to:

```ts
intent: '流程决策',
```

Keep the `intent` key unchanged so the frontend data contract remains stable.

- [ ] **Step 3: Run frontend static test**

Run:

```bash
python3 -m pytest tests/test_frontend_chat_static.py -q
```

Expected: pass.

- [ ] **Step 4: Commit only the label change**

```bash
git add frontend/src/hooks/useChatRobot.ts tests/test_frontend_chat_static.py
git commit -m "chore: rename intent panel to flow decision"
```

---

### Task 7: Runtime Cleanup After Functional Removal

**Files:**
- Modify only files reported by search as dead intent imports.

- [ ] **Step 1: Search remaining runtime intent dependencies**

Run:

```bash
rg "DashScopeIntentSlotExtractor|_dashscope_fallback_intent_slots|coerce_intent_detection_result|intent_contract|_intent_slot_node|build_search_decision" cognitive_module tools tests -g '*.py'
```

Expected: remaining hits are either tests explicitly covering compatibility or unused code.

- [ ] **Step 2: Remove unused imports from `cognitive_module/orchestration/chat_graph.py`**

Remove imports that are no longer referenced in that file. Verify with:

```bash
python3 -m py_compile cognitive_module/orchestration/chat_graph.py
```

Expected: no output and exit code 0.

- [ ] **Step 3: Keep or delete old intent modules based on import search**

If `rg "intent_contract|from \\.intent|from cognitive_module.intent" cognitive_module tools tests -g '*.py'` still reports runtime imports, keep `intent_contract.py` and `intent.py` as dormant compatibility modules in this PR.

If there are no runtime imports, delete them with normal git file deletion and run the full focused test set in Task 8.

- [ ] **Step 4: Commit cleanup**

```bash
git add cognitive_module tools tests
git commit -m "refactor: remove dead intent runtime dependencies"
```

---

### Task 8: Verification Gate

**Files:**
- No new code unless a verification failure identifies a concrete bug.

- [ ] **Step 1: Compile changed Python modules**

Run:

```bash
python3 -m py_compile cognitive_module/orchestration/chat_graph.py cognitive_module/orchestration/flow_policy.py tools/react_tool_router.py cognitive_module/main.py
```

Expected: no output and exit code 0.

- [ ] **Step 2: Run core runtime tests**

Run:

```bash
python3 -m pytest tests/test_final_react_runtime_flow.py cognitive_module/tests/test_search_routing.py tests/test_reminder_tool_integration.py tests/test_memory.py -q
```

Expected: pass.

- [ ] **Step 3: Run audio-path tests because user issue started from ASR**

Run:

```bash
python3 -m pytest tests/test_speech_vad_trim.py speech_module/tests/test_asr_vad_endpoint.py -q
```

Expected: pass or fail only for unavailable local model/service dependencies. If unavailable, record the exact blocker in the final summary.

- [ ] **Step 4: Run frontend static tests if frontend label changed**

Run:

```bash
python3 -m pytest tests/test_frontend_chat_static.py tests/test_frontend_device_contracts.py -q
```

Expected: pass.

- [ ] **Step 5: Manual smoke cases**

Run these through `main.chat_graph.run` or `/api/graph/diagnose`:

```python
cases = [
    ("plain", "你好，今天想和你聊聊天。", "respond"),
    ("esports", "昨天无畏契约噢伦敦大师赛哪两支队伍伍赢了?", "use_tool"),
    ("memory", "你还记得我之前说过我喜欢什么音乐吗？", "retrieve_memory"),
    ("reminder", "提醒我吃药", "use_tool"),
    ("risk", "我胸口很闷喘不过气", "high_risk"),
]
```

Expected: each case reaches the expected route category without calling the intent extractor.

- [ ] **Step 6: Final diff review**

Run:

```bash
git status --short
git diff --stat origin/intent-removal...HEAD
rg "intent extractor should not be called|flow_policy_compat|intent_recognition_removed" tests cognitive_module -g '*.py'
```

Expected: diff contains only planned files; markers exist in tests and runtime compatibility payload.

---

## Self-Review

- Spec coverage: removes runtime intent recognition, keeps flow running, preserves API compatibility, covers ASR-noisy esports query, memory, reminders, search, high risk, audio, and frontend label.
- Placeholder scan: no implementation step relies on unspecified behavior; cleanup is conditional on explicit `rg` output.
- Type consistency: `FlowDecision` fields match `decision_to_legacy_payload` and ChatGraph state assignments.
- Scope check: this plan intentionally avoids rewriting ASR, TTS, digital human, memory storage, or reminder internals.
