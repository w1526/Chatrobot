# 最终版 ReACT 运行时实现说明

当前 FastAPI 主服务已经切换到 final ReACT。仓库根目录 `final_ReACT.png` 是视觉参考，运行基准以本文 Mermaid 和 `cognitive_module/main.py::ChatGraph._build_graph()` 为准。

## 运行真相

FastAPI 启动入口仍是：

```bash
uvicorn cognitive_module.main:app
```

`cognitive_module/main.py` 中直接实例化：

```python
app = FastAPI(title='LangGraph ChatRobot')
chat_graph = ChatGraph()
```

因此 `/api/chat/text`、`/api/chat/text/stream`、`/api/chat/audio`、`/api/chat/audio/stream`、`/api/chat/audio/chunk` 和 `/api/graph/diagnose` 当前实际使用的是：

```text
cognitive_module.main.ChatGraph
```

`cognitive_module/graph.py` 保留为拆分版/参考实现，不再作为“看起来实现了但主服务未调用”的交付依据。本次真正改造的是 `main.py` 中的主服务运行图。

## 主服务节点顺序

`main.py::ChatGraph._build_graph()` 当前编译的节点顺序为：

```text
asr
-> dialect_normalizer
-> emotion
-> units
-> llm_decision_center
-> completeness_judge
-> clarification | memory_need_judge
-> memory_retriever -> memory_result_injection -> llm_decision_center
-> external_tool_need_judge
-> tool_router -> tool_type_judge
-> tavily_search | mcp_content | action
-> tool_result_injection -> llm_decision_center
-> high_risk_judge
-> high_risk_intervention | response_generator
-> memory_writer
-> memory_cleanup
-> END
```

流式接口也已经绕开旧手写固定链路，改为先执行同一个 `self._app.invoke()` final ReACT 图，再继续做 TTS/数字人流式输出。

## 被替换的旧链路

旧固定链路：

```text
dialect_normalizer -> emotion -> intent_slot -> memory_retriever -> units
-> tool_router -> action -> mcp_content -> llm_decision_hub
```

已经不再作为主运行图。`intent_slot` 仍作为 `llm_decision_center` 内部兼容能力使用，但不再是图上的固定前置节点，也不再固定触发记忆和工具。

## 决策中心

`llm_decision_center` 一次性输出结构化决策：

- `intent`
- `slots`
- `is_complete`
- `clarification_question`
- `need_memory`
- `memory_query`
- `need_tool`
- `tool_hint`
- `tool_type`
- `tool_query`
- `risk_level`
- `risk_reason`
- `next_action`
- `response_plan`

明显高风险会在这里优先短路为 `next_action=high_risk`，避免普通记忆检索和 Tavily 搜索拖慢干预。

## 按需记忆

记忆检索只在 `llm_decision_center` 判断 `need_memory=true` 或 `next_action=retrieve_memory` 时进入：

```text
llm_decision_center -> memory_need_judge -> memory_retriever
-> memory_result_injection -> llm_decision_center
```

普通闲聊、实时外部事实、天气新闻、故事笑话等不会默认查用户记忆。`CHATROBOT_REACT_MAX_MEMORY_ROUNDS` 默认 `1`，超过轮数会在 `react_trace` 标记 `stopped_by_round_limit` 并继续生成回复。

## 按需工具

工具只在 `llm_decision_center` 判断 `need_tool=true` 或 `next_action=use_tool` 时进入：

```text
llm_decision_center -> external_tool_need_judge -> tool_router
-> tool_type_judge -> tavily_search | mcp_content | action
-> tool_result_injection -> llm_decision_center
```

工具选择规则：

- `tavily_search`：最新事实、体育冠军、新闻、政策、排名、当前人物身份、外部事实核查。
- `mcp_content`：weather、news、music、story、joke、health_knowledge、anti_fraud、calendar、air_quality、life_advice、family_message、nearby_service。
- `action`：提醒、播放、通知家属、发送家庭消息、本地服务调用。

Tavily key 只从 `TAVILY_API_KEY` 读取，不硬编码。工具失败时状态中会设置失败结果，最终回复会说明无法获取可靠最新信息，不编造。

### Tavily 多跳查询

`tavily_search` 节点内部已经从单次搜索升级为有上限的迭代式 research 流程。它会根据用户问题和已获得证据循环执行：

```text
生成/选择下一条查询 -> Tavily 搜索 -> 证据归并
-> 抽取 resolved_facts -> 计算 missing_facts / answerability
-> 可回答则停止；否则继续下一跳，直到达到上限
```

默认 `CHATROBOT_REACT_MAX_RESEARCH_STEPS=4`，用于覆盖常见二跳、三跳和四步事实链，例如“冠军 -> 家乡 -> 所在省份 -> 省会”。超过上限或证据不足时，系统不会编造答案，而是基于 `missing_facts` 说明缺少哪些可靠事实。

事实抽取只信任带来源的搜索结果 `title/content/url`。Tavily 的合成 `answer` 只保留为调试摘要，不作为强证据，也不能单独让 `answerability.can_answer=true`。对于多跳问题，第一跳会聚焦识别目标实体，例如先查“赛事冠军是谁”，再基于已解析实体继续查家乡、省份、省会等属性，避免整句复杂问题诱导搜索摘要混淆年份或人物。

接口返回会包含：

- `research_trace`
- `evidence_items`
- `resolved_facts`
- `missing_facts`
- `answerability`

## 高风险优先

以下情况会优先进入 `high_risk_intervention`：

- 胸口闷、胸口痛、喘不过气、呼吸困难。
- 摔倒、站不起来、失去意识、头晕严重。
- 不想活了、想自杀。
- 心率/呼吸/体温异常或 UniTS 高风险。

高风险路径不会先进入普通记忆检索，也不会先 Tavily 搜索。当前主服务会调用现有通知网关 `send_message()`；如果环境没有真实通知通道，会保留模拟/本地记录，并在返回结果中暴露 `notification_result` 和 `high_risk_notification`。

## 返回字段验证

接口返回新增或稳定暴露：

- `flow_version="final_react"`
- `graph_version="final_react"`
- `final_react_enabled=true`
- `graph_source="cognitive_module.main.ChatGraph"`
- `decision_result`
- `react_trace`
- `memory_used`
- `memory_rounds`
- `tool_used`
- `tool_rounds`
- `tool_type`
- `tool_name`
- `risk_level`
- `high_risk_triggered`
- `latency_breakdown`

`response_generator` 作为最终回复出口会统一执行简体中文规范化：即使 Tavily/MCP 检索资料或 LLM 草稿包含繁体字，接口返回的 `response` 与 `final_response` 也会转换为中文简体。

可以通过 `react_trace` 确认真实执行路径，例如：

```json
[
  {"step": "llm_decision_center", "need_memory": false, "need_tool": true, "next_action": "use_tool"},
  {"step": "tool_router", "tool_type": "tavily_search"},
  {"step": "tavily_search", "status": "failed"},
  {"step": "tool_result_injection", "status": "failed"},
  {"step": "llm_decision_center", "next_action": "respond"},
  {"step": "response_generator", "status": "ok"}
]
```

## 测试

主服务运行时测试：

```bash
python3 -m pytest tests/test_final_react_runtime_flow.py -q
```

该测试直接验证 `cognitive_module.main.chat_graph` 和 FastAPI endpoint，不只测试 `graph.py` 的孤立图。覆盖：

- 主服务使用 final ReACT。
- 普通闲聊不查记忆、不调用工具。
- 记忆问题进入 `memory_retriever -> memory_result_injection -> llm_decision_center`。
- 斯诺克/澳网冠军问题进入 Tavily 分支，不先查记忆。
- 防诈骗故事进入 MCP 内容服务。
- 高风险输入跳过记忆和搜索，进入高风险干预。
- Tavily 失败不崩溃、不编造。
- 记忆失败不崩溃、不编造用户记忆。
- LLM 草稿和 Tavily fact answer 含繁体时，最终接口回复统一为简体中文。

## Mermaid 基准

```mermaid
flowchart TD
    START([用户语音输入 四川方言])
    ASR[ASR 语音转文本]
    NORMALIZE[方言归一化与口语修正]
    EMOTION[情绪识别]
    SENSOR[边缘传感器<br/>心率 / 呼吸 / 体温]
    UNITS[UniTS 异常检测]
    LLM[LLM 决策中枢<br/>统一负责：<br/>意图理解<br/>槽位判断<br/>追问澄清判断<br/>记忆判断<br/>工具判断<br/>风险判断<br/>回复规划]
    COMPLETE{信息是否完整}
    CLARIFY[追问澄清]
    NEED_MEMORY{是否需要记忆检索}
    MEMORY[memory_retriever 记忆检索]
    MEMORY_INJECT[记忆结果回填]
    NEED_TOOL{是否需要外部工具}
    TOOL_ROUTER[tool_router 工具路由]
    TOOL_TYPE{工具类型判断}
    MCP[MCP 内容服务]
    TAVILY[Tavily 联网搜索]
    ACTION[action_executor 执行动作]
    TOOL_INJECT[工具结果回填]
    RISK{是否存在高风险}
    HIGH_RISK[高风险干预<br/>通知家属 / 护理中心]
    RESPONSE[回复生成]
    TTS[TTS 语音合成]
    VOICE[语音输出]
    AVATAR_HTTP[数字人 HTTP 服务]
    AVATAR_OUT[数字人形象输出]
    MEMORY_WRITE[memory_writer 写入记忆]

    START --> ASR --> NORMALIZE --> LLM
    START --> EMOTION --> LLM
    SENSOR --> UNITS --> LLM
    LLM --> COMPLETE
    COMPLETE -- 否 --> CLARIFY
    CLARIFY --> START
    COMPLETE -- 是 --> NEED_MEMORY
    NEED_MEMORY -- 是 --> MEMORY --> MEMORY_INJECT --> LLM
    NEED_MEMORY -- 否 --> NEED_TOOL
    NEED_TOOL -- 是 --> TOOL_ROUTER --> TOOL_TYPE
    TOOL_TYPE -- 内容服务 --> MCP --> TOOL_INJECT --> LLM
    TOOL_TYPE -- 联网搜索 --> TAVILY --> TOOL_INJECT --> LLM
    TOOL_TYPE -- 执行动作 --> ACTION --> TOOL_INJECT --> LLM
    NEED_TOOL -- 否 --> RISK
    RISK -- 是 --> HIGH_RISK --> RESPONSE
    RISK -- 否 --> RESPONSE
    RESPONSE --> TTS
    RESPONSE --> MEMORY_WRITE
    TTS --> VOICE
    TTS --> AVATAR_HTTP --> AVATAR_OUT
```
