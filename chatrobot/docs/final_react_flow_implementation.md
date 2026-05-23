# 最终版 ReACT 流程实现说明

当前最新流程图以仓库根目录 `final_ReACT.png` 为准，旧的 `Langgraph流程图.png` 只作为历史参考。

## 核心变化

旧流程在槽位完整后固定进入 `memory_retriever`，再进入动作和内容服务。这会让普通聊天、实时事实问题、工具问题都无条件查记忆。

最终版 ReACT 流程改为：

1. 语音/文本主链路：ASR -> 方言归一化与口语修正 -> LLM 决策中枢。
2. 感知链路：情绪识别、UniTS 异常检测结果进入 LLM 决策中枢。
3. LLM 决策中枢统一输出结构化决策：意图、槽位、信息完整性、是否追问、是否取记忆、是否用工具、风险等级、回复规划。
4. `memory_retriever` 变成可选能力，只在用户问题依赖个人偏好、过往对话、家属关系、历史健康状态等长期信息时调用。
5. 工具也变成可选能力：`tool_router` 决定走 MCP 内容服务、Tavily 联网搜索或 `action_executor`。
6. 记忆结果和工具结果都会回填到 LLM 决策中枢，再决定是否生成最终回复。
7. 高风险判断优先级最高。胸闷、喘不过气、摔倒、自伤风险、UniTS 高风险等会跳过普通记忆/搜索，进入高风险干预。

## 关键节点

`cognitive_module/graph.py` 的最终 ReACT 主图包含：

- 输入与感知：`asr`、`dialect_normalizer`、`emotion`、`units_anomaly_detection`
- 决策闭环：`llm_decision_center`、`completeness_judge`、`clarification`、`memory_need_judge`、`memory_retriever`、`memory_result_injection`
- 工具闭环：`external_tool_need_judge`、`tool_router`、`tool_type_judge`、`mcp_content_service`、`tavily_search`、`action_executor`、`tool_result_injection`
- 风险与输出：`high_risk_judge`、`high_risk_intervention`、`response_generator`、`tts_synthesize`、`voice_output`、`digital_human_http`、`memory_writer`

主 API 的 `cognitive_module/main.py` 保持前端接口兼容，并补充了 ReACT 字段和日志；其中 `memory_retriever` 已改为按需执行，`tool_router` 支持实时事实、内容服务和高风险跳过工具。

## 工具路由规则

新增 `tools/react_tool_router.py`：

- `tavily_search`：最新/近期事实、体育冠军、比赛结果、政策、新闻、排名、当前状态等。
- `mcp_content`：防诈骗故事、故事/龙门阵、笑话、音乐、健康科普、天气、附近服务等。
- `action_executor`：提醒、播放、通知家属、联系家属等本地动作。
- `none`：普通闲聊、已有上下文足够回答的问题。

Tavily API key 从环境变量 `TAVILY_API_KEY` 读取，不写死。缺失时返回结构化失败结果，最终回复会说明暂时无法获取可靠最新信息。

## 高风险优先级

`llm_decision_center` 和 `high_risk_judge` 都会检查文本与 UniTS 结果。命中高风险时：

- 不进入 Tavily 搜索。
- 不进入普通记忆检索。
- 进入 `high_risk_intervention`。
- 生成本地通知家属/护理中心记录。
- 回复包含安抚、停止活动、坐下或躺下、联系家属/护理中心或 120。

## 日志与调试

返回结果新增兼容字段：

- `react_trace`
- `memory_used`
- `memory_query`
- `memory_result_summary`
- `tool_used`
- `tool_type`
- `tool_name`
- `tool_result_summary`
- `search_used`
- `risk_level`
- `high_risk_triggered`

`react_trace` 能看到 `llm_decision`、`memory_retriever`、`memory_result_injection`、`tool_router`、`tool_result_injection`、`high_risk_intervention`、`response_generator` 等关键步骤。

## 测试

新增测试：

```bash
TTS_ENABLED=0 CHATROBOT_TTS_ENABLED=0 LLM_CLIENT_REAL_HTTP_ENABLED=0 python3 -m pytest tests/test_final_react_flow.py
```

覆盖普通闲聊、记忆检索、斯诺克/澳网冠军实时事实、MCP 防诈骗故事、高风险文本、UniTS 高风险、Tavily key 缺失失败兜底。
