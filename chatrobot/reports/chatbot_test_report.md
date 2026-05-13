# 聊天机器人项目测试报告

## 1. 测试概述

本次测试范围覆盖 `chatrobot` 项目的主 API、LangGraph 构建、节点函数、关键分支、端到端流程、异常输入与外部服务降级。测试以 pytest 自动化为主，对真实 LLM、DashScope、ASR、TTS、MCP、数字人 HTTP、长期记忆向量库等外部依赖使用 stub/mock，避免缺少 API Key、模型服务或硬件时中断测试。

本次新增测试文件：`tests/test_langgraph_flow.py`。可复现命令：

```bash
cd /mnt/data4/wca/chatrobot
PYTHONPATH=. MEMORY_INIT_ASYNC=0 MEM0_WRITE_ASYNC=0 UNITS_MODEL_ENABLED=0 python3 -m pytest -q
```

执行结果：`12 passed in 16.29s`。

## 2. 项目启动情况

项目主入口 `cognitive_module.main:app` 可成功导入，`FastAPI` 应用标题为 `LangGraph ChatRobot`，`/api/chat/text` 等主要路由存在。

启动命令验证：

```bash
PYTHONPATH=. MEMORY_INIT_ASYNC=0 MEM0_WRITE_ASYNC=0 UNITS_MODEL_ENABLED=0 \
python3 -m uvicorn cognitive_module.main:app --host 127.0.0.1 --port 18080
```

结果：uvicorn 显示 `Application startup complete`，说明后端应用可启动。当前沙箱命令之间使用独立网络命名空间，另一个命令无法 curl 到该 uvicorn 进程，因此 HTTP 连通性未作为失败判定。

启动时发现的环境问题：

- `DASHSCOPE_API_KEY` 为空，意图槽位大模型会降级。
- 缺少 `sentence_transformers` 或 Redis 不可用时，长期记忆会自动降级为本地哈希 embedding + 进程内向量库，系统可继续检索和写入。
- 未启动真实 `speech_service`、`llm_service`、`vision_service` 时，LLM/TTS/数字人现在会进入本地 fallback：LLM 返回温和兜底回复，TTS 生成本地占位 WAV，数字人返回结构化 fallback 状态。

## 3. LangGraph 流程检查

LangGraph 能成功构建为 `CompiledStateGraph`。测试确认以下节点存在：

`asr`、`dialect_normalizer`、`emotion`、`intent_slot`、`clarify`、`memory_retriever`、`units`、`action`、`mcp_content`、`llm_decision_hub`、`response_generator`、`high_risk_intervention`、`write_memory`、`tts_synthesize`、`voice_output`、`digital_human_http`。

本次修复了两个流程问题：

- `clarify` 原先会在同一轮回到 `intent_slot`，容易无限追问同一个缺失槽位；已改为 `clarify -> write_memory -> TTS/输出`。
- `mcp_content` 原先在 `action` 前执行，导致新闻/音乐等依赖 `action_plan` 的内容服务分支无法触发；已改为 `memory_retriever -> units -> action -> mcp_content -> llm_decision_hub`。

## 4. 节点可用性测试结果

| 节点名称 | 测试内容 | 结果 | 主要问题 |
|---|---|---|---|
| asr | 文本直通、空音频异常、ASR 服务失败 | 通过 | 服务失败时保留 asr_error，并给用户自然重试提示 |
| dialect_normalizer | 四川方言/口语文本归一化 | 通过 | 依赖词典覆盖度 |
| emotion | emotion_preset 到 emotion | 通过 | 文本输入默认 neutral |
| intent_slot | 意图分类、槽位提取、缺槽标记 | 通过 | 无 DashScope Key 时依赖规则兜底 |
| clarify | 槽位缺失生成追问 | 通过 | 已修复同轮递归问题 |
| memory_retriever | 短期/长期记忆检索字段写入 | 通过 | 缺依赖/Redis 时使用本地 fallback |
| units | 传感器异常检测 | 通过 | 已补充 `respiration_rate`/`temperature` 别名与组合升高风险 |
| action | 普通动作、内容服务动作、高风险动作 | 通过 | 真实动作目前多为占位结果 |
| mcp_content | 天气与 Tavily/MCP 内容服务 | 通过 | MCP 不可用时可 fallback，但需真实服务/API Key |
| llm_decision_hub | prompt 汇聚与 LLM 调用 | 通过 | 服务不可达时使用本地温和兜底回复 |
| response_generator | 天气直答与普通回复生成 | 通过 | 依赖上游草稿/天气数据质量 |
| high_risk_intervention | 高风险干预文本追加、本地告警落盘 | 通过 | 外部短信/电话/webhook 网关待接入 |
| write_memory | 短期记忆追加、长期记忆写入尝试 | 通过 | 生产环境仍建议使用 Redis + BGE |
| tts_synthesize | TTS URL 写入 | 通过 | 真实 TTS 不可用时生成本地占位 WAV |
| voice_output | 音频 URL 或文本回退 | 通过 | 无真实播放设备测试 |
| digital_human_http | 数字人 HTTP 调用结果写入 | 通过 | 真实 vision 服务未启动时返回结构化 fallback |

## 5. 完整流程测试结果

| 测试场景 | 输入 | 预期结果 | 实际结果 | 是否通过 |
|---|---|---|---|---|
| 普通聊天流程 | “今天我想出去走一哈，陪我摆会儿龙门阵。” | 方言归一化、记忆检索、LLM、回复、TTS、语音输出、数字人输出 | mock 环境完整跑通，返回回复、TTS URL、voice_output、digital_human_output | 通过 |
| 槽位完整天气/MCP 流程 | “成都今天天气咋样嘛，我想出去走一哈。” | weather_query + city，内容服务，回复生成，输出链路 | 识别天气意图，调用 MCP 天气 stub，生成成都天气回复 | 通过 |
| 槽位缺失追问流程 | “帮我提醒一下。” | 识别 reminder，缺 task，进入 clarification | 返回“你希望我提醒你做什么事情？”，并进入 TTS/输出链路 | 通过 |
| MCP 内容服务调用流程 | “给我讲讲健康新闻。” | action_executor 规划内容服务，MCP 搜索，LLM 决策 | 修复边顺序后成功触发 `mcp_content_service` | 通过 |
| 高风险/异常检测流程 | “我胸口有点闷，喘不过气。” + `heart_rate=125, respiration_rate=28, temperature=38.5` | 情绪/Units/意图触发高风险干预 | Units 标记组合生命体征升高，风险 high，并追加系统干预 | 通过 |
| 真实无 mock 高风险 smoke | “我胸口有点闷，喘不过气。” + 异常生命体征 | 不因缺服务崩溃 | 返回高风险回复、本地 TTS WAV、数字人 fallback，并写入本地告警队列 | 通过 |

说明：用户给的天气样例“今天天气咋样嘛，我想出去走一哈。”未提供城市，而当前代码把 `weather_query.city` 设为必填槽，因此严格按现有逻辑会进入澄清。测试中另加了“成都…”版本来覆盖槽位完整流程。

## 6. 异常与边界情况测试

- 空音频：`asr_error=empty_audio`，未崩溃。
- ASR 服务失败：保留 `asr_error`，但用户文本改为“暂时没有听清”的自然提示，不暴露技术异常。
- 槽位缺失：进入 clarification，修复后不会在同一轮无限循环。
- MCP 服务不可用：天气分支捕获 `MCPContentClientError` 后 fallback 到直接天气函数，未崩溃。
- Units 非数字输入：安全忽略，风险保持 low。
- LLM 失败：连接错误时跳出重试并返回本地温和兜底回复，避免把接口异常直接说给老人。
- TTS 失败：真实客户端捕获异常并生成 `/audio/fallback-*.wav`，`voice_output` 可继续指向音频 URL。
- 数字人 HTTP 失败：捕获异常并返回结构化 fallback，保留文本、情绪、用户 ID 和音频 URL。
- 长期记忆依赖失败：缺 `sentence_transformers` 或 Redis 不可用时降级到本地哈希 embedding + 进程内向量库，未崩溃。

## 7. 发现的问题

### 高优先级问题

- 真实外部服务未启动或不可达：`llm_service`、`speech_service`、`vision_service` 未在本次环境中提供；目前已用本地 fallback 保证主流程不崩溃，但真实模型/语音/数字人质量仍需服务部署后验证。
- 高风险通知已有本地告警队列落地：`high_risk_intervention` 会写入 `runtime/high_risk_alerts.jsonl`；短信、电话、护理中心 webhook 等外部通知通道仍待接入。

### 中优先级问题

- `DASHSCOPE_API_KEY` 为空时，意图槽位会降级；关键词兜底能覆盖部分场景，但结构化能力有限。
- 天气意图强制要求 city，和“今天天气咋样”这类老人自然说法存在体验冲突；建议结合默认城市、住址记忆或定位信息补全。
- Units 模型检测默认需要足够长的时序数据；仅有单点数据时主要依赖规则，模型能力未充分验证。

### 低优先级问题

- `_route_after_clarify` 已不再被编译图使用，建议后续清理或改名，避免误解。
- ASR、TTS、数字人模块存在重复定义 `_audio_multipart_file` 的小冗余，可后续整理。
- README 内容过少，缺少一键启动、依赖、环境变量和服务拓扑说明。

## 8. 修改建议

- 生产环境仍建议安装并固定长期记忆依赖：`sentence-transformers`、Redis 服务与本地 embedding 模型路径；当前 fallback 适合开发/降级，不替代生产向量检索。
- 为 ASR/MCP 增加本地 mock profile 或 docker-compose smoke profile；ASR 已有自然重试提示，LLM/TTS/数字人已有本地 fallback，可继续扩展为显式离线模式。
- 将默认城市来源标准化：优先用户槽位，其次长期记忆/配置默认城市，再追问。
- 为高风险干预接入真实通知适配器，并增加“通知成功/失败/重试”状态字段。
- 保留本次 pytest 作为 CI smoke 测试；后续再增加 TestClient 层接口测试和少量真实服务集成测试。

## 9. 测试结论

当前项目具备基本可运行性：主入口可导入，uvicorn 可启动，LangGraph 可构建，核心节点均可单独调用，端到端主流程、追问澄清、MCP 内容服务、记忆检索、高风险干预、TTS/语音/数字人输出链路均可跑通。

项目离真实完整生产运行还差 ASR/MCP/外部通知网关等服务部署与集成验证。本次已修复澄清递归、MCP 边顺序、Units 字段别名与组合高风险规则，并补充长期记忆、LLM、TTS、数字人、高风险告警的本地降级能力；新增自动化测试可作为后续回归基础。
