# 聊天机器人系统白盒化梳理报告

生成时间：2026-05-19  
项目路径：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot`

## 0. 结论先行

当前项目是一个 Docker Compose 编排的多服务聊天机器人系统，核心服务包括：

- 前端：`frontend/index.html`，Nginx 静态页面，默认宿主机端口 `8080`。
- 认知后端：`cognitive_module/main.py`，FastAPI + LangGraph，默认端口 `8002`。
- 语音服务：`speech_module/main.py`，ASR + SenseVoice 情绪 + Qwen3 TTS，默认端口 `8001`。
- LLM 服务：`llm_module/llm_server.py`，DashScope / 本地 Qwen2.5 / 智谱后端，默认端口 `8000`。
- 数字人服务：`digital_human_module/vision_server.py`，FlashHead / IDOL / Emotalk 入口，默认端口 `8003`。
- 记忆存储：Redis Stack，默认容器内 `redis:6379`，宿主机端口由 `.env`/启动脚本决定，当前 `.runtime/chatrobot_ports.env` 显示宿主机 Redis 为 `16379`。

最重要的白盒结论：

1. 当前确实使用 LangGraph，但实际运行入口是 `cognitive_module/main.py` 内嵌的 `ChatGraph`，不是独立文件 `cognitive_module/graph.py`。
2. 语音完整链路是“前端录音/VAD 分片 -> cognitive API -> speech ASR/SenseVoice -> LangGraph -> LLM -> TTS PCM/音频事件 -> 前端播放 -> 可选数字人”。
3. 意图识别采用 DashScope 结构化 JSON + 本地规则兜底，固定 intent 集合定义在 `cognitive_module/intent_contract.py`。
4. 长期记忆模块已经接入 Mem0 风格服务 + Redis 向量库，但当前 `.env` 使用 `CHATROBOT_MEMORY_EMBEDDING_MODE=hash`，不是语义 BGE embedding；真实语义检索需要切换为 BGE 并验证 Redis Search。
5. Tavily 搜索已接入认知主链路，且 `intent=chat` 也可能通过 `build_search_decision()` 触发搜索。
6. 高风险通知已有 `mock_provider`/`webhook_provider` 网关和审计日志，但当前 `.env` 是 `NOTIFICATION_PROVIDER=mock_provider`，默认不是真实短信/微信/护理中心闭环。
7. TTS 当前主要走 DashScope Qwen3 TTS API，支持实时 PCM 分片流；本地 Qwen3-TTS 模型目录存在但当前服务代码未直接加载本地 TTS 模型。
8. 数字人当前主路径仍是 FlashHead/SoulX-FlashHead 2D 视频生成；LiveTalking + MuseTalk 1.5 未在当前代码中发现完整接入。IDOL、Emotalk 有接口入口，但更像可选/规划/依赖挂载路径。
9. `.env` 中存在非空 `DASHSCOPE_API_KEY` 与 `TAVILY_API_KEY`，报告已脱敏为 `***REDACTED***`；这属于敏感信息硬编码/落盘风险。

## 一、项目总体结构

| 路径 | 类型 | 作用 | 关键文件 |
|---|---|---|---|
| `frontend/` | 前端 | 单页聊天 UI、录音、VAD 分片、NDJSON 流消费、TTS PCM 播放、数字人展示 | `index.html`, `audio-worklet/pcm-player-processor.js`, `nginx.conf`, `Dockerfile` |
| `cognitive_module/` | 后端核心 | FastAPI API、LangGraph 编排、意图槽位、记忆、MCP/Tavily、TTS/数字人客户端聚合 | `main.py`, `intent_contract.py`, `dialect_normalizer.py`, `frontend_state.py` |
| `speech_module/` | ASR/TTS/情绪服务 | Qwen3-ASR 或 DashScope ASR、SenseVoice small、DashScope Qwen3-TTS、音频 VAD/裁剪 | `main.py`, `asr.py`, `tts.py`, `audio_utils.py`, `emotion.py` |
| `llm_module/` | LLM 服务 | 本地 Qwen2.5、DashScope、智谱 GLM 的统一 `/v1/chat/completions` 接口 | `llm_server.py`, `llm_client.py`, `prompts.py` |
| `memory/` | 记忆模块 | Mem0 风格长期记忆、规则抽取、embedding、Redis 向量库 | `mem0_memory.py`, `memory_manager.py`, `embedding_service.py`, `redis_vector_store.py`, `memory_extractor.py` |
| `tools/` | 工具/MCP/异常检测 | Tavily/天气内容服务、MCP-like stdio 工具、动作计划、高风险占位、UniTS 异常检测 | `content_services.py`, `mcp_client.py`, `mcp_content_server.py`, `action_executor.py`, `units.py` |
| `digital_human_module/` | 数字人后端 | FlashHead 2D、IDOL 3D、Emotalk 音频驱动入口，视频任务队列 | `vision_server.py`, `client.py`, `requirements-flashhead.txt` |
| `models/` | 模型目录 | 本地模型/源码挂载：Qwen3-ASR、Qwen3-TTS、SenseVoice、BGE、UniTS、FlashHead、IDOL、Emotalk | `models/speech/*`, `models/embedding/bge-small-zh-v1.5`, `models/digital_human/*` |
| `record/` | 运行产物 | TTS 音频、数字人输出、上传照片/音色参考 | `tts_audio/`, `digital_human_outputs/`, `digital_human_faces/` |
| `logs/` | 日志 | cognitive/speech/search/memory/timing 等运行日志 | `chat_api.log`, `speech_service.log`, `search_pipeline.log` |
| `runtime/`, `.runtime/` | 运行状态 | 服务状态、天气缓存、实际端口记录 | `runtime/service_status.json`, `.runtime/chatrobot_ports.env` |
| `docs/`, `reports/` | 文档/测试报告 | 历史实现说明、功能报告、当前白盒报告 | `docs/*.md`, `reports/*.md` |
| `legacy_chatrobot_system/` | 历史系统 | 旧版前后端/服务/文档，当前不应视为主链路 | `backend/app.py`, `services/*.py`, `docs/*.md` |
| `scripts/` | 运维脚本 | 构建、启动、停止、检查 Docker 配置 | `start_services.sh`, `stop_services.sh`, `check_docker_config.sh` |

前端目录：`frontend/`。  
后端目录：`cognitive_module/`, `speech_module/`, `llm_module/`, `digital_human_module/`, `memory/`, `tools/`。  
ASR/TTS：`speech_module/`。  
LLM：`llm_module/` + `cognitive_module/main.py` 中 prompt/调用聚合。  
记忆：`memory/` + `cognitive_module/main.py` 的 memory 节点。  
数字人：`digital_human_module/` + `frontend/index.html` 数字人区域。  
MCP/工具：`tools/` + `cognitive_module/main.py` 的 `tool_router` / `mcp_content` / `action` 节点。

主要启动与配置文件：

- `docker-compose.yml`：服务、端口、模型挂载、环境变量。
- `.env` / `.env.example`：API Key、端口、模型路径、开关。
- `start_chatrobot.sh`：自动选端口、写 `.runtime/chatrobot_ports.env`、启动 compose。
- `cognitive_module/config.py` 与 `cognitive_module/main.py` 顶部：认知服务运行配置。
- `speech_module/main.py` 顶部：ASR/TTS/SenseVoice 配置。
- `llm_module/llm_server.py` 顶部：LLM 后端配置。
- `digital_human_module/vision_server.py` 顶部：数字人模型与开关。
- `memory/memory_config.py`：Redis、embedding、向量索引配置。

## 二、系统主链路梳理

### 文本输入主链路

1. 前端 `frontend/index.html` 调用 `POST /api/chat/text/stream`。
2. 认知后端 `cognitive_module/main.py:chat_text_stream()` 调用 `chat_graph.iter_stream_events()`。
3. `ChatGraph.iter_stream_events()` 手动按节点执行，不完全依赖 `_app.invoke()`：`dialect_normalizer -> emotion -> intent_slot -> memory_retriever -> tool_router -> units -> action -> mcp_content -> LLM/TTS/数字人 -> memory_writer -> memory_cleanup`。
4. LLM token 通过 NDJSON `type=token` 返回前端。
5. TTS 通过 `TTSAudioEventStreamer` 发送 `tts_segment_start`、`audio_meta`、`audio_chunk`、`tts_segment_end` 等事件。
6. 前端 `AudioWorklet` 播放 PCM，同时数字人区域接收 `digital_human_*` 事件或最终 `digital_human` 结果。
7. 最后一条 `type=done` 返回完整 state 摘要。

### 语音输入主链路

1. 前端使用 `MediaRecorder` 和浏览器 `AudioContext` 做能量级 VAD，分片调用 `POST /api/chat/audio/chunk`；也保留整段上传 `POST /api/chat/audio/stream`。
2. `cognitive_module/main.py:chat_audio_chunk()` 收到非 final 分片时缓存音频；final 时合并后调用 `run_asr_and_emotion_for_audio()`。
3. `speech_module/asr.py` 并行调用：
   - `/asr/transcribe`：`speech_module/main.py`。
   - `/emotion/sensevoice`：`speech_module/main.py`。
4. ASR final 文本进入 `normalize_asr_text()`，再进入 LangGraph 文本主链。
5. 前端先收到 `type=transcript` 显示用户文本，再收 LLM/TTS/数字人事件。

### 当前代码与理想流程对照

```text
用户语音输入
-> 前端 MediaRecorder/VAD 分片
-> cognitive /api/chat/audio/chunk 或 /api/chat/audio/stream
-> speech_service /asr/transcribe
-> speech_service /emotion/sensevoice
-> 方言归一化 normalize_asr_text + normalize_sichuan_text
-> intent_slot
-> memory_retriever
-> tool_router
-> units
-> action
-> mcp_content/Tavily
-> LLM 决策/回复
-> TTS PCM/音频 URL
-> 数字人 FlashHead 2D 可选驱动
-> 前端展示/播放
-> memory_writer/memory_cleanup
```

注意：`cognitive_module/graph.py` 中有一个更“显式”的 ASR -> TTS -> digital_human LangGraph 节点版本，但当前 FastAPI 启动的是 `cognitive_module/main.py` 内部的 `ChatGraph`。所以报告以 `main.py` 为运行真相，`graph.py` 只作为拆分版/备用实现参考。

## 三、LangGraph 节点白盒化说明

### State 类型

实际运行的 `ChatState` 在 `cognitive_module/main.py` 约 `class ChatState(TypedDict)` 定义，核心字段包括：

| 字段名 | 类型 | 产生位置 | 消费位置 | 作用 |
|---|---|---|---|---|
| `session_id` | `str` | API 入口 / `_init_run_state()` | 全链路 | 会话与单用户记忆 ID |
| `user_text` | `str` | 前端文本或 ASR | normalizer、intent、LLM | 当前用户输入 |
| `raw_text` | `str` | `_init_run_state()` | intent debug | 原始输入 |
| `normalized_text` | `str` | `_dialect_normalizer_node()` | intent、LLM、搜索 | 方言/ASR 归一化文本 |
| `emotion_preset` | `str` | SenseVoice ASR 并行结果 | `_emotion_node()` | 语音情绪粗分类 |
| `emotion` | `str` | `_emotion_node()` | prompt、TTS | 回复风格与音色情绪 |
| `intent` | `str` | `_intent_slot_node()` | tool/action/mcp/memory | 固定 intent |
| `slots` | `Dict` | `_intent_slot_node()` | clarification、tool、prompt | 槽位 |
| `missing_slots` | `List[str]` | `_intent_slot_node()` | `_route_after_slot()` | 是否追问 |
| `need_clarification` | `bool` | `_intent_slot_node()` | route/stream | 追问分支 |
| `memory_retrieved` | `Dict` | `_memory_retriever_node()` | `_build_prompt()` | 长短期记忆命中 |
| `tool_router_decision` | `Dict` | `_tool_router_node()` | `_mcp_content_node()` | 搜索/工具决策 |
| `need_external_search` | `bool` | `_tool_router_node()` | 前端状态/MCP | 是否需要 Tavily |
| `mcp_context` | `str` | `_mcp_content_node()` | `_build_prompt()` | 检索参考文本 |
| `mcp_result` | `Dict` | `_mcp_content_node()` | 前端 debug / prompt | 结构化搜索结果 |
| `units` | `Dict` | API payload | `_units_node()` | 外部生理信号 |
| `units_result` | `Dict` | `_units_node()` | prompt/action | 异常检测结果 |
| `risk_level` | `str` | `_units_node()` | `_route_high_risk()`/action | 风险等级 |
| `action_plan` | `Dict` | `_action_node()` | prompt/high risk | 动作计划 |
| `action_result` | `Any` | `_action_node()` | prompt | 动作结果/通知结果 |
| `notification_result` | `Dict` | `_send_high_risk_notification()` | API/前端 | 通知网关结果 |
| `response_draft` | `str` | LLM | response_generator | 草稿 |
| `response` | `str` | LLM/clarify/high risk | TTS/前端/memory | 最终文本 |
| `tts_segments` | `List[str]` | TTS streamer 或 run 后处理 | 前端/debug | TTS 分句 |
| `tts_audio_url(s)` | `str/List` | TTS 服务 | 前端/数字人 | 生成音频 |
| `digital_human` | `Dict` | `_generate_digital_human()` | 前端 | 数字人结果 |
| `digital_human_video_url` | `str` | 数字人服务 | 前端 | 视频 URL |
| `node_timings` | `List[Dict]` | `_node_timed()` | API/前端 | 节点耗时 |

### 实际 LangGraph 节点表

`cognitive_module/main.py:_build_graph()` 编译的 LangGraph 节点如下：

| 节点名称 | 对应函数/类 | 所在文件 | 输入字段 | 输出字段 | 主要职责 | 下一跳逻辑 |
|---|---|---|---|---|---|---|
| `dialect_normalizer` | `_dialect_normalizer_node` | `cognitive_module/main.py` | `user_text` | `normalized_text`, `user_text` | 四川方言/ASR 文本规整 | 固定到 `emotion` |
| `emotion` | `_emotion_node` | `cognitive_module/main.py` | `emotion_preset`, `user_text` | `emotion` | SenseVoice 预设或文本规则情绪 | 固定到 `intent_slot` |
| `intent_slot` | `_intent_slot_node` | `cognitive_module/main.py` | `user_text`, `pending_clarification`, `dialog_context` | `intent`, `slots`, `missing_slots`, `route`, `terminal_response` | DashScope 结构化意图槽位 + 规则兜底 + 澄清管理 | 条件：`clarify` / `memory_retriever` / `END` |
| `clarify` | `_clarify_node` | `cognitive_module/main.py` | `clarification_question` | `response`, `pending_clarification` | 生成追问 | 条件：实际 `_route_after_clarify()` 可 `END` 或 `memory_retriever` |
| `memory_retriever` | `_memory_retriever_node` | `cognitive_module/main.py` | `session_id`, `user_text` | `memory_retrieved`, `memory_context` | 检索 Redis/Mem0 + 短期记忆 | 固定到 `tool_router` |
| `tool_router` | `_tool_router_node` | `cognitive_module/main.py` | `intent`, `slots`, `user_text`, `normalized_text` | `tool_router_decision`, `need_external_search` | 判断是否搜索/工具 | 固定到 `units` |
| `units` | `_units_node` | `cognitive_module/main.py` / `tools/units.py` | `units` | `units_result`, `risk_level`, `sensor_risk_context` | 生理信号规则/UniTS fallback 异常检测 | 固定到 `action` |
| `action` | `_action_node` | `cognitive_module/main.py` / `tools/action_executor.py` | `intent`, `risk_level`, `units_alerts` | `action_plan`, `action_result`, `notification_result` | 动作计划、高风险通知触发 | 固定到 `mcp_content` |
| `mcp_content` | `_mcp_content_node` | `cognitive_module/main.py` | `tool_router_decision`, `intent`, `slots` | `mcp_request`, `mcp_result`, `mcp_context`, `search_context` | Tavily/天气搜索并注入上下文 | 固定到 `llm_decision_hub` |
| `llm_decision_hub` | `_llm_decision_hub_node` | `cognitive_module/main.py` | 记忆/情绪/Units/Action/MCP | `response`, `decision_result` | 构建 prompt 调 LLM | 条件：`high_risk_intervention` / `response_generator` |
| `response_generator` | `_response_generator_node` | `cognitive_module/main.py` | `response_draft`, `response` | `response` | 当前基本是后处理占位 | 到 `memory_writer` |
| `high_risk_intervention` | `_high_risk_node` | `cognitive_module/main.py` | `risk_level`, `action_result` | `high_risk_notification`, `response` | 高风险干预文案/通知 | 到 `memory_writer` |
| `memory_writer` | `_memory_writer_node` | `cognitive_module/main.py` | `response`, `should_write_memory`, `memory_candidates` | `memory_written`, 短期记忆/长期写入 | 对话后写短期和候选长期记忆 | 到 `memory_cleanup` |
| `memory_cleanup` | `_memory_cleanup_node` | `cognitive_module/main.py` | `session_id` | `memory_cleanup` | 保守清理低价值/冲突记忆 | `END` |

异常处理：

- 意图 LLM HTTP/JSON 失败：`intent_contract.py:DashScopeStructuredIntentSlots` 回退本地规则。
- Tavily Key 缺失或 HTTP 失败：`tavily_search()` 返回 `ok=False` 和错误文本，prompt 要求不要编造。
- Redis/embedding 失败：Mem0 初始化会降级/失败，`memory_health()` 暴露状态。
- ASR 无语音：`vad_no_speech` 分支返回提示，不进入完整聊天或进入错误提示。
- 数字人服务失败：返回 disabled/error/unavailable，不应阻断聊天主回复。

## 四、核心模块逐项分析

### 1. ASR 语音识别模块

| 项 | 当前实现 |
|---|---|
| 模块职责 | 上传音频转文本，支持 final/chunk 表单字段和 VAD 验证 |
| 代码文件 | `speech_module/main.py`, `speech_module/asr.py`, `speech_module/audio_utils.py`, `cognitive_module/main.py` |
| 当前模型 | 支持本地 `Qwen3-ASR-0.6B`，也支持 DashScope `qwen3-asr-flash` |
| 当前 `.env` | `ASR_BACKEND=dashscope`，所以本地 Qwen3-ASR 加载会跳过，走 DashScope API |
| 本地路径 | `models/speech/Qwen3-ASR-0.6B` 存在；容器路径 `/app/models/Qwen3-ASR-0.6B` |
| 接口 | `POST /asr/transcribe` |
| 是否流式 | 后端 ASR 本身是每个 chunk HTTP 转写，不是真正模型流式；前端通过 VAD 分片形成“准流式” |
| partial/final | `audio/chunk` 非 final 缓存音频，final 合并后识别；返回 `partial_transcript`/`transcript` 事件 |
| 音频合并 | `collect_audio_chunk_bytes()` 累积 bytes，final 时 `b''.join(parts)` |
| 重复文本合并 | `merge_incremental_transcript()` 有简单尾部去重，但当前 final 合并音频后才进入主链 |
| 风险 | `ASR_BACKEND` 在 `.env.example` 默认 local，但当前 `.env` 是 dashscope；答辩时需说明实际运行配置 |

### 2. 方言归一化 / 口语修正模块

| 项 | 当前实现 |
|---|---|
| 模块职责 | 去 ASR 特殊标记、压缩空白/重复标点、四川词典替换 |
| 代码文件 | `cognitive_module/dialect_normalizer.py`, `speech_module/audio_utils.py`, `cognitive_module/data/sichuan_lexicon.json` |
| 方法 | 规则 + 词典，不是 LLM |
| 调用位置 | 文本流和音频 final 进入 LangGraph 后都会跑 `dialect_normalizer`；音频 ASR 后也会先 `normalize_asr_text()` |
| 输出 | `normalized_text`，并覆盖 `user_text` |
| 问题 | 能覆盖常见词替换，但不是完整方言语义归一化；复杂四川口语仍可能误判 |

### 3. 意图识别与槽位提取模块

| 项 | 当前实现 |
|---|---|
| 固定 intent 集合 | `greeting`, `weather_query`, `reminder_create`, `health_emergency`, `health_consult`, `content_request`, `self_disclosure`, `preference_share`, `health_state_share`, `emotion_share`, `memory_candidate`, `memory_update`, `memory_query`, `cancel`, `chat` |
| 代码文件 | `cognitive_module/intent_contract.py`, `cognitive_module/main.py` |
| Prompt | `build_intent_system_prompt()` 中要求只输出严格 JSON |
| 调用模型 | DashScope OpenAI 兼容接口，默认 `INTENT_LLM_MODEL=qwen3-30b-a3b` |
| 输出格式 | `IntentDetectionResult`，包含 `intent`, `confidence`, `slots`, `missing_slots`, `utterance_type`, `should_write_memory`, `should_execute_action` 等 |
| JSON 失败 | `_json_object_from_llm_text()` 失败后回退 `_classify_rule_result()`，并标记 `llm_json_parse_failed` |
| `intent=chat` 是否能调用工具 | 能。`build_search_decision('chat', ...)` 会按显式搜索、新闻、动态事实等触发 Tavily |
| 直接回复风险 | `terminal_response`、`memory_update`、澄清分支可能不经过完整 LLM 决策，属于有意的短路 |
| 问题 | 规则兜底较多，过度敏感/误判风险仍存在；健康、记忆、普通聊天边界需要更多真实对话评测 |

### 4. 记忆模块

| 项 | 当前实现 |
|---|---|
| 是否接入 Mem0 | 是，项目自实现 `Mem0MemoryService`，并有 `memory_manager.py` 兼容门面 |
| 是否使用 Redis | 是，`RedisVectorStore` 使用 Redis Stack Search/Vector |
| embedding 模型 | 配置路径为 `models/embedding/bge-small-zh-v1.5`，容器默认 `/models/embedding/bge-small-zh-v1.5` |
| 当前实际模式 | `.env` 设置 `CHATROBOT_MEMORY_EMBEDDING_MODE=hash`，`memory/embedding.py` 默认 hash fallback；`memory/embedding_service.py` 支持 local/dashscope/hash |
| 短期记忆 | `ChatGraph._session_memory[session_id]`，最近 20 条用户/助手文本 |
| 长期记忆 | `memory_writer` 调 `self._mem0.write_memory()`，规则抽取稳定事实后写 Redis |
| 检索时机 | `memory_retriever` 节点在工具和 LLM 前执行 |
| 写入时机 | 回复生成后 `memory_writer`，只有 `should_write_memory`/候选记忆时写长期；短期则本轮对话会追加 |
| memory intent 影响 | `memory_update`/`memory_candidate` 会提高写入意图；`memory_query` 查询记忆且禁止本轮写入 |
| 跨会话保存 | Redis 可跨容器重启保存；但 `SINGLE_USER_MODE=true` 时会统一到 `PRIMARY_USER_ID=wangca` |
| 是否进入最终回复 | 是，`_build_prompt()` 将 `memory_retrieved` 拼成 `记忆检索 (E)` |
| 问题 | 当前 hash embedding 不是语义向量；需要切 BGE 并验证 Redis Search 命中质量 |

### 5. LLM 决策中枢 / 回复生成模块

| 项 | 当前实现 |
|---|---|
| 主 LLM | `llm_module/llm_server.py`，当前 `.env` 为 `LLM_BACKEND=dashscope`, `DASHSCOPE_LLM_MODEL=qwen2.5-32b-instruct` |
| 代码文件 | `cognitive_module/main.py`, `llm_module/llm_server.py`, `llm_module/llm_client.py` |
| Prompt 构造 | `_build_prompt()` 汇总 normalized_text、intent、slots、memory、emotion、Units、tool_router、MCP、action_result |
| 是否最终决策 | 大部分普通回复由 LLM 生成；天气直接答案、记忆查询、澄清、memory_update 等有短路 |
| ReACT 能力 | 没有真正 ReACT 循环；工具选择在 LLM 前由规则/路由器决定 |
| 回复长度 | `LLM_RESPONSE_MAX_CHARS`, `LLM_RESPONSE_MAX_SENTENCES`, `get_response_length_instruction()` 控制 |
| 老人陪伴适配 | Prompt 明确“耐心、共情、四川方言用户、短句、TTS 可播报”；但还缺真实老人场景评测 |
| 问题 | LLM 不是自主选择工具；多模态结果融合是 prompt 拼接，不是结构化决策器 |

### 6. 工具调用 / MCP / Tavily 搜索模块

| 项 | 当前实现 |
|---|---|
| Tavily 是否接入 | 是，`cognitive_module/main.py:tavily_search()` 直接 HTTP 调 Tavily；`tools/content_services.py` 也有 wrapper |
| 当前用途 | 天气、新闻、动态事实、显式搜索、健康科普、部分内容请求 |
| MCP 内容服务 | `tools/mcp_content_server.py` 是 JSON-lines MCP-like stdio 服务；运行主链实际主要直接调用 `tavily_search()` |
| 支持工具 | `content.weather`, `content.news`, `content.music`, `content.story`, `content.relaxing`, `content.search` |
| `SUPPORTED_CONTENT_TYPES` | 当前未发现名为 `SUPPORTED_CONTENT_TYPES` 的集中常量；content_type 逻辑散落在 `intent_contract.py`, `main.py`, `tools/content_services.py` |
| weather/news/music/story/joke/health_knowledge 等 | weather/news/music/story/relaxing 有明确逻辑；joke 仅 query 构造；health 走搜索 query；anti_fraud/calendar/air_quality/life_advice/family_message/nearby_service 未发现完整服务实现 |
| `intent=chat` 是否搜索 | 可能。`build_search_decision()` 会按最新、新闻、动态事实、显式“查一下”等判断 |
| 工具结果如何给 LLM | `mcp_context` / `search_context` 注入 `_build_prompt()` |
| 脱节风险 | 如果 Tavily Key 缺失，`mcp_context` 是错误提示，LLM 需遵守 prompt 不编造；仍需测试 |

### 7. 情绪识别模块

| 项 | 当前实现 |
|---|---|
| 模型 | SenseVoice small，本地路径 `/app/models/SenseVoiceSmall`，宿主机 `models/speech/SenseVoiceSmall` 存在 |
| 输入 | 语音文件；文本输入走规则情绪兜底 |
| 输出 | `emotion_raw`, `emotion_coarse`，粗粒度 `neutral/negative/positive/curious` |
| 是否进入 LLM | 是，`emotion` 进入 `_build_prompt()` |
| 是否影响回复风格 | 是，`_emotion_support_instructions()` 生成风格约束 |
| 问题 | SenseVoice 只在音频场景真实调用；文本情绪是词典规则；情绪不会改变 LangGraph 路由 |

### 8. 生理信号异常检测模块

| 项 | 当前实现 |
|---|---|
| 模型 | `tools/units.py` 支持 UniTS 权重；默认路径 `models/units/units_finetune_few_shot_anomaly_detection.pth` |
| 当前模型状态 | 项目有 `models/UniTS` 源码目录，但未发现默认 `.pth` 路径存在；会走 statistical_fallback |
| 输入 | `heart_rate`, `respiration`, `body_temp` 及别名，支持 `series/samples/window` |
| 真实传感器接口 | API 有 `POST /api/sensors/units/ingest`，但未发现真实硬件采集驱动 |
| 异常等级 | 规则检测 + 可选 UniTS/统计 fallback 融合为 `risk_level` |
| 是否进入 LLM | 是，`sensor_risk_context` 注入 prompt |
| 是否通知 | 高风险可通过 `action`/`high_risk` 触发通知网关 |
| 问题 | 目前更像模拟/外部输入接口，缺真实传感器闭环和模型权重验证 |

### 9. 高风险干预 / 通知闭环模块

| 项 | 当前实现 |
|---|---|
| 触发条件 | emergency intent、严重关键词、Units high/critical/emergency、严重 alerts |
| 代码文件 | `tools/action_executor.py`, `cognitive_module/main.py`, `cognitive_module/notification/gateway.py` |
| 通知方式 | `mock_provider` 或 `webhook_provider` |
| 当前 `.env` | `NOTIFICATION_PROVIDER=mock_provider`，默认不会真实发短信/微信 |
| 状态记录 | `notification_events.jsonl` 审计日志；高风险本地日志 |
| 成功/失败 | `NotificationResult` 记录 `ok/status/message_id/error/provider/audit_path` |
| 是否真实闭环 | 默认不是；配置 webhook 后才可能真实 HTTP 通知，仍缺 ACK/确认/升级的业务闭环实现 |
| 风险 | LLM 文本可能说“已通知”，但若是 mock 只是本地审计，答辩要讲清楚 |

### 10. TTS 语音合成模块

| 项 | 当前实现 |
|---|---|
| 当前是否使用 Qwen3 TTS | 是，主要通过 DashScope Qwen3 TTS API |
| 本地/云端 | 当前服务代码走 DashScope；本地 Qwen3-TTS 目录存在但未发现主服务直接加载本地 TTS 模型 |
| 接口 | `/tts/synthesize_stream`, `/tts/synthesize`, `/tts/synthesize_pcm`, `/tts/clone*`, `/tts/voice_profile/prepare` |
| 是否支持流式 | 支持 DashScope realtime WebSocket -> PCM NDJSON 事件 |
| 合成粒度 | 文本流式时按 `TextSegmentQueue`/分句策略推给 TTS；非流式 `run()` 后处理也会合成 |
| 分句逻辑 | `cognitive_module/main.py` 的 TTS policy、`TextSegmentQueue`、`TTSAudioEventStreamer`；拆分版 `graph.py` 有 `_split_tts_segments()` |
| 音频 chunk 推前端 | `audio_meta` + `audio_chunk(pcm_b64)`，前端 AudioWorklet 播放 |
| 音色克隆 | 有上传参考音频、voice profile、DashScope clone 接口 |
| 主要耗时 | ASR、LLM 首 token、TTS 首音频、数字人视频生成；均记录在 `node_timings`/`stream_metrics` |

### 11. 2D/3D 数字人模块

| 项 | 当前实现 |
|---|---|
| 当前 2D | FlashHead / SoulX-FlashHead |
| LiveTalking + MuseTalk 1.5 | 当前代码未发现完整接入 |
| 离线/实时 | FlashHead 是任务式视频生成；前端支持分段播放，称“实时驱动”，但本质仍是视频片段生成 |
| 输入 | 文本、emotion、TTS `audio_url/audio_urls`、可选人脸照片 |
| 是否用 TTS 音频 | 是，FlashHead 路径会解析 audio_url/audio_path |
| 是否返回帧流 | 未发现逐帧实时流；返回视频 URL 或 task/poll_url |
| 前端连接 | `digital_human_*` NDJSON 事件、`/api/digital-human/face/upload`、`video` 播放 |
| 3D | IDOL、Emotalk 有接口，但依赖入口/模型挂载；属于可选/未完全验证 |

### 12. 前端交互模块

| 项 | 当前实现 |
|---|---|
| 框架 | 原生 HTML/CSS/JS，无 React/Vue |
| 录音 | `MediaRecorder` + `AudioContext` 能量检测 VAD |
| 文本发送 | `fetch('/api/chat/text/stream')` |
| 语音发送 | `fetch('/api/chat/audio/stream')` 或 `/api/chat/audio/chunk` |
| 文本流 | NDJSON `token` 增量渲染 |
| 音频流 | `audio_chunk` 由 AudioWorklet 播放 PCM |
| 数字人 | `digital_human_segment`/`digital_human_done`/最终结果驱动 video |
| 中断 | 有 `AbortController.abort()` 和重置播放状态 |
| ASR 中间结果 | 支持 `partial_transcript` 状态卡，但当前 final 合并路径更主要 |
| 机器人状态 | 右侧 debug panel 展示 ASR、intent、slots、memory、MCP、emotion、anomaly、TTS、playback、digitalHuman |

## 五、接口与端口清单

| 服务 | 端口 | 启动方式 | 主要接口 | 调用方 | 被调用方 |
|---|---|---|---|---|---|
| `frontend` | `8080` | Docker Nginx | `/`, `/memory.html`, 静态资源 | 用户浏览器 | `cognitive_service` |
| `cognitive_service` | `8002` | `uvicorn cognitive_module.main:app` | `/api/chat/text`, `/api/chat/text/stream`, `/api/chat/audio`, `/api/chat/audio/stream`, `/api/chat/audio/chunk`, `/api/graph/*`, `/api/memory/*`, `/api/sensors/units/ingest`, `/api/notifications/test`, `/api/tts/voice/*`, `/api/digital-human/face/*` | 前端 | speech/llm/vision/Redis/Tavily |
| `speech_service` | `8001` | `speech_module/main.py` FastAPI | `/health`, `/asr/transcribe`, `/emotion/sensevoice`, `/tts/synthesize_stream`, `/tts/synthesize`, `/tts/synthesize_pcm`, `/tts/clone*` | cognitive | DashScope、本地 ASR/SenseVoice |
| `llm_service` | `8000` | `llm_module/llm_server.py` FastAPI | `/health`, `/v1/chat/completions`, `/v1/chat/completions/stream` | cognitive | DashScope/本地 Qwen/智谱 |
| `vision_service` | `8003` | `digital_human_module/vision_server.py` FastAPI | `/health`, `/vision/generate`, `/vision/tasks/{id}`, `/vision/clone2d`, `/vision/clone3d`, `/vision/drive3d` | cognitive | FlashHead/IDOL/Emotalk |
| `redis` | 容器 `6379`，当前宿主机 `16379` | `redis/redis-stack-server` | Redis Stack Search/Vector | memory | 数据卷 |
| Tavily | 外部 HTTPS | 直接 HTTP | `https://api.tavily.com/search` | cognitive/tools | Tavily |
| DashScope | 外部 HTTPS/WSS | 直接 HTTP/SDK | chat completions、ASR、TTS generation/realtime/clone | speech/llm/intent/memory embedding | DashScope |

## 六、配置项与环境变量清单

| 配置项 | 所在文件 | 默认值/示例 | 作用 | 是否敏感 |
|---|---|---|---|---|
| `DASHSCOPE_API_KEY` | `.env`, `docker-compose.yml`, 多模块 | `***REDACTED***` | DashScope LLM/ASR/TTS/intent/embedding | 是 |
| `TAVILY_API_KEY` | `.env`, `docker-compose.yml`, `main.py` | `***REDACTED***` | Tavily 搜索 | 是 |
| `NOTIFICATION_WEBHOOK_URL` | `.env`, notification gateway | `***REDACTED***` 或空 | 真实 webhook 通知 | 是 |
| `LLM_BACKEND` | `.env`, `llm_server.py` | `dashscope` | LLM 后端 | 否 |
| `DASHSCOPE_LLM_MODEL` | `.env`, `llm_server.py` | `qwen2.5-32b-instruct` | 主回复模型 | 否 |
| `INTENT_LLM_MODEL` / `DASHSCOPE_INTENT_MODEL` | `intent_contract.py`, `.env` | `qwen3-30b-a3b` | 意图槽位模型 | 否 |
| `ASR_BACKEND` | `.env`, `speech_module/main.py` | 当前 `dashscope`，示例 `local` | ASR 后端 | 否 |
| `ASR_MODEL_PATH` | `.env`, compose | `/app/models/Qwen3-ASR-0.6B` | 本地 ASR 模型路径 | 否 |
| `SENSEVOICE_MODEL_PATH` | `.env`, compose | `/app/models/SenseVoiceSmall` | 情绪模型路径 | 否 |
| `DASHSCOPE_TTS_MODEL` | compose/speech | `qwen3-tts-instruct-flash` | TTS 非流式模型 | 否 |
| `DASHSCOPE_TTS_REALTIME_MODEL` | compose/speech | `qwen3-tts-instruct-flash-realtime` | TTS 实时模型 | 否 |
| `VOICE_CLONE_ENABLED` | `.env`, compose | `1` | 音色克隆开关 | 否 |
| `REDIS_URL` | `.env`, compose, memory | `redis://redis:6379` | 记忆 Redis | 可能 |
| `CHATROBOT_MEMORY_EMBEDDING_MODE` | `.env`, `memory/embedding.py` | 当前 `hash` | embedding 模式 | 否 |
| `MEMORY_EMBEDDING_MODEL_PATH` / `EMBEDDING_MODEL_PATH` | `.env`, memory | `/models/embedding/bge-small-zh-v1.5` | BGE 模型路径 | 否 |
| `MEMORY_INDEX_NAME` | compose/memory | `chatrobot_memories` | Redis 向量索引 | 否 |
| `MCP_CONTENT_SEARCH_ENABLED` | `.env`, main | `1` | MCP/Tavily 搜索开关 | 否 |
| `DIGITAL_HUMAN_ENABLED` | `.env`, vision | 当前 `1` | vision 服务是否执行模型 | 否 |
| `DIGITAL_HUMAN_CLIENT_ENABLED` | `.env`, cognitive | 当前 `1` | cognitive 是否调用 vision | 否 |
| `DIGITAL_HUMAN_MODE` | `.env`, compose | `flashhead_2d` | 数字人模式 | 否 |
| `SOULX_MODEL_PATH`, `FLASHHEAD_ROOT` | `.env`, compose | `/models/digital_human/...` | FlashHead 路径 | 否 |
| `IDOL_ROOT`, `EMOTALK_ROOT` | `.env`, compose | `/models/digital_human/IDOL`, `/models/digital_human/Emotalk` | 3D 数字人路径 | 否 |
| `NOTIFICATION_PROVIDER` | `.env`, gateway | 当前 `mock_provider` | 通知 provider | 否 |
| `FRONTEND_PORT`, `COGNITIVE_PORT`, `SPEECH_PORT`, `LLM_PORT`, `VISION_PORT`, `REDIS_PORT` | `.env`, `.runtime/chatrobot_ports.env`, compose | `8080/8002/8001/8000/8003/16379` | 宿主机端口 | 否 |

敏感信息说明：扫描发现 `.env` 中 `DASHSCOPE_API_KEY` 与 `TAVILY_API_KEY` 为非空，报告已脱敏。建议不要提交 `.env`，并改为本机/服务器密钥管理。

## 七、一次完整对话 Trace 示例

示例输入：“我昨天晚上没睡好，今天头有点晕。”

| 阶段 | 可能结果 | 当前实现依据 |
|---|---|---|
| 1. ASR 输出 | `我昨天晚上没睡好，今天头有点晕。` | 语音走 `/asr/transcribe`；文本输入跳过 ASR |
| 2. 文本归一化 | 大概率不变；如有四川词会替换 | `normalize_asr_text()` + `normalize_sichuan_text()` |
| 3. 意图识别 | 可能为 `health_state_share` 或 `health_consult`，槽位含 `symptom=头晕`、睡眠相关信息 | `intent_contract.py` 固定 schema 与健康关键词 |
| 4. 健康状态识别 | 文本本身会进入 health intent/slots；不是独立医疗诊断模型 | 当前未发现独立健康 NLP 模型 |
| 5. 记忆写入 | 可能作为 `health_state_share` / `memory_candidate` 候选，但是否写入由 `MemoryExtractor` 判断稳定性 | 临时“昨天没睡好”可能不适合长期保存 |
| 6. 记忆检索 | 用当前 query 检索 Redis 长期记忆 + 短期窗口 | `memory_retriever` |
| 7. 异常检测 | 如果请求 payload 没有 `units`，则仅返回空/低风险；不会凭文本构造生理数据 | `tools/units.py` 只处理传入 heart_rate/respiration/body_temp |
| 8. LLM 输入 | 包含 normalized_text、intent、slots、memory、emotion、Units、tool_router、MCP、action_result | `_build_prompt()` |
| 9. 是否搜索 | 该句不是显式搜索，通常不触发 Tavily；若意图为健康咨询且带“查一下/最新/科普”等才搜索 | `build_search_decision()` |
| 10. 最终回复 | 温和关怀，建议休息、补水、观察；若持续/加重或胸痛呼吸困难则就医 | LLM prompt 要求健康问题不做确定诊断 |
| 11. TTS 切分 | 按短句/标点分段推 PCM；可先 quick ack 再播主回复 | `TTSAudioEventStreamer` |
| 12. 前端播放 | AudioWorklet 播放 `audio_chunk`；聊天气泡流式显示 | `frontend/index.html` |
| 13. 数字人 | 若启用并上传/默认图可生成 FlashHead 视频片段；不是逐帧实时 | `digital_human_module/vision_server.py` |

未实现/未发现：没有发现“仅凭这句话自动调用真实医生/护理中心”的完整闭环；没有发现 LiveTalking + MuseTalk 1.5 实时口型链路。

## 八、当前系统与理想流程图差异

| 流程图设计 | 当前代码实现 | 差异 | 影响 | 建议 |
|---|---|---|---|---|
| LangGraph 全节点统一编排 ASR->TTS->数字人 | 实际 `main.py` LangGraph 从 `dialect_normalizer` 开始；ASR/TTS/数字人很多在 API/stream 手写流程里 | 图与真实执行不完全一致 | 讲解时容易被问“节点是否都在图内” | 文档明确“图内核心认知，图外流式 I/O” |
| 一个 LLM 决策中枢统一决定是否调用工具 | 工具路由在 LLM 前由规则决定 | 非 ReACT | 灵活性受限 | 中期改为 LLM tool calling/ReACT |
| `intent=chat` 不搜索 | 当前可搜索 | 已优化 | 对动态事实更好 | 保留并补测试 |
| 记忆长期语义保存 | 有 Redis，但当前 hash embedding | 语义检索质量不足 | 记忆命中不稳定 | 启用 BGE 并验证 |
| 情绪识别真实接入 | 音频接 SenseVoice；文本规则 | 半接入 | 文本情绪较粗 | 增加文本情绪模型或更好规则 |
| UniTS 模型真实异常检测 | 没发现默认权重；统计 fallback | 模型未验证 | 答辩风险 | 明确 fallback，补权重/测试 |
| 高风险通知闭环 | 默认 mock_provider，本地审计 | 不是真实闭环 | 安全承诺风险 | 配 webhook + ACK/升级 |
| TTS 真正流式 | DashScope realtime PCM 支持；非流式也存在 | 基本接入 | 依赖云端 SDK/网络 | 做延迟压测 |
| 数字人真正实时 | FlashHead 视频片段/任务 | 不是帧级实时 | 延迟较大 | 评估 LiveTalking/MuseTalk |
| LiveTalking + MuseTalk 1.5 | 未发现完整代码 | 未实现 | 不能声称已切换 | 作为路线图 |

## 九、当前主要风险与问题清单

| 优先级 | 问题描述 | 代码依据 | 影响 | 建议修复方向 |
|---|---|---|---|---|
| 高 | `.env` 存在非空 API Key | `.env` | 泄露风险 | `.env` 加入不提交策略，使用密钥管理 |
| 高 | 实际运行图与 `cognitive_module/graph.py` 拆分版并存 | `main.py` 和 `graph.py` 都有 ChatGraph | 维护/答辩混淆 | 明确唯一入口，后续删除或同步备用实现 |
| 高 | 高风险通知默认 mock，不是真实闭环 | `NOTIFICATION_PROVIDER=mock_provider` | 安全承诺风险 | 配置 webhook，并实现 ACK/失败升级 |
| 高 | 记忆当前 hash embedding，不是 BGE 语义检索 | `.env`, `memory/embedding.py` | 长期记忆命中质量差 | 切 `CHATROBOT_MEMORY_EMBEDDING_MODE=bge` 并验证 |
| 中 | UniTS 权重路径未发现，实际可能 statistical fallback | `tools/units.py` | 异常检测展示说服力不足 | 准备模型权重或明确规则 fallback |
| 中 | 数字人 FlashHead 不是低延迟实时流 | `vision_server.py` | 对话实时性差 | 分段策略优化或接 LiveTalking/MuseTalk |
| 中 | 工具调用不是 ReACT，LLM 不能自主多轮选工具 | `tool_router` + `mcp_content` | 复杂问题能力有限 | 引入 tool calling/ReACT |
| 中 | content type 没有集中常量 | 未发现 `SUPPORTED_CONTENT_TYPES` | 内容能力扩展散乱 | 建立内容类型注册表 |
| 中 | ASR 当前 `.env` 是 DashScope，不是本地 Qwen3-ASR | `.env`, `speech_module/main.py` | 展示时依赖网络/API | 准备本地/云端两套说明和演示 |
| 中 | 文本情绪识别只是规则 | `dialect_normalizer.py` | 情绪理解粗糙 | 引入文本情绪模型或评测集 |
| 低 | 旧系统目录与当前系统并存 | `legacy_chatrobot_system/` | 新人理解成本高 | 文档标注历史目录 |
| 低 | 日志中可能包含用户文本 | `logs/*.log` | 隐私风险 | 日志脱敏/轮转 |

答辩容易被问到的问题：

- “你说使用 LangGraph，为什么 ASR/TTS 不都在图里？”  
  回答：核心认知链路在 LangGraph；流式音频 I/O 为了首 token/首音频延迟，在 API 层手动串联并返回 NDJSON。
- “是否真的通知家属？”  
  回答：当前默认 mock 审计，支持 webhook_provider，但生产级闭环还需配置真实 webhook、ACK、失败升级。
- “长期记忆是否真正语义检索？”  
  回答：架构支持 Redis + BGE；当前 `.env` 使用 hash fallback，下一步要切 BGE 并做验证。

## 十、后续优化路线图

### 短期必须做

1. 保留并维护这份白盒文档，后续每次改链路同步更新。
2. 做一条真实主链路 Trace：语音 -> ASR -> intent -> memory -> Tavily -> LLM -> TTS -> 数字人。
3. 继续验证 `intent=chat` 的搜索决策，补充测试用例：新闻、天气、动态事实、普通闲聊。
4. 验证记忆模块：切换 BGE embedding，确认 Redis Search 命中、跨会话保存、冲突清理。
5. 确认 TTS 与数字人实时链路：记录首 token、首音频、首视频片段耗时。

### 中期优化

1. 引入 ReACT 或 function calling，让 LLM 能自主选择 Tavily/MCP/天气/记忆工具。
2. 建立 MCP 内容服务注册表，扩展 anti_fraud、calendar、air_quality、nearby_service 等。
3. 把高风险通知从 mock 变成真实 webhook + ACK + escalation。
4. 情绪识别结果与回复风格/语速/音色更深联动。
5. 前端状态可视化更结构化：显示 route、prompt 摘要、工具结果可信度。

### 长期优化

1. 多模态融合：语音情绪、文本、健康传感器、历史记忆统一建模。
2. 个性化老人陪伴策略：偏好、作息、慢病、亲属联系人、禁忌话题。
3. 更稳定低延迟数字人：LiveTalking + MuseTalk 或等价实时口型方案。
4. 系统监控与日志平台：延迟、错误率、TTS 首包、ASR 成功率、通知成功率。
5. 模块化部署与上线方案：配置分层、密钥管理、灰度发布、故障降级。

## 十一、答辩/展示问答准备

| 问题 | 建议回答 |
|---|---|
| 为什么使用 LangGraph？ | 因为系统不是单轮文本聊天，而是 ASR、方言归一化、意图槽位、记忆、工具、健康风险、TTS、数字人等多节点流程。LangGraph 能让状态字段和节点边界更清晰，便于调试和展示。 |
| 为什么不用一个大模型直接完成全部任务？ | ASR/TTS/数字人/传感器异常检测是专门模型或外部服务；记忆和搜索需要可控读写；高风险通知需要确定性流程。全交给大模型会不可控、不可解释。 |
| ASR、TTS、LLM、记忆、数字人分别负责什么？ | ASR 把语音转文本；LLM 生成回复；记忆保存长期偏好/事实并检索；TTS 把回复变语音；数字人用 TTS 音频和照片生成说话视频或片段。 |
| 系统如何处理四川方言？ | 当前主要是 ASR 后规则归一化和四川词典替换，位于 `dialect_normalizer.py` 和 `audio_utils.py`。不是完整方言理解模型。 |
| 机器人如何拥有长期记忆？ | `memory_writer` 用规则抽取稳定事实，embedding 后写 Redis 向量库；后续 `memory_retriever` 检索并注入 LLM prompt。 |
| 如何判断是否需要搜索？ | `tool_router` 调 `build_search_decision()`，根据 intent、槽位、显式搜索词、新闻/最新/动态事实等信号决定是否 Tavily。 |
| 机器人如何处理老人健康风险？ | 文本 emergency/健康 intent、严重关键词、外部生理 `units` 风险都会进入 action/high-risk 节点，生成干预文案并触发通知网关。 |
| 是否真的能通知家属？ | 当前默认是 mock 审计日志；代码支持 webhook_provider，但真实短信/微信/护理中心闭环需要配置和联调。 |
| 为什么 FlashHead 不适合实时对话？ | 它生成的是视频文件或片段，不是低延迟逐帧口型流；视频生成耗时会影响对话实时性。 |
| LiveTalking + MuseTalk 1.5 的作用是什么？ | 目标是更低延迟地用 TTS 音频驱动真人照片/头像口型，适合实时对话；但当前代码未发现完整接入。 |
| 当前系统最大的不足是什么？ | 真实闭环和实时性：通知默认 mock，数字人非真正实时，记忆当前 hash embedding，部分能力仍是规则或占位。 |
| 后续最重要的优化方向是什么？ | 先验证真实主链路和记忆/TTS/数字人延迟，再把工具调用升级为 ReACT，并补齐高风险真实通知闭环。 |

## 十二、我需要优先掌握的 20 个关键点

1. 当前主入口是 `cognitive_module/main.py`。
2. 当前确实有 LangGraph，但流式路径有大量手写节点执行逻辑。
3. `cognitive_module/graph.py` 不是当前 FastAPI 实例化的主 ChatGraph。
4. 前端是原生 HTML/JS，不是 React/Vue。
5. 前端通过 NDJSON 消费 token、TTS、数字人和 done 事件。
6. ASR 当前 `.env` 走 DashScope `qwen3-asr-flash`，不是本地 Qwen3-ASR。
7. 本地 Qwen3-ASR 模型目录存在，可切换验证。
8. SenseVoice small 用于音频情绪粗分类。
9. 方言归一化是规则/词典，不是大模型。
10. 意图集合固定在 `intent_contract.py`。
11. 意图识别失败会规则兜底，不会直接崩溃。
12. `intent=chat` 也可能触发搜索，这是当前代码已优化点。
13. Tavily 结果会进 `mcp_context`，再注入 LLM prompt。
14. 长期记忆架构是 Mem0 风格 + Redis 向量库。
15. 当前 `.env` embedding 模式是 hash fallback，语义检索需切 BGE。
16. Units 异常检测支持心率/呼吸/体温，但当前可能是统计 fallback。
17. 高风险通知默认 mock，不是真实家属通知。
18. TTS 当前主要使用 DashScope Qwen3 TTS，支持 realtime PCM。
19. 数字人当前主要是 FlashHead 2D 视频片段，不是 LiveTalking/MuseTalk 实时流。
20. `.env` 有真实 Key 风险，任何汇报/提交都必须脱敏。

