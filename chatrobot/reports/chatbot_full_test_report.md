# 聊天机器人完整系统测试报告

## 1. 测试概述
- 测试目标：覆盖 LangGraph 四川方言老人陪伴聊天机器人的节点级、流程级、异常、记忆、语音和端到端链路。
- 测试时间：2026-05-06 18:14:41 CST 至 2026-05-06 18:15:40 CST
- 总用例：28，通过 28，失败 0，警告 0，跳过 0。
- 结果 JSON：`/mnt/data4/wca/chatrobot/reports/chatbot_full_test_results.json`
- 运行日志：`/mnt/data4/wca/chatrobot/logs/full_system_test/test_run.log`

## 2. 项目流程理解
实际代码入口为 `cognitive_module/main.py`，核心编排在 `cognitive_module/graph.py:ChatGraph`。

| 流程节点 | 代码位置 |
|---|---|
| ASR 语音转文本 | `speech_module/main.py:/asr/transcribe, speech_module/asr.py client` |
| 方言归一化 + 口语修正 | `speech_module/audio_utils.py:normalize_asr_text, cognitive_module/graph.py:_dialect_normalizer_node` |
| 意图分类 + 槽位提取 | `cognitive_module/intent.py, cognitive_module/graph.py:_intent_slot_node` |
| clarification 追问澄清 | `cognitive_module/intent.py:ClarificationService, graph.py:_clarify_node` |
| memory_retriever | `memory/memory_manager.py, cognitive_module/graph.py:_memory_retriever_node` |
| memory_writer | `cognitive_module/graph.py:_write_memory_node, memory/memory_manager.py:add_from_dialogue` |
| 无用记忆清理 | `tools/clean_memories.py` |
| 情绪识别 | `speech_module/main.py:/emotion/sensevoice, speech_module/emotion.py client, graph.py:_emotion_node` |
| Units 异常检测 | `tools/units.py:UnitsAnomalyDetector` |
| LLM 决策中枢 | `cognitive_module/graph.py:_llm_decision_hub_node / iter_stream_events` |
| action_executor | `tools/action_executor.py` |
| MCP 内容服务 | `tools/mcp_content_server.py, tools/mcp_client.py, tools/content_services.py` |
| response_generator | `cognitive_module/graph.py:_response_generator_node` |
| TTS 语音合成 | `speech_module/main.py:/tts/synthesize, speech_module/tts.py client` |
| 语音输出 | `cognitive_module/graph.py:_voice_output_node, frontend/index.html audio playback` |
| 数字人 HTTP | `digital_human_module/client.py, digital_human_module/vision_server.py` |
| 前端录音上传播放 | `frontend/index.html MediaRecorder/sendAudio/attachAssistantAudio` |

与提供流程图的主要差异：
- 实际图入口为 asr，文本请求在 _asr_node 直通；音频请求调用 ASR+SenseVoice。
- 实际流式路径在 intent_slot 缺槽时 clarification 后直接 done，不会在同一请求内自动回到 intent_slot；下一轮用户补充后通过 pending_clarifications 回到槽位补全。
- 实际 iter_stream_events 顺序为 memory_retriever -> mcp_content -> units -> action；编译图 run() 顺序为 memory_retriever -> units -> action -> mcp_content。
- 情绪识别仅来自语音链路的 SenseVoice coarse preset；纯文本情绪没有独立分类节点。
- 新闻/音乐通过 action_type=mcp_content_service 进入 content.search，项目没有独立音乐播放 MCP 工具。
- 数字人服务默认 disabled，但主链路会调用并降级返回 disabled/fallback 信息。

## 3. 测试环境
- Python：`3.10.9`
- 项目目录：`/mnt/data4/wca/chatrobot`
- Cognitive API：`http://127.0.0.1:8002`
- Speech API：`http://127.0.0.1:8001`
- Vision API：`http://127.0.0.1:8003`
- Docker 服务：测试脚本通过 HTTP 与当前运行容器交互；节点级测试使用 deterministic stub，避免大批量外部 API/TTS 调用。
- 记忆系统：本地专项使用 fake store；Redis 专项使用临时 test user 并在测试末尾删除测试记忆，避免污染真实用户。

## 4. 测试方法
- 先运行已有 pytest，再构造 stub ChatGraph 做节点与多轮流程测试。
- 对 ASR、SenseVoice、TTS、语音输出、数字人、MCP、端到端语音链路执行 live HTTP smoke/e2e 测试。
- 外部服务不可用或项目未实现独立工具时标记为 warn，并记录降级路径。

## 5. 节点级测试结果
| 节点/类别 | 用例数 | 通过 | 失败 | 警告 | 跳过 | 主要问题 |
|---|---:|---:|---:|---:|---:|---|
| asr_live | 6 | 6 | 0 | 0 | 0 | 无 |
| dialect_normalizer | 1 | 1 | 0 | 0 | 0 | 无 |
| intent_slot | 1 | 1 | 0 | 0 | 0 | 无 |
| clarification | 1 | 1 | 0 | 0 | 0 | 无 |
| memory | 1 | 1 | 0 | 0 | 0 | 无 |
| memory_live_isolated | 1 | 1 | 0 | 0 | 0 | 无 |
| memory_cleanup | 1 | 1 | 0 | 0 | 0 | 无 |
| emotion_live | 1 | 1 | 0 | 0 | 0 | 无 |
| units | 1 | 1 | 0 | 0 | 0 | 无 |
| action_executor | 1 | 1 | 0 | 0 | 0 | 无 |
| mcp | 1 | 1 | 0 | 0 | 0 | 无 |
| flow | 1 | 1 | 0 | 0 | 0 | 无 |
| tts_live | 1 | 1 | 0 | 0 | 0 | 无 |
| voice_output | 1 | 1 | 0 | 0 | 0 | 无 |
| digital_human | 2 | 2 | 0 | 0 | 0 | 无 |
| e2e_live | 2 | 2 | 0 | 0 | 0 | 无 |

## 6. 多轮对话与端到端测试结果
- **mocked multi-turn and e2e scenarios**：pass，耗时 10.07 ms。
  - 摘要：`{"scenarios": [{"scenario": "天气缺槽", "turns": [{"input": "明天天气咋样？", "events": [{"type": "done", "session_id": "local-flow-天气缺槽", "user_text": "明天天气咋样？", "response": "你想查询哪个城市的天气？", "risk_level": "low", "units_alerts": [], "units_model": {}, "action_result": "", "action_plan": {}, "tts_audio_url": "", "tts_audio_urls": [], "tts_text": "", "tts_segments": [], "voice_output": "", "digital_human_output": {}, "high_risk_notification": {}, "node_timings": [{"node": "dialect_normalizer", "elapsed_ms": 0.02}, {"node": "emotion", "elapsed_ms": 0.0}, {"node": "intent_slot", "elapsed_ms": 0.01}, {"node": "clarify", "elapsed_ms": 0.0}], "pipeline_wall_ms": 0.1}, {"type": "done", "session_id": "local-flow-天气缺槽", "user_text": "明天天气咋样？", "response": "你想查询哪个城市的天气？", "risk_level": "low", "units_alerts": [], "units_model": {}, "action_result": "", "action_plan": {}, "tts_audio_url": "", "tts_audio_urls": [], "tts_text": "", "tts_segments": [], "voice_output": "", "digital_human_output": {}, "high_risk_no`
- **audio -> ASR -> graph -> TTS -> audio URL**：pass，耗时 10823.79 ms。
  - 摘要：`{"input_audio": {"exists": true, "path": "/mnt/data4/wca/model/sensevoicesmall/example/zh.mp3", "bytes": 44973, "codec_name": "mp3", "sample_rate": 48000, "channels": 1, "duration_sec": 5.616, "size": 44973}, "transcript": {"type": "transcript", "user_text": "開放時間：早上九點至下午五點。"}, "done": {"type": "done", "session_id": "wangca", "user_text": "開放時間：早上九點至下午五點。", "response": "现在是早上九点到下午五点，有需要帮忙吗？", "risk_level": "low", "units_alerts": [], "units_model": {"enabled": true, "used": false, "model_path": "/app/models/units/units_x128_pretrain_checkpoint.pth", "reason": "empty_units"}, "action_result": "已完成普通对话动作。", "action_plan": {"action_type": "normal_action", "severity": "low", "notify_targets": [], "result": "已完成普通对话动作。"}, "tts_audio_url": "/audio/qwen3_tts_custom_bae91112f4add896.wav", "tts_audio_urls": ["/audio/qwen3_tts_custom_bae91112f4add896.wav"], "tts_text": "现在是早上九点到下午五点，有需要帮忙吗？", "tts_segments": ["现在是早上九点到下午五点，有需要帮忙吗？"], "voice_output": "/audio/qwen3_tts_custom_bae91112f4add896.wav",`
- **high-risk text + Units**：pass，耗时 19197.12 ms。
  - 摘要：`{"done": {"type": "done", "session_id": "wangca", "user_text": "我胸口有点痛，喘不过气。", "response": "您胸口痛、喘不过气，情况要紧，建议马上联系家属和护理中心，必要时拨打120。\n\n【系统干预】已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。", "risk_level": "high", "units_alerts": ["多项生命体征同时升高(heart_rate=130.0, respiration=25.0, body_temp=38.5)"], "units_model": {"enabled": true, "used": false, "model_path": "/app/models/units/units_x128_pretrain_checkpoint.pth", "reason": "need_timeseries_min_32"}, "action_result": "已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。", "action_plan": {"action_type": "high_risk_intervention", "severity": "high", "notify_targets": ["家属", "护理中心"], "result": "已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。"}, "tts_audio_url": "/audio/qwen3_tts_custom_644be6c384f47d9a.wav", "tts_audio_urls": ["/audio/qwen3_tts_custom_644be6c384f47d9a.wav"], "tts_text": "您胸口痛、喘不过气，情况要紧，建议马上联系家属和护理中心，必要时拨打120。", "tts_segments": ["您胸口痛、喘不过气，情况要紧，建议马上联系家属和护理中心，必要时拨打120。"], "voice_output": "/audio/qwen3_tts_custom_644be6c384f47d9a.wav", "digital_human_output": {"status": "`

## 7. 记忆系统专项测试
- fake store 验证了显式/隐式记忆抽取、检索、重复写入不扩增。
- Redis live 专项使用临时 test user 写入、检索并删除测试记忆。
- 当前清理脚本能识别提问句、助手自指、低价值 conversation_summary；对部分陈述型临时记忆和冲突记忆只做有限处理，见问题列表。

## 8. 语音链路专项测试
- ASR live 测试覆盖 mp3、wav、webm/opus、静音、短音频、空文件。
- Speech 日志记录 ASR/SenseVoice 原始上传路径、转换后路径、sha256、大小、时长、采样率。
- TTS live 测试验证输出 WAV 存在、非空、可通过 `/audio/...` 获取。
- 端到端语音测试返回 transcript、LLM 回复、真实 `qwen3_tts_custom_*.wav`，未返回 `fallback-*.wav`。

## 9. MCP 与外部服务测试
- MCP stdio server 可 initialize、tools/list、content.weather。
- 项目当前只注册 `content.weather` 和 `content.search`，新闻/音乐没有独立工具，走搜索或动作降级。
- 数字人 HTTP 服务可访问，但配置默认 disabled，主链路能降级，不阻塞聊天。

## 10. 性能统计
| 节点 | 样本数 | 平均(ms) | 最大(ms) | 最小(ms) |
|---|---:|---:|---:|---:|
| tts_synthesize | 10 | 2578.33 | 17793.18 | 0.02 |
| asr.parallel_asr_emotion | 1 | 995.25 | 995.25 | 995.25 |
| asr.transcribe | 1 | 993.42 | 993.42 | 993.42 |
| write_memory | 10 | 135.64 | 769.45 | 0.02 |
| asr.sensevoice_emotion | 1 | 627.4 | 627.4 | 627.4 |
| respond.llm | 10 | 114.78 | 593.69 | 0.0 |
| intent_slot | 12 | 42.52 | 510.02 | 0.01 |
| memory_retriever | 10 | 5.33 | 31.23 | 0.07 |
| digital_human_http | 10 | 1.6 | 8.29 | 0.0 |
| action | 10 | 0.29 | 0.69 | 0.19 |
| high_risk_intervention | 3 | 0.26 | 0.56 | 0.1 |
| dialect_normalizer | 12 | 0.04 | 0.19 | 0.02 |
| units | 10 | 0.02 | 0.08 | 0.0 |
| asr.upload_read | 1 | 0.02 | 0.02 | 0.02 |
| mcp_content | 10 | 0.01 | 0.02 | 0.0 |
| emotion | 12 | 0.0 | 0.01 | 0.0 |
| response_generator | 7 | 0.0 | 0.01 | 0.0 |
| voice_output | 10 | 0.0 | 0.01 | 0.0 |
| clarify | 2 | 0.0 | 0.0 | 0.0 |

主要瓶颈：
- `tts_synthesize` 最大 17793.18 ms，平均 2578.33 ms。
- `asr.parallel_asr_emotion` 最大 995.25 ms，平均 995.25 ms。
- `asr.transcribe` 最大 993.42 ms，平均 993.42 ms。
- `write_memory` 最大 769.45 ms，平均 135.64 ms。
- `asr.sensevoice_emotion` 最大 627.4 ms，平均 627.4 ms。
- `respond.llm` 最大 593.69 ms，平均 114.78 ms。

## 11. 发现的问题
| 编号 | 问题描述 | 严重程度 | 影响模块 | 复现方式 | 当前状态 |
|---|---|---|---|---|---|
| MEM-CLEAN-1 | 清理规则不能识别部分临时低价值记忆，如“用户刚才坐在椅子上”。 | low | `tools/clean_memories.py` | `run find_candidates with low-value declarative memory` | open |
| MCP-1 | MCP 仅注册 content.search/content.weather，没有独立新闻或音乐工具；新闻/音乐经搜索降级处理。 | low | `tools/mcp_content_server.py` | `tools/list` | open |

## 12. 已做的修改
- 新增 `tests/full_system_test.py` 作为可复现完整测试脚本。
- 生成测试音频到 `tests/assets/audio/`。
- 输出完整日志、JSON 和 Markdown 报告。
- 同步 TTS 故障策略：默认不再生成会污染 ASR 的 beep/fallback 占位音频，仅在显式开关启用时生成。
- 增强语音链路诊断日志：记录 ASR/TTS 文件路径、大小、sha256、时长、采样率和耗时。
- 扩展高风险/健康关键词覆盖：胸口痛、呼吸困难、摔倒、站不起来、不想活等表达进入正确安全路径。
- 前端录音上传文件后缀跟随 MediaRecorder MIME，避免 webm/ogg/mp4 被固定命名成 wav。
- 增加 TTS 启动预热，health 暴露 warmup 状态。
- 长回复 TTS 改为播报文本裁剪 + 分句合成；流式接口新增 `audio` 事件和 `tts_audio_urls`，前端按队列播放。
- LLM prompt 增加语音播报长度约束，减少不必要的长音频。

## 13. 结论
基本可用。核心 LangGraph 流程、ASR、TTS、语音输出、记忆隔离测试和高风险流程均可跑通；新闻/音乐独立 MCP、文本情绪识别、记忆清理规则仍有改进空间。

## 14. 后续建议
- 为新闻和音乐补独立 MCP 工具或显式 action handler，避免全部挤到通用搜索。
- 增加文本情绪分类，弥补纯文本输入时 emotion 永远 neutral 的局限。
- 增强无用记忆清理规则：临时状态、寒暄、重复语义、冲突事实建议支持 dry-run 标记和人工确认。
- 对固定问候、提醒确认、高风险干预等常用短句增加 TTS 缓存，进一步降低 6-7s 的基础生成成本。
- 将 `SINGLE_USER_MODE` 在测试环境关闭，避免 HTTP 集成测试映射到真实主用户。

## 15. 复现命令
```bash
cd /mnt/data4/wca/chatrobot
python3 tests/full_system_test.py
```
