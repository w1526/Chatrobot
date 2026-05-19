# 上线前端设备对接协议

## Transport

- `POST /api/chat/text/stream`: 文本输入，返回 `application/x-ndjson`。
- `POST /api/chat/audio/stream`: 单段音频上传，ASR final 后进入完整对话流。
- `POST /api/chat/audio/chunk`: VAD 分片；`is_final=false` 只做前端采集反馈，`is_final=true` 才进入业务主流程。
- `POST /api/sensors/units/ingest`: 传感器数据入口，只更新 UniTS 风险上下文，不直接触发聊天或动作。
- `POST /api/notifications/test`: 通知闭环演练接口，支持 mock/webhook、失败审计和升级队列。
- `GET /api/frontend/contract`: 前端启动时读取稳定状态机、事件类型和错误码。

## Frontend State Machine

后端通过 NDJSON `{"type":"state"}` 推送状态：

- `idle`: 本轮完成或空闲。
- `listening`: 前端麦克风采集中。
- `transcribing`: ASR final 文本已生成。
- `thinking`: LangGraph/LLM 正在处理。
- `tool_calling`: MCP/内容服务调用中。
- `speaking`: TTS 音频或数字人片段输出中。
- `interrupted`: 用户打断，前端停止音频和数字人队列。
- `alerting`: 高风险通知闭环处理中。
- `error`: ASR/TTS/MCP/网络/校验异常。

## Stream Events

- `transcript`: `{user_text,is_final,chunk_id,no_speech}`。业务主流程只使用 `is_final=true` 文本。
- `token`: LLM 增量文本。
- `tts_segment_start`: TTS 分句开始，含 segment id/text。
- `audio_meta`: PCM 元信息，如 sample rate、format。
- `audio_chunk`: base64 PCM 分片。
- `tts_segment_end`: 分句结束，可带 `audio_url` 回放。
- `tts_error`: TTS 失败，前端进入 `error` 并停止口型。
- `digital_human_start|digital_human_segment_done|digital_human_done`: 数字人生成/片段完成。
- `done`: 本轮最终状态，包含 intent、slots、memory、mcp、notification、tts、digital_human、node_timings。

## Error Codes

- `ASR_EMPTY_AUDIO`, `ASR_NO_SPEECH`, `ASR_FAILED`
- `LLM_FAILED`, `TTS_FAILED`, `MCP_FAILED`
- `NOTIFICATION_FAILED`, `NETWORK_INTERRUPTED`, `VALIDATION_FAILED`

## Privacy

前端不接收 API Key、webhook token、原始联系人手机号、详细住址、参考音频/照片本地路径。通知审计和状态事件会脱敏手机号、身份证号和敏感字段；`.env`、日志、运行音频、数字人输出、长期运行状态均已加入 `.gitignore`。
