# 前端 UI 美化与交互优化报告

## 改造内容

- 保持当前普通 HTML/CSS/JS + Nginx 静态部署方式，未引入 Next.js、Vercel AI SDK 或新依赖。
- 将首页改为三段式布局：
  - 左侧：项目名称、新建对话、会话占位、后端连接状态、记忆库入口。
  - 中央：现代聊天区、欢迎页、左右消息气泡、底部固定输入栏、麦克风和发送按钮。
  - 右侧：LangGraph 节点调试面板。
- 保留并继续使用现有接口：
  - `/api/chat/text/stream`
  - `/api/chat/audio/stream`
  - `/api/chat/audio/chunk`
  - `/api/tts/voice/upload`
  - `/api/tts/voice/reset`
  - `/api/tts/voice/status`
  - `/api/memory/health`
- 保留 AudioWorklet PCM 流式播放，并为机器人回复增加“播放语音”重播按钮。

## 状态面板映射

- ASR：`transcript` / `partial_transcript`
- 意图、槽位、澄清、记忆、MCP、情绪、异常检测：流式 `done` 事件字段
- TTS：`tts_segment_queued` / `tts_queue_dequeue` / `tts_segment_start` / `tts_segment_end` / `tts_error`
- 语音播放：`audio_meta` / `audio_chunk` / fallback `audio_url`
- Graph Trace：`node_timings`

## 未完成或占位

- “无用记忆清理状态”当前后端流式 `done` 事件未稳定返回专门字段，UI 已保留卡片占位；若后端后续返回 `memory_cleanup` 或 `memory_cleanup_status` 会自动展示。
- 会话列表目前是演示占位，未接入持久化多会话后端。

## 验证

- `node -e "...new vm.Script(script)..."`：前端脚本语法检查通过。
- `docker compose config`：通过，Docker/Nginx 部署配置未破坏。
