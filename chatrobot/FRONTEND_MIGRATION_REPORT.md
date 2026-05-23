# ChatRobot 前端组件化迁移报告

## 原前端结构分析

- 原入口：`frontend/index.html`
- 原静态辅助页：`frontend/memory.html`
- 原音频 worklet：`frontend/audio-worklet/pcm-player-processor.js`
- 原部署：`frontend/Dockerfile` 直接复制 HTML 到 Nginx。
- 原 Nginx：`frontend/nginx.conf` 已包含 SPA fallback、`/api/`、`/ops/`、`/audio/`、`/outputs/`、`/vision/`、`/avatar/`、`/ws/avatar/` 代理。
- 原页面能力：文本流式对话、语音录制/VAD chunk、ASR partial/final、NDJSON/SSE 风格事件消费、TTS PCM worklet 播放、数字人视频片段队列、数字人头像上传、系统状态面板、调试事件展示。

旧静态前端已备份到：

- `frontend/backup/static_frontend_backup/index.html`
- `frontend/backup/static_frontend_backup/memory.html`
- `frontend/backup/static_frontend_backup/nginx.conf`

## 技术栈选择

选择 React + Vite + TypeScript。

理由：

- 当前页面是大量状态驱动 UI，React hooks 更适合把事件流、播放队列、录音状态拆开维护。
- Vite 生产构建输出 `dist`，可继续由 Nginx 托管。
- 当前项目没有复杂多页面路由，暂不引入 router，降低迁移风险。
- TypeScript 用于约束后端流式事件、状态卡片、数字人 chunk 队列等结构。

## 新组件结构

- `frontend/src/pages/ChatPage.tsx`：主页面容器。
- `frontend/src/components/ChatWindow.tsx`：聊天消息区。
- `frontend/src/components/MessageBubble.tsx`：用户/机器人消息气泡。
- `frontend/src/components/Composer.tsx`：文本输入和音频文件上传。
- `frontend/src/components/VoiceRecorder.tsx`：VAD 录音入口和 ASR partial 展示。
- `frontend/src/components/AvatarPanel.tsx`：FlashHead/MuseTalk 数字人视频展示。
- `frontend/src/components/FaceControls.tsx`：数字人头像上传/重置。
- `frontend/src/components/SystemStatusPanel.tsx`：ASR、LLM、Memory、TTS、Avatar、MCP 等状态卡。
- `frontend/src/components/InsightPanels.tsx`：情绪、异常检测、记忆健康摘要。
- `frontend/src/components/DebugLogPanel.tsx`：可折叠调试事件流。

核心 hooks/service：

- `frontend/src/hooks/useChatRobot.ts`：统一管理聊天、语音、状态、事件流。
- `frontend/src/hooks/useTtsPlayer.ts`：TTS PCM AudioWorklet 播放和 fallback URL 播放。
- `frontend/src/hooks/useAvatarQueue.ts`：数字人 WebSocket 与 video chunk 顺序播放队列。
- `frontend/src/services/api.ts`：后端 API、NDJSON 消费、头像、音频 chunk、vision task 轮询。
- `frontend/src/config.ts`：`VITE_API_BASE_URL`、`VITE_WS_BASE_URL`、session 配置。

## API / WebSocket / SSE 对接

未修改任何后端接口协议。

保留并迁移了以下调用：

- `POST /api/chat/text/stream`
- `POST /api/chat/audio/stream`
- `POST /api/chat/audio/chunk`
- `GET /api/memory/health`
- `GET /api/digital-human/face/status`
- `POST /api/digital-human/face/upload`
- `POST /api/digital-human/face/reset`
- `GET /vision/tasks/{task_id}`
- `WS /ws/avatar/{session_id}`
- `/audio/`、`/outputs/` 静态/代理资源 URL

流式事件以当前后端实际事件为准，包括 `state`、`token`、`done`、`transcript`、`partial_transcript`、`audio_meta`、`audio_chunk`、`tts_segment_*`、`digital_human_*`。

数字人前端显示已从默认 MuseTalk 文案改为 FlashHead 分段主链路：

- 首页 banner 显示 `FlashHead session/start → push_audio_chunk → video chunk 队列播放`
- `digital_human_segment` 仍按 `segment_index` 入队，首个 video chunk 到达后立即播放。
- 如果后端返回 MuseTalk/LiveTalking stream，前端仍保留兼容播放。

## Nginx 部署说明

`frontend/nginx.conf` 保持现有代理结构：

- `/` 使用 `try_files $uri $uri/ /index.html`
- `/api/` 代理到 cognitive service
- `/audio/` 代理到 speech service
- `/outputs/`、`/vision/`、`/avatar/`、`/ws/avatar/` 代理到 vision service

`frontend/Dockerfile` 改为多阶段构建：

1. Node 阶段执行 `npm install` 和 `npm run build`
2. Nginx 阶段复制 `dist/` 到 `/usr/share/nginx/html/`

生产部署仍是 Nginx 静态托管，不使用 Vite dev server。

## 启动和构建命令

本地开发：

```bash
cd frontend
npm install
npm run dev
```

生产构建：

```bash
cd frontend
npm run build
```

本地预览构建产物：

```bash
cd frontend
npm run preview
```

Docker/Nginx 部署：

```bash
docker compose build frontend
docker compose up -d frontend
```

## 测试结果

已执行：

- `npm install`：通过，生成 `package-lock.json`
- `npm run build`：通过
- `npm run dev -- --port 5173`：启动成功，`curl -I http://127.0.0.1:5173/` 返回 200
- `npm run preview -- --port 4173`：启动成功，`curl -I http://127.0.0.1:4173/` 返回 200

限制：

- 当前环境没有 `agent-browser` CLI，无法执行浏览器自动化截图/console 检查。
- 本次没有启动完整 ASR/LLM/TTS/Vision 后端服务做真实端到端对话，只验证了前端构建和静态加载。

## 已知问题

- VAD 参数沿用旧前端经验值，后续可在真实麦克风环境下继续微调。
- 当前没有引入前端路由，多页面需求出现后再补 router。
- `memory.html` 作为旧静态辅助页保留在 `public/`，尚未组件化迁移。

## 回滚方案

最快回滚：

1. 将 `frontend/backup/static_frontend_backup/index.html` 复制回 `frontend/index.html`
2. 将 `frontend/backup/static_frontend_backup/nginx.conf` 复制回 `frontend/nginx.conf`
3. 将 `frontend/Dockerfile` 改回直接复制静态 HTML 的版本
4. 重新构建 frontend 镜像

旧前端文件未删除，备份目录可直接用于恢复。
