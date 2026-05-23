# LiveTalking + MuseTalk 1.5 2D 数字人主链路

本项目保留原 FlashHead 代码作为 legacy fallback，但新的 2D 数字人主链路优先使用 `DIGITAL_HUMAN_MODE=livetalking_musetalk`。
如果 LiveTalking/MuseTalk 模型尚未安装，服务会启用 `DIGITAL_HUMAN_BUILTIN_2D_FALLBACK=1` 的内置轻量 2D 数字人：它读取 TTS wav 音量包络，通过同一个 WebSocket 推送口型和头部动作状态，保证默认 2D 头像当前可用。上传真人照片时，前端不会再把这类 fallback 状态伪装成“真人照片说话”；照片保持静态，直到收到 MuseTalk/LiveTalking 的真实 `frame` 或 `video_url` 后才切换到口型视频。

## 调用链路

```text
LLM 回复文本
  -> 现有 TTS 生成音频片段或短音频文件
  -> cognitive_service 数字人兼容层监听 tts_segment_end
  -> vision_service /avatar/speak
  -> LiveTalking 调度 MuseTalk 1.5 或本地 MuseTalk 命令
  -> /ws/avatar/{session_id} 推送实时帧事件
  -> 前端 WebSocket 实时显示帧，失败时回退静态头像/原 video_url
```

未修改 TTS 流式输出逻辑。当前兼容分句级 TTS：每个 `tts_segment_end.audio_url` 会作为一次 `/avatar/speak` 请求发送给数字人服务。

## 环境变量

- `DIGITAL_HUMAN_MODE=livetalking_musetalk`
- `DIGITAL_HUMAN_BACKEND=livetalking_musetalk`
- `DIGITAL_HUMAN_STREAM_MODE=websocket`
- `LIVETALKING_DIR=/models/digital_human/LiveTalking`
- `LIVETALKING_URL=`：如果你单独启动了 LiveTalking 服务，填它的 HTTP 地址，`/avatar/speak` 会转发音频到 LiveTalking `/humanaudio`。
- `MUSETALK_ROOT=/models/digital_human/MuseTalk`
- `MUSETALK_MODEL_DIR=/models/digital_human/musetalk`
- `MUSETALK_V15_MODEL_DIR=/models/digital_human/musetalk/musetalkV15`
- `AVATAR_ASSET_DIR=/models/digital_human/avatars`
- `MUSETALK_COMMAND_TEMPLATE=`：本地 MuseTalk 帧流命令模板。可用占位符：`{audio_path}`、`{avatar_id}`、`{session_id}`、`{result_dir}`、`{musetalk_root}`、`{musetalk_model_dir}`、`{musetalk_v15_model_dir}`、`{avatar_asset_dir}`、`{fps}`。
- `DIGITAL_HUMAN_BUILTIN_2D_FALLBACK=1`：LiveTalking/MuseTalk 未配置时启用内置 2D 数字人，保证前端可正常展示。
- `DIGITAL_HUMAN_BUILTIN_2D_FPS=20`：内置 2D 状态流帧率。

## 模型与代码

大模型权重不提交到仓库。可先下载代码，不下载权重：

```bash
DOWNLOAD_MUSETALK_WEIGHTS=0 bash scripts/download_models.sh
```

确认磁盘和网络后再下载 MuseTalk 权重：

```bash
DOWNLOAD_MUSETALK_WEIGHTS=1 bash scripts/download_models.sh
```

预期目录：

```text
models/digital_human/LiveTalking
models/digital_human/MuseTalk
models/digital_human/musetalk/musetalkV15
models/digital_human/avatars
```

## API

- `GET /health`
- `POST /avatar/init`
- `POST /avatar/speak`
- `POST /avatar/speak/upload`
- `POST /avatar/offer`
- `WebSocket /ws/avatar/{session_id}`

`/avatar/speak` 支持 JSON 输入：

```json
{
  "audio_path": "/app/tts_audio/demo.wav",
  "avatar_id": "musetalk_avatar1",
  "session_id": "wangca",
  "emotion": "neutral"
}
```

返回 `stream_url` 后，前端连接 `/ws/avatar/{session_id}`，接收 `frame`、`done`、`error` 等事件。`frame.data` 为 JPEG/PNG base64；`done.video_url` 表示 MuseTalk 已生成真人照片口型视频，前端会把它排入数字人视频播放队列。

## 启动

随全系统启动：

```bash
bash start_chatrobot.sh
```

只重启数字人服务：

```bash
bash digital_human_module/start_digital_human_service.sh
```

## 验证

```bash
curl http://127.0.0.1:${VISION_PORT:-8003}/health
curl -X POST http://127.0.0.1:${VISION_PORT:-8003}/avatar/init \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"wangca","avatar_id":"musetalk_avatar1"}'
curl -X POST http://127.0.0.1:${VISION_PORT:-8003}/avatar/speak \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"wangca","avatar_id":"musetalk_avatar1","audio_path":"/app/tts_audio/demo.wav"}'
```

如果没有配置 `LIVETALKING_URL` 或 `MUSETALK_COMMAND_TEMPLATE`，默认会走内置 2D fallback，WebSocket 会发送 `backend_fallback` 和 `avatar_state` 事件，前端显示可用的 2D 数字人。若关闭 `DIGITAL_HUMAN_BUILTIN_2D_FALLBACK=0`，才会发送 `error` 暴露真实后端缺失。
