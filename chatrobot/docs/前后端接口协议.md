# 前后端接口协议

本文档描述当前 ChatRobot 前端、认知服务、语音服务、数字人服务之间的接口协议。浏览器侧默认访问 `frontend` 的 nginx，外部路径以 `/api/*`、`/ops/*`、`/audio/*`、`/outputs/*`、`/vision/*` 暴露；服务间调用使用 docker-compose 内部服务名。

## 通用约定

- JSON 接口请求头：`Content-Type: application/json; charset=utf-8`。
- 文件上传接口请求头：`multipart/form-data`，由浏览器或 HTTP 客户端自动生成 boundary。
- 流式聊天返回：`application/x-ndjson; charset=utf-8`，每行一个 JSON event。
- 成功状态码通常为 `200`，业务失败多数返回 `{"ok": false, "error": "..."}`；FastAPI 参数校验失败返回 `422`，显式拒绝通常为 `400`，服务异常为 `500`。
- 前端 nginx 超时：`/api/`、`/audio/`、`/outputs/`、`/vision/` 读取超时 `300s`；`/ops/` 读取超时 `60s`。
- 前端 nginx 上传限制：`client_max_body_size 8m`。

## 错误码

| 错误码 | 来源 | 含义 | 建议处理 |
|---|---|---|---|
| `user_id is required` | memory API | 缺少用户 ID | 传 `user_id`，单用户模式可用 `/api/memory/health` 获取 `primary_user_id` |
| `user_id and query are required` | memory search | 缺少用户 ID 或查询文本 | 补齐字段 |
| `user_id, user_text and assistant_text are required` | memory write test | 写入测试字段不完整 | 补齐字段 |
| `unsupported_audio_format` | voice upload | 音频格式不是 wav/mp3/flac/m4a | 更换格式 |
| `empty_reference_audio` | voice upload | 参考音频为空 | 重新上传 |
| `reference_audio_too_large` | voice upload | 音频超过 `MAX_REFERENCE_AUDIO_SIZE_MB`，默认 20MB | 压缩或裁剪音频 |
| `reference_audio_too_long` | voice upload | 音频超过 `MAX_REFERENCE_AUDIO_DURATION_SEC`，默认 30s | 裁剪音频 |
| `voice_clone_disabled` | voice upload | 音色克隆被关闭 | 检查 `VOICE_CLONE_ENABLED` |
| `empty_face_image` | face upload | 图片为空 | 重新上传 |
| `face_image_too_large` | face upload | 图片超过 `MAX_DIGITAL_HUMAN_FACE_SIZE_MB`，默认 8MB | 压缩图片 |
| `unsupported_face_image_format` | face upload | 图片不是 jpg/png/webp | 更换格式 |
| `unsupported_face_image_content_type` | face upload | Content-Type 非图片且非 octet-stream | 修正上传头 |
| `face_image_not_found` | face file | face_id 不存在或文件丢失 | 刷新状态或重新上传 |
| `vad_no_speech` | ASR | VAD 未检测到有效语音 | 提示用户重试 |
| `empty_audio` | ASR/TTS profile | 上传音频为空 | 重新上传 |
| `upload_too_large` | speech service | 音频超过 speech service 限制 | 压缩或裁剪 |
| `audio_too_long` | speech service | 音频过长 | 裁剪 |
| `invalid_audio_format` | speech service | ffmpeg 无法转换 | 更换格式 |
| `model_not_loaded` | speech service | ASR/SenseVoice 模型未加载 | 检查服务健康 |
| `unknown node` | node debug | 单节点名称不存在 | 调用 `/api/graph/nodes` 查看可用节点 |

## 认知服务 API

### `GET /health`

聚合认知、LLM、ASR、SenseVoice、记忆、检索、时钟和日志路径。

输入：无。

输出：

```json
{
  "chat_api": {"ok": true},
  "llm": {"ok": true},
  "asr": {"ok": true},
  "sensevoice_emotion": {"ok": true},
  "memory": {},
  "search": {"provider": "tavily", "configured": false},
  "mcp_content": {"enabled": true, "configured": false},
  "clock": {"tz": "Asia/Shanghai", "now": "..."},
  "log_files": {}
}
```

状态码：`200`。下游不可用时通常仍返回 `200`，对应组件 `ok=false`。

超时策略：服务端探测下游 `/health` 超时 `3s`。

### `POST /api/chat/text`

同步文本聊天。会执行 LangGraph 全链路并在响应中返回最终结果。

请求：

```json
{
  "session_id": "wangca",
  "text": "今天上海天气如何",
  "units": {
    "heart_rate": 80,
    "respiration": 16,
    "body_temp": 36.7
  }
}
```

输出字段包含：

```json
{
  "session_id": "wangca",
  "user_text": "今天上海天气如何",
  "response": "...",
  "intent": "weather_query",
  "slots": {},
  "risk_level": "low",
  "sensor_risk_context": {},
  "units_result": {},
  "units_alerts": [],
  "memory_retrieved": {},
  "action_result": "",
  "mcp_context": "",
  "tts_audio_urls": [],
  "digital_human": {},
  "node_timings": [],
  "pipeline_wall_ms": 1234.56
}
```

状态码：`200`；未捕获异常为 `500`。

超时策略：前端 nginx `/api/` `300s`；后端内部 LLM 同步调用超时 `90s`，ASR 相关调用超时 `120s`，TTS 单段默认 `CHATROBOT_TTS_SEGMENT_TIMEOUT_SEC=180s`。

### `POST /api/chat/text/stream`

流式文本聊天。前端主要使用该接口。

请求：同 `/api/chat/text`。

响应：NDJSON。

事件格式：

```json
{"type":"token","text":"你好"}
{"type":"tts_segment_start","segment_index":0,"text":"..."}
{"type":"audio_meta","sample_rate":24000,"channels":1,"sample_width":2}
{"type":"audio_chunk","segment_index":0,"chunk_index":0,"pcm_b64":"..."}
{"type":"tts_segment_end","segment_index":0}
{"type":"digital_human_done","status":"browser_fallback"}
{"type":"done","response":"...","node_timings":[],"pipeline_wall_ms":1234.56}
```

状态码：`200`；请求体格式错误为 `422`；未捕获异常为 `500`。

数据格式：`application/x-ndjson; charset=utf-8`。

### `POST /api/chat/audio`

同步音频聊天。上传音频后执行 ASR、情绪识别、LangGraph 全链路。

请求：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 音频，前端通常为 `record.webm` |
| `session_id` | string | 否 | 默认 `default` |

输出：同 `/api/chat/text`，额外包含 ASR 相关 `node_timings` 和 `pipeline_wall_ms`。

状态码：`200`；ASR 失败通常会把错误写入 `user_text/response`，speech service 层错误见错误码表。

超时策略：认知服务调用 ASR `120s`，nginx `/api/` `300s`。

### `POST /api/chat/audio/stream`

流式音频聊天。上传一段完整音频，先输出转写，再输出聊天流。

请求：同 `/api/chat/audio`。

响应：NDJSON。

首行通常为：

```json
{"type":"transcript","user_text":"你好，今天天气怎么样？"}
```

后续事件同 `/api/chat/text/stream`。

状态码：`200`；未捕获异常为 `500`。

### `POST /api/chat/audio/chunk`

前端 VAD 分片上传接口。当前策略是非 final 片段不跑 Qwen3-ASR，final 片段才识别并触发聊天流。

请求：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | webm 音频片段 |
| `session_id` | string | 否 | 会话 ID |
| `chunk_id` | int | 否 | 分片序号 |
| `is_final` | bool | 否 | 是否最终片段 |

非 final 输出：

```json
{
  "type": "partial_transcript",
  "user_text": "",
  "chunk_id": 0,
  "is_final": false,
  "no_speech": false,
  "asr_skipped": true,
  "asr_ms": 3.2,
  "node_timings": []
}
```

final 输出：NDJSON，首行为 `transcript`，随后为聊天流事件。

状态码：`200`；异常时返回 `{"type":"error","error":"...","user_text":"语音识别异常，请重试"}`。

### `POST /api/sensors/units/ingest`

现实世界边缘传感器数据接入接口。只计算 UniTS 风险上下文，不触发聊天回复、TTS、数字人或通知。

请求可以是单点：

```json
{
  "session_id": "wangca",
  "units": {
    "timestamp": 1778820000.0,
    "heart_rate": 142,
    "respiration": 33,
    "body_temp": 39.2
  },
  "metadata": {
    "device_id": "edge-001"
  }
}
```

也可以是时间序列：

```json
{
  "session_id": "wangca",
  "units": {
    "series": [
      {"timestamp": 1, "hr": 78, "rr": 16, "temp": 36.7},
      {"timestamp": 2, "hr": 82, "rr": 17, "temp": 36.8}
    ]
  }
}
```

支持字段别名：`heart_rate/hr/pulse/bpm`、`respiration/respiratory_rate/breathing_rate/rr`、`body_temp/temperature/temp/body_temperature`。

输出：

```json
{
  "ok": true,
  "session_id": "wangca",
  "node": "units",
  "sensor_risk_context": {
    "window": {"seconds": 120, "points_raw": 10, "points_clean": 10, "channels": ["heart_rate", "respiration", "body_temp"]},
    "current": {"heart_rate": 142, "respiration": 33, "body_temp": 39.2},
    "mean": {"heart_rate": 90.2, "respiration": 18.3, "body_temp": 37.1},
    "rule_detection": {"triggered": true, "reasons": [], "risk_level": "high"},
    "units_detection": {"anomaly_score": 0.81, "anomaly_detected": true, "abnormal_channels": ["heart_rate"]},
    "final_sensor_risk": {"risk_level": "high", "confidence": 0.9, "summary": "..."}
  },
  "units_result": {},
  "units_model": {"name": "UniTS", "loaded": false, "backend": "statistical_fallback"},
  "units_alerts": [],
  "risk_level": "high",
  "metadata": {"device_id": "edge-001"},
  "elapsed_ms": 1.2
}
```

状态码：`200`；请求体不是 JSON 时为 `422`；未捕获异常为 `500`。

超时策略：本接口只做本地窗口缓存、规则检测、UniTS/统计检测，正常应在毫秒级完成。UniTS 权重不可用时自动规则/统计降级。

### `POST /api/nodes/{node_name}`

LangGraph 单节点调试接口。用于调试 `units`、`intent_slot`、`memory_retriever` 等节点，不建议真实设备长期接入使用。

请求：

```json
{
  "session_id": "wangca",
  "text": "你好",
  "units": {"heart_rate": 80},
  "state": {}
}
```

输出：

```json
{
  "ok": true,
  "node": "units",
  "state": {},
  "node_timings": []
}
```

状态码：`200`；未知节点时 `ok=false,error=unknown node: ...`。

### 记忆接口

#### `GET /api/memory/health`

输出记忆后端状态、单用户模式、Redis 和 embedding 配置。状态码 `200`。

#### `GET /api/memory/list?user_id=wangca&limit=50`

输出：

```json
{"ok":true,"user_id":"wangca","resolved_user_id":"wangca","count":1,"items":[]}
```

错误：缺少 user_id 时返回 `200` + `ok=false,error=user_id is required`。

#### `POST /api/memory/search`

请求：

```json
{"user_id":"wangca","query":"我喜欢什么音乐","top_k":5}
```

输出：`ok/count/items`。缺字段返回 `ok=false`。

#### `POST /api/memory/clear`

请求：`{"user_id":"wangca"}`。输出清理结果。

#### `POST /api/memory/cleanup`

请求：`{"user_id":"wangca","dry_run":true,"limit":100}`。输出候选和删除统计。

#### `DELETE /api/memory/{memory_id}?user_id=wangca`

删除指定长期记忆。输出 `ok/user_id/resolved_user_id` 和后端结果。

#### `POST /api/memory/write_test`

请求：

```json
{"user_id":"wangca","user_text":"我喜欢舒缓音乐","assistant_text":"我记住了。","context":{}}
```

输出写入的记忆列表和错误列表。

### 音色接口

#### `POST /api/tts/voice/upload`

请求：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | wav/mp3/flac/m4a |
| `session_id` | string | 否 | 会话 ID |
| `ref_text` | string | 否 | 参考音频文字 |

输出：

```json
{"ok":true,"voice_id":"...","session_id":"wangca","filename":"ref.wav","duration_sec":12.3}
```

状态码：`200`、`400`、`500`。限制：默认 20MB、30s。

#### `POST /api/tts/voice/reset`

请求：`{"session_id":"wangca"}`。输出：`{"ok":true,"voice_clone_enabled":false}`。

#### `GET /api/tts/voice/status?session_id=wangca`

输出当前会话音色状态。

### 2D 数字人照片接口

#### `POST /api/digital-human/face/upload`

请求：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | jpg/png/webp，最大 8MB |
| `session_id` | string | 否 | 会话 ID |

输出：

```json
{"ok":true,"face_id":"...","image_url":"/api/digital-human/face/file/...","reference_image_path":"..."}
```

状态码：`200`、`400`、`413`、`500`。

#### `POST /api/digital-human/face/reset`

请求：`{"session_id":"wangca"}`。输出切回默认脸结果。

#### `GET /api/digital-human/face/status?session_id=wangca`

输出当前会话是否启用自定义真人参考照片。

#### `GET /api/digital-human/face/file/{face_id}`

返回图片文件。不存在时 `404` + `detail=face_image_not_found`。

### 图和运维接口

- `GET /api/graph/nodes`：返回流程图节点实现状态。
- `POST /api/graph/diagnose`：运行一次文本链路并返回完整诊断和节点耗时。
- `POST /api/session/clear`：清理会话澄清状态、短期记忆、音频分片缓存。
- `GET /ops/search-log?lines=80`：读取搜索日志尾部。
- `GET /ops/memory-retrieval-log?lines=120`：读取记忆检索日志尾部。
- `GET /ops/status`：读取最近一次 `/health` 写入的状态快照。

## 语音服务内部 API

这些接口由认知服务调用，也可在内网调试。

### `GET speech_service:8001/health`

输出 ASR、SenseVoice、TTS、torch、ffmpeg 状态。状态码 `200`。

### `POST /asr/transcribe`

请求：`multipart/form-data`

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 音频 |
| `session_id` | string | 否 | 会话 |
| `chunk_id` | int | 否 | 分片 |
| `is_final` | bool | 否 | 是否 final |
| `vad_verify` | bool | 否 | 默认启用 |

输出：

```json
{"ok":true,"text":"你好","audio_bytes":12345,"asr_ms":2300.5,"vad":{},"vad_trim":{}}
```

错误输出：`{"ok":false,"text":"","error":"vad_no_speech","no_speech":true}`。

超时策略：ffmpeg 转换超时 `120s`；认知服务调用此接口超时 `120s`。

### `POST /emotion/sensevoice`

请求：`multipart/form-data`，字段 `file`。

输出：

```json
{"ok":true,"emotion_raw":"<|NEUTRAL|>...","emotion_coarse":"neutral","sensevoice_ms":800}
```

### `POST /tts/synthesize`

请求：

```json
{"text":"你好","speaker":"Eric","emotion":"neutral","language":"Chinese","instruct":""}
```

输出：wav 文件 URL、路径、采样率、耗时等，失败时 `500`。

### `POST /tts/synthesize_pcm`

请求同 `/tts/synthesize`。输出包含 raw PCM 的 base64 或 PCM 元数据，用于前端流式播放。

### `POST /tts/voice_profile/prepare`

请求：`multipart/form-data`，字段 `file/voice_profile_id/ref_text/language/x_vector_only_mode`。

输出：`ok/voice_profile_id/cache_hit/prepare_ms/items`。

### `POST /tts/clone_pcm_profile`

请求：

```json
{"text":"你好","voice_profile_id":"...","language":"Chinese"}
```

输出克隆音色 PCM。

### `POST /tts/clone` 与 `POST /tts/clone_pcm`

请求：`multipart/form-data`，字段 `file/text/ref_text/language/x_vector_only_mode`。

输出：克隆音色 wav 或 PCM。`text` 为空返回 `ok=false,error=text_empty`；缺少 `ref_text` 且未开启 `x_vector_only_mode` 返回 `ref_text_required_when_x_vector_only_mode_false`。

## 数字人服务内部 API

### `GET vision_service:8003/health`

输出数字人服务启用状态和 LiveTalking + MuseTalk 1.5、SoulX-FlashHead、IDOL、Emotalk 组件状态。

### `POST /avatar/init`

初始化实时 2D 数字人会话，复用 LiveTalking/MuseTalk avatar preparation 结果。

请求：

```json
{"session_id":"wangca","avatar_id":"musetalk_avatar1","stream_mode":"websocket"}
```

输出含 `stream_url`，例如 `/ws/avatar/wangca`。

### `POST /avatar/speak`

请求：

```json
{"session_id":"wangca","avatar_id":"musetalk_avatar1","audio_path":"/app/tts_audio/a.wav","emotion":"neutral"}
```

输出：

```json
{"status":"streaming","mode":"livetalking_musetalk","stream_url":"/ws/avatar/wangca","stream_mode":"websocket"}
```

### `WebSocket /ws/avatar/{session_id}`

实时推送数字人状态和帧。`frame` 事件中的 `data` 是 JPEG/PNG base64；`done.video_url` 可作为短片段 fallback。

### `POST /vision/generate`

请求：

```json
{
  "user_id": "wangca",
  "text": "你好",
  "emotion": "neutral",
  "mode": "flashhead_2d",
  "audio_url": "/audio/a.wav",
  "audio_urls": ["/audio/a.wav"],
  "image_path": "/app/digital_human_faces/face.jpg",
  "timeout_sec": 600
}
```

输出：

```json
{
  "status": "success",
  "message": "SoulX-FlashHead 2D 数字人视频生成成功。",
  "mode": "flashhead_2d",
  "enabled": true,
  "video_url": "/outputs/demo.mp4",
  "animation_data": {}
}
```

状态码：通常 `200`，模型不可用时返回 `status=unavailable` 或 fallback 信息；命令超时由 `timeout_sec` 控制，范围 `30s` 到 `7200s`。

### `GET /vision/tasks/{task_id}`

异步数字人任务轮询。输出 `ok/status/task_id/message/video_url/result`。任务不存在时 `ok=false,status=not_found`。

### `POST /vision/clone2d`

请求同 `/vision/generate`，直接走 2D FlashHead。

### `POST /vision/clone3d`

请求：

```json
{"input_path":"...","resume_path":"...","output_path":"...","render_mode":"","timeout_sec":600}
```

输出 `VisionResponse`。

### `POST /vision/drive3d`

请求：

```json
{"audio_path":"...","mesh_path":"...","output_path":"...","timeout_sec":600}
```

输出 `VisionResponse`。

## 静态与代理资源

- `GET /audio/{filename}`：nginx 代理到 speech service 的 TTS 音频文件。
- `GET /outputs/{filename}`：nginx 代理到 vision service 的数字人输出。
- `GET /vision/*`：nginx 代理到 vision service。
- `GET /static/*`：认知服务静态文件挂载。

## 外部传感器接入建议

现实设备优先调用 `POST /api/sensors/units/ingest`，不要调用聊天接口。设备可以每 1-5 秒推一次单点，也可以每 30-120 秒推一次 `series`。聊天请求仍可携带 `units` 字段，这适合测试或“用户说话时附带最近一次传感器快照”的场景。

推荐设备侧 payload：

```json
{
  "session_id": "wangca",
  "units": {
    "series": [
      {"timestamp": 1778820000, "heart_rate": 82, "respiration": 16, "body_temp": 36.8}
    ]
  },
  "metadata": {
    "device_id": "bedside-001",
    "firmware": "1.0.0"
  }
}
```

接入方只需要消费 `sensor_risk_context.final_sensor_risk` 和 `units_alerts`；是否回复、追问、健康建议、通知家属，仍由后续 LLM 决策中枢和 action executor 统一处理。
