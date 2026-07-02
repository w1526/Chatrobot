# 音箱端声纹唤醒 WebSocket 对接说明

本文档说明音箱端如何接入 ChatRobot 的本轮唤醒人锁定语音网关。该接口用于音箱开机后持续上传环境音频，由服务端完成唤醒词、声纹锁定、ASR 和聊天流程转发。

不要在文档中写入 secretKey 的真实值。设备侧应通过安全配置下发 secretKey，并在请求时放入 WebSocket 握手 JSON 或 HTTPS Header。

## 接口概览

| 用途 | 方法 | 地址 |
| --- | --- | --- |
| 查询能力 | GET | `/api/device/audio/capabilities` |
| 重置会话 | POST | `/api/device/audio/reset` |
| 连续音频流 | WebSocket | `/ws/device/audio` |

## 音频格式

- 采样率：16000 Hz
- 声道：1
- 编码：`pcm_s16le`
- 帧长：20 ms
- 每帧采样点：320
- 每帧字节数：640

音箱端开机后可以保持 WebSocket 连接，并持续发送 640 字节 PCM 帧。服务端只会在识别到唤醒词并锁定当前唤醒人的声纹后，才把后续通过声纹校验的 ASR 文本送入 ChatRobot 对话流程。

## WebSocket 握手

连接成功后，第一条消息必须是 JSON 文本：

```json
{
  "type": "hello",
  "person_id": "elder_001",
  "device_id": "speaker-001",
  "client_turn_id": "123",
  "secretKey": "<由设备安全配置提供>"
}
```

服务端返回：

```json
{
  "type": "status",
  "payload": {
    "ready": true,
    "person_id": "elder_001",
    "voice_state": "standby",
    "speaker_gate_enabled": true
  }
}
```

## 音频帧上传

握手完成后，音箱端直接发送二进制 WebSocket 消息，每条消息为一帧 640 字节的 PCM 数据。不要把 PCM 数据包成 JSON 或 base64。

服务端状态逻辑：

- `standby`：持续监听唤醒词。
- `wake_hit`：检测到唤醒词，开始锁定本轮唤醒人。
- `listening`：只接受本轮唤醒人的后续语音。
- `speaker_reject`：检测到非唤醒人、回声、太短或太安静的语音，服务端静默，不进入聊天流程。
- `speaker_pass`：通过声纹门控，可能继续 ASR 或已经转入聊天流程。

## 设备控制消息

音箱端可以发送 JSON 文本消息调整状态：

```json
{"type": "tts_state", "speaking": true}
```

用于告诉服务端当前音箱正在播报 TTS。此时只有本轮唤醒人的打断指令会触发 `cancel_generation`。

```json
{"type": "speaker_gate", "enabled": true}
```

用于临时开启或关闭声纹门控，默认应保持开启。

```json
{"type": "reset"}
```

用于清空当前连接的音频缓存和本轮唤醒人锁定状态。

## 服务端事件

服务端通过 JSON 文本消息下发事件。常见事件：

| 事件 | 含义 |
| --- | --- |
| `status` | 连接、门控或会话状态 |
| `wake_hit` | 命中唤醒词 |
| `speech_start` | 检测到语音开始 |
| `speech_end` | 检测到语音结束 |
| `asr_final` | 通过门控后的最终 ASR 文本 |
| `speaker_pass` | 当前语音通过声纹/语义门控 |
| `speaker_reject` | 当前语音被静默拒绝 |
| `user_command` | 文本已经送入 ChatRobot 主流程 |
| `cancel_generation` | 本轮唤醒人要求打断播报 |
| `state` / `token` / `audio_chunk` / `done` | ChatRobot 原有流式对话事件 |
| `error` | 错误事件 |

`speaker_reject` 示例：

```json
{
  "type": "speaker_reject",
  "utterance_id": "b9f3...",
  "payload": {
    "accepted": false,
    "reason": "speaker_reject",
    "state": "listening",
    "speaker_score": 0.12
  }
}
```

## HTTP Reset

设备或网关可以在断线重连、用户切换、声纹状态异常时调用：

```http
POST /api/device/audio/reset
Content-Type: application/json
```

```json
{
  "person_id": "elder_001",
  "secretKey": "<由设备安全配置提供>"
}
```

成功返回：

```json
{
  "ok": true,
  "person_id": "elder_001",
  "voice_state": "standby"
}
```

## 能力查询

音箱端启动时可以先调用：

```http
GET /api/device/audio/capabilities
```

该接口返回 WebSocket 地址、音频格式、默认唤醒词、事件列表和声纹门控能力。音箱端应以返回值为准配置帧长和采样率。
