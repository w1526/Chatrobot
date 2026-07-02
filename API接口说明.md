# 聊天机器人 API 接口说明
112 - 149行更新
本文档说明 ChatRobot 前端/外部设备常用接口。默认认知服务地址为 `http://<host>:8002`，经前端 Nginx 访问时路径保持一致，例如 `/api/chat/text/stream`。

## 1. 通用约定

| 项目 | 说明 |
|---|---|
| 数据格式 | JSON 接口使用 `application/json`；文件上传使用 `multipart/form-data` |
| 流式响应 | 聊天流返回 `application/x-ndjson; charset=utf-8`，每行一个 JSON 事件 |
| 鉴权方式 | 网页登录账号可使用 `Authorization: Bearer <access_token>`；设备侧只使用统一字段名 `secretKey`，可放在请求头、JSON body、multipart form 或 query |
| 会话字段 | 设备侧使用 `person_id` 表示当前老人/用户归属；兼容字段 `session_id` 第一阶段等同于 `person_id` |
| 常见状态码 | `200` 成功；`400` 参数或文件不符合要求；`401` 未登录；`422` 请求体格式错误；`500` 服务异常 |

## 2. 认证接口

### 2.1 获取认证配置

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/auth/config` |
| 接口描述 | 查询当前是否启用登录鉴权 |
| 请求方式 | `GET` |
| 内容类型 | 无 |
| 是否鉴权 | 否 |

**响应参数**

| 参数 | 数据类型 | 说明 |
|---|---|---|
| `ok` | Boolean | 是否成功 |
| `auth_enabled` | Boolean | 是否启用鉴权 |
| `allow_anonymous` | Boolean | 是否允许匿名访问 |
| `password_min_length` | Integer | 密码最小长度 |

**示例**

```http
GET /api/auth/config HTTP/1.1
Host: 127.0.0.1:8002
```

```json
{
  "ok": true,
  "auth_enabled": true,
  "allow_anonymous": false,
  "password_min_length": 6
}
```

### 2.2 用户注册/登录

| 项目 | 注册 | 登录 |
|---|---|---|
| 接口名称 | `/api/auth/register` | `/api/auth/login` |
| 接口描述 | 创建用户并返回访问令牌 | 校验账号密码并返回访问令牌 |
| 请求方式 | `POST` | `POST` |
| 内容类型 | `application/json` | `application/json` |
| 是否鉴权 | 否 | 否 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `username` | String | 是 | 用户名 |
| `password` | String | 是 | 密码 |
| `display_name` | String | 注册时可选 | 显示名称 |

**响应参数**

| 参数 | 数据类型 | 说明 |
|---|---|---|
| `ok` | Boolean | 是否成功 |
| `token_type` | String | 固定为 `bearer` |
| `access_token` | String | 后续接口使用的令牌 |
| `expires_at` | Integer | 令牌过期时间戳 |
| `user` | Object | 用户信息 |

**示例**

```json
{
  "username": "wangca",
  "password": "123456",
  "display_name": "旺财"
}
```

```json
{
  "ok": true,
  "token_type": "bearer",
  "access_token": "eyJ...",
  "expires_at": 1770000000,
  "user": {
    "id": "user_xxx",
    "username": "wangca",
    "display_name": "旺财",
    "status": "active"
  }
}
```

### 2.3 当前用户与退出

| 接口名称 | 请求方式 | 是否鉴权 | 说明 |
|---|---|---|---|
| `/api/auth/me` | `GET` | 是 | 查询当前登录用户 |
| `/api/auth/logout` | `POST` | 是 | 注销当前令牌 |

### 2.4 设备初始化与业务后端签发会话令牌

音箱端不直接调用注册/登录。音箱端可调用 `/api/device/session/init`，用 `deviceSn + secretKey + person_id` 初始化会话；也可以可选传入 `role_id`/`persona_id` 作为该 `deviceSn + person_id` 的默认角色，后续聊天、TTS、音频请求未显式传角色时会使用该默认角色。`secretKey` 校验通过后即可访问后续带 `person_id` 的聊天、音频上传和图片素材上传接口。设备侧只使用统一字段名 `secretKey` 鉴权，可放在请求头、JSON body、multipart form 或 query；后端只校验该值是否与 `DEVICE_SECRET_KEY` 一致，一致即放行。初始化请求的 `secretKey`、后续请求的 `secretKey`、服务端 `DEVICE_SECRET_KEY` 和初始化响应兼容字段 `access_token` 是同一个值。`deviceSn` 保留为设备标识和排查字段，但不参与放行判断。如果由业务后端统一代签短期 token，也可以使用下面的服务端签发接口。

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/auth/person-token` |
| 接口描述 | 为指定老人会话签发 ChatRobot 短期访问令牌 |
| 请求方式 | `POST` |
| 内容类型 | `application/json` |
| 请求头 | `X-ChatRobot-Service-Token: <CHATROBOT_SERVICE_TOKEN>` |
| 是否鉴权 | 服务密钥鉴权 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `person_id` | String | 是 | 业务后端传入老人/用户长期归属 ID，推荐 `{tenantId}:{personUid}` |
| `display_name` | String | 否 | 老人或设备侧展示名 |
| `ttl_seconds` | Integer | 否 | 令牌有效期，最短 300 秒，最长不超过服务默认登录有效期 |

**响应示例**

```json
{
  "ok": true,
  "token_type": "bearer",
  "access_token": "eyJ...",
  "expires_at": 1770000000,
  "user": {
    "id": "10086:elder_001",
    "username": "10086:elder_001",
    "display_name": "张阿姨",
    "status": "active"
  }
}
```

## 3. 聊天接口

### 3.1 文本聊天流式接口

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/chat/text/stream` |
| 接口描述 | 输入文本，流式返回机器人回复、TTS 音频、数字人事件等 |
| 使用说明 | 前端主要使用该接口；响应为 NDJSON，每行一个事件 |
| QPS 限制 | 无固定限制，建议同一 `session_id` 串行发送 |
| 是否鉴权 | 启用鉴权时需要 |

**请求**

| 项目 | 内容 |
|---|---|
| 请求方式 | `POST` |
| 内容类型 | `application/json` |

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `session_id` | String | 否 | 会话 ID，默认 `default` |
| `text` | String | 是 | 用户输入文本 |
| `units` | Object | 否 | 传感器数据，如心率、体温、呼吸等 |

**响应事件**

| 事件类型 | 说明 |
|---|---|
| `state` | 前端状态变化 |
| `token` | 回复文本增量 |
| `tts_segment_start` | TTS 分段开始 |
| `audio_meta` | PCM 音频元信息 |
| `audio_chunk` | base64 编码的音频片段 |
| `digital_human_*` | 数字人生成/播放相关事件 |
| `done` | 本轮回复完成，包含最终文本和链路信息 |

**示例**

```http
POST /api/chat/text/stream HTTP/1.1
Host: 127.0.0.1:8002
secretKey: <secretKey>
Content-Type: application/json
```

```json
{
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "person_id": "debug:local_device_001",
  "text": "今天成都天气怎么样？"
}
```

```json
{"type":"token","text":"今天"}
{"type":"token","text":"成都天气..."}
{"type":"done","session_id":"wangca","user_text":"今天成都天气怎么样？","response":"今天成都...","intent":"weather_query","model_name":"Qwen/Qwen2.5-32B-Instruct","prompt_tokens":8,"completion_tokens":16,"latency_ms":1235,"token_usage_source":"estimated","node_timings":[],"pipeline_wall_ms":1234.56}
```

### 3.2 文本聊天同步接口

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/chat/text` |
| 接口描述 | 输入文本，一次性返回完整机器人回复 |
| 请求方式 | `POST` |
| 内容类型 | `application/json` |
| 是否鉴权 | 启用鉴权时需要 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `session_id` | String | 否 | 会话 ID |
| `text` | String | 是 | 用户输入文本 |
| `units` | Object | 否 | 传感器数据 |

**主要响应参数**

| 参数 | 数据类型 | 说明 |
|---|---|---|
| `session_id` | String | 会话 ID |
| `user_text` | String | 实际进入对话链路的文本 |
| `response` | String | 机器人最终回复 |
| `intent` | String | 意图识别结果 |
| `slots` | Object | 结构化槽位 |
| `memory_retrieved` | Object | 检索到的长期记忆 |
| `action_result` | Any | 工具/动作执行结果 |
| `tts_audio_urls` | Array | 生成的语音地址 |
| `digital_human` | Object | 数字人结果 |
| `node_timings` | Array | 各节点耗时 |

### 3.3 音频聊天流式接口

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/chat/audio/stream` |
| 接口描述 | 上传一段完整音频，先返回转写文本，再流式返回聊天结果 |
| 使用说明 | 适合按住说话或录完一整句后提交 |
| 请求方式 | `POST` |
| 内容类型 | `multipart/form-data` |
| 是否鉴权 | 启用鉴权时需要 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 音频文件，前端通常为 `record.webm` |
| `session_id` | String | 否 | 会话 ID |

**响应说明**

首行通常为转写结果：

```json
{"type":"transcript","user_text":"你好，今天天气怎么样？","is_final":true}
```

后续事件与 `/api/chat/text/stream` 一致。

### 3.4 音频分片接口

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/chat/audio/chunk` |
| 接口描述 | 接收前端 VAD 音频分片；最终片段触发 ASR 和聊天流 |
| 使用说明 | 非最终片段只返回录音状态，`is_final=true` 时才执行完整对话 |
| 请求方式 | `POST` |
| 内容类型 | `multipart/form-data` |
| 是否鉴权 | 启用鉴权时需要 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 音频片段 |
| `session_id` | String | 否 | 会话 ID |
| `chunk_id` | Integer | 否 | 分片序号 |
| `is_final` | Boolean | 否 | 是否最后一个片段 |

**非最终片段响应**

```json
{
  "type": "partial_transcript",
  "user_text": "",
  "chunk_id": 1,
  "is_final": false,
  "asr_skipped": true
}
```

**最终片段响应**

返回 NDJSON，先输出 `transcript`，随后输出聊天流事件。

### 3.5 音频聊天同步接口

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/chat/audio` |
| 接口描述 | 上传完整音频，一次性返回聊天结果 |
| 请求方式 | `POST` |
| 内容类型 | `multipart/form-data` |
| 是否鉴权 | 启用鉴权时需要 |

请求字段与 `/api/chat/audio/stream` 相同，响应结构与 `/api/chat/text` 基本一致，额外包含 ASR 相关耗时。

## 4. 记忆接口

| 接口名称 | 请求方式 | 内容类型 | 说明 |
|---|---|---|---|
| `/api/memory/health` | `GET` | 无 | 查询长期记忆后端状态 |
| `/api/memory/list?user_id=<id>&limit=50` | `GET` | 无 | 查询用户记忆列表 |
| `/api/memory/search` | `POST` | JSON | 按文本检索长期记忆 |
| `/api/memory/clear` | `POST` | JSON | 清空指定用户长期记忆 |
| `/api/memory/cleanup` | `POST` | JSON | 清理重复或低质量记忆 |
| `/api/memory/{memory_id}?user_id=<id>` | `DELETE` | 无 | 删除指定记忆 |

**常用请求示例**

```json
{
  "user_id": "wangca",
  "query": "我喜欢什么音乐？",
  "top_k": 5
}
```

**常用响应示例**

```json
{
  "ok": true,
  "user_id": "wangca",
  "count": 1,
  "items": [
    {
      "id": "mem_xxx",
      "memory": "用户喜欢舒缓音乐"
    }
  ]
}
```

## 5. 提醒接口

| 接口名称 | 请求方式 | 参数 | 说明 |
|---|---|---|---|
| `/api/reminders/list` | `GET` | `session_id` 或 `user_id` | 查询当前用户提醒列表 |
| `/api/reminders/poll` | `GET` | `session_id` 或 `user_id` | 轮询到期提醒，返回是否需要播报 |

**响应示例**

```json
{
  "ok": true,
  "items": [],
  "should_speak": false
}
```

## 6. 传感器接口

### 6.1 UniTS 风险数据接入

| 项目 | 内容 |
|---|---|
| 接口名称 | `/api/sensors/units/ingest` |
| 接口描述 | 接入心率、呼吸、体温等边缘传感器数据，只计算风险，不触发聊天 |
| 请求方式 | `POST` |
| 内容类型 | `application/json` |
| 是否鉴权 | 启用鉴权时需要 |

**请求参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `session_id` | String | 否 | 会话 ID |
| `units` | Object | 是 | 传感器数据，可包含单点或 `series` 时间序列 |
| `metadata` | Object | 否 | 设备编号等附加信息 |

**支持字段别名**

| 指标 | 字段名 |
|---|---|
| 心率 | `heart_rate`、`hr`、`pulse`、`bpm` |
| 呼吸 | `respiration`、`respiratory_rate`、`breathing_rate`、`rr` |
| 体温 | `body_temp`、`temperature`、`temp`、`body_temperature` |

**示例**

```json
{
  "session_id": "wangca",
  "units": {
    "heart_rate": 142,
    "respiration": 33,
    "body_temp": 39.2
  },
  "metadata": {
    "device_id": "edge-001"
  }
}
```

```json
{
  "ok": true,
  "session_id": "wangca",
  "risk_level": "high",
  "sensor_risk_context": {},
  "units_alerts": [],
  "elapsed_ms": 1.2
}
```

## 7. 音色接口

| 接口名称 | 请求方式 | 内容类型 | 说明 |
|---|---|---|---|
| `/api/tts/voice/upload` | `POST` | `multipart/form-data` | 上传当前会话的参考音频 |
| `/api/tts/voice/status?session_id=<id>` | `GET` | 无 | 查询是否启用自定义音色 |
| `/api/tts/voice/reset` | `POST` | JSON | 切回默认音色 |

**上传参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 参考音频，支持 wav/mp3/flac/m4a/webm/ogg/mp4；webm/ogg/mp4 会转码为 wav 保存 |
| `session_id` | String | 否 | 会话 ID |
| `ref_text` | String | 否 | 参考音频文字 |

**响应示例**

```json
{
  "ok": true,
  "voice_id": "voice_xxx",
  "session_id": "wangca",
  "filename": "ref.wav",
  "duration_sec": 12.3,
  "source_format": ".webm",
  "stored_format": ".wav",
  "transcoded": true
}
```

## 8. 数字人照片接口

| 接口名称 | 请求方式 | 内容类型 | 说明 |
|---|---|---|---|
| `/api/digital-human/face/upload` | `POST` | `multipart/form-data` | 上传真人参考照片 |
| `/api/digital-human/face/status?session_id=<id>` | `GET` | 无 | 查询当前照片状态 |
| `/api/digital-human/face/reset` | `POST` | JSON | 切回默认参考图 |
| `/api/digital-human/face/file/{face_id}` | `GET` | 无 | 预览已上传图片 |

**上传参数**

| 参数 | 数据类型 | 是否必填 | 说明 |
|---|---|---|---|
| `file` | File | 是 | 图片，支持 jpg/png/webp，默认最大 8MB |
| `session_id` | String | 否 | 会话 ID |

**响应示例**

```json
{
  "ok": true,
  "face_id": "face_xxx",
  "session_id": "wangca",
  "image_url": "/api/digital-human/face/file/face_xxx"
}
```

## 9. 健康检查与前端契约

| 接口名称 | 请求方式 | 说明 |
|---|---|---|
| `/health` | `GET` | 聚合认知服务、LLM、ASR、情绪识别、记忆、检索等状态 |
| `/api/frontend/contract` | `GET` | 返回前端可用传输方式、流事件类型和错误码 |

## 10. 常见错误

| 错误 | 说明 | 建议处理 |
|---|---|---|
| `authentication_required` | 未登录或令牌无效 | 重新登录并携带 `Authorization` |
| `invalid_credentials` | 用户名或密码错误 | 检查账号密码 |
| `vad_no_speech` | 未检测到有效语音 | 提示用户重新录音 |
| `unsupported_audio_format` | 音频格式不支持 | 使用 wav/mp3/flac/m4a 或前端默认 webm |
| `reference_audio_too_large` | 参考音频过大 | 压缩或裁剪音频 |
| `unsupported_face_image_format` | 图片格式不支持 | 使用 jpg/png/webp |
| `face_image_not_found` | 图片文件不存在 | 重新上传或刷新状态 |
