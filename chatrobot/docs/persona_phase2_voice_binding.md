# Persona 第二阶段：音色绑定

## 本阶段新增字段

在 Persona 中新增了以下音色绑定字段：

- `voice_id`
- `voice_name`
- `voice_provider`
- `voice_config`
- `updated_at`

当前 SQLite 存储会在启动时自动检查 `personas` 表，如果是第一阶段数据库，会自动补齐这些列，不需要额外引入迁移框架。

## 新增或修改的 API

- `GET /api/personas`
  - Persona 列表现在会返回 `voice_id / voice_name / voice_provider / voice_config`
- `GET /api/personas/{persona_id}`
  - Persona 详情现在会返回音色字段
- `PUT /api/personas/{persona_id}/voice`
  - 绑定或修改当前用户该 Persona 的音色
- `DELETE /api/personas/{persona_id}/voice`
  - 清空当前 Persona 的音色绑定，恢复默认 TTS 音色

请求示例：

```json
{
  "voice_id": "son_voice_001",
  "voice_name": "儿子音色",
  "voice_provider": "qwen3_tts",
  "voice_config": {}
}
```

## 聊天流程里 voice_id 如何传递到 TTS

1. 前端聊天请求可选携带 `persona_id`
2. 后端先按 `user_id + persona_id` 解析当前 Persona
3. Persona 对象进入 `ChatGraph` state
4. 回复文本生成后，`TTSAudioEventStreamer` 会读取：
   - 现有语音克隆配置
   - Persona 绑定音色
   - 默认音色
5. 当前优先级为：
   - 已启用的现有语音克隆
   - Persona 绑定音色
   - 系统默认音色
6. Persona 音色会透传到 `speech_service` 的 TTS 请求体：
   - `voice_id`
   - `voice_provider`
   - `voice_config`

## 没有 voice_id 时如何回退默认音色

- 如果没有传 `persona_id`，继续走原有默认聊天/TTS 逻辑
- 如果 Persona 存在但没有 `voice_id`，继续使用默认音色
- 如果 `voice_provider` 不受当前 TTS 服务支持，会直接回退默认音色
- 如果 `voice_id` 无效或 TTS 调用失败，认知层会记录日志并自动重试默认音色

## 如何手动测试

### 1. 儿子 Persona 使用儿子音色

1. 登录并创建一个 `relation_type=son` 的 Persona
2. 调用：

```http
PUT /api/personas/{persona_id}/voice
```

请求体：

```json
{
  "voice_id": "son_voice_001",
  "voice_name": "儿子音色",
  "voice_provider": "qwen3_tts",
  "voice_config": {}
}
```

3. 聊天时传该 `persona_id`
4. 检查返回结果里的：
   - `tts_mode`
   - `tts_voice_id`
   - `tts_voice_provider`
   - `tts_stream_metrics`

### 2. 孙子 Persona 使用孙子音色

1. 创建 `relation_type=grandson` 的 Persona
2. 绑定：

```json
{
  "voice_id": "grandson_voice_001",
  "voice_name": "孙子音色",
  "voice_provider": "qwen3_tts",
  "voice_config": {}
}
```

3. 使用该 `persona_id` 发起聊天
4. 对比返回的 `tts_voice_id` 应变成 `grandson_voice_001`

### 3. 恢复默认音色

调用：

```http
DELETE /api/personas/{persona_id}/voice
```

之后再次聊天，系统会回到默认音色。

## 日志与回退

当前日志会记录：

- 当前 `user_id`
- 当前 `persona_id`
- 请求的 `voice_id`
- 请求的 `voice_provider`
- 当前 TTS 实际生效模式
- 是否从 Persona 音色回退到了默认音色

日志中不会输出密钥、token 或完整私密音频路径。

## 当前阶段边界

- 当前阶段只支持“绑定已有音色 ID”
- 不支持音色克隆
- 不支持上传参考音频来训练新音色
- 不支持数字人形象切换
- 不支持亲属照片上传
- 不支持异步音色克隆任务
