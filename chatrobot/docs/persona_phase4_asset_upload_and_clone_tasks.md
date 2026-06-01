# Persona 第四阶段：上传素材与自动克隆任务

## 本阶段新增内容

### 新增表

在现有 `auth.db` 中新增：

- `voice_assets`
- `avatar_assets`

### 新增字段

#### `voice_assets`

- `id / voice_id`
- `user_id`
- `persona_id`
- `voice_name`
- `voice_provider`
- `source_audio_path`
- `source_filename`
- `source_content_type`
- `size_bytes`
- `generated_voice_path`
- `voice_config`
- `status`
- `error_message`
- `consent_confirmed`
- `created_at / updated_at`

#### `avatar_assets`

- `id / avatar_id`
- `user_id`
- `persona_id`
- `avatar_name`
- `avatar_provider`
- `source_image_path`
- `source_filename`
- `source_content_type`
- `size_bytes`
- `generated_avatar_path`
- `avatar_config`
- `avatar_preview_url`
- `status`
- `error_message`
- `consent_confirmed`
- `created_at / updated_at`

## 文件保存位置

上传文件默认保存在：

```text
runtime/data/users/{user_id}/personas/{persona_id}/
  voice/
    source/
    output/
  avatar/
    source/
    output/
    preview/
```

数据库只存路径、状态和元信息，不直接存二进制文件。

## 新增 API

### 上传

- `POST /api/personas/{persona_id}/voice/upload`
- `POST /api/personas/{persona_id}/avatar/upload`

都要求 `multipart/form-data`，并且必须带：

- `consent_confirmed=true`

如果不是 `true`，接口会拒绝上传并返回：

```text
必须确认已获得亲属授权后才能上传用于形象或音色克隆的素材。
```

### 状态查询

- `GET /api/personas/{persona_id}/voice/{voice_id}/status`
- `GET /api/personas/{persona_id}/avatar/{avatar_id}/status`
- `GET /api/personas/{persona_id}/assets`

### 预览

- `GET /api/personas/{persona_id}/avatar/{avatar_id}/preview`

### 现有 Persona API 的补充

- `GET /api/personas`
- `GET /api/personas/{persona_id}`

现在会继续返回 `voice_id / avatar_id` 及相关绑定字段。

## 状态流转

当前资源状态流转为：

```text
pending -> processing -> ready
pending -> processing -> failed
```

## 当前阶段是真实模型还是 mock

当前阶段优先实现的是“任务框架 + 可用绑定流程”：

- `voice` 任务使用 mock/placeholder 流程生成 `voice_config`
- `avatar` 任务使用 mock/placeholder 流程生成 `avatar_config`
- 任务完成后会自动绑定到 Persona

虽然任务本身是 mock，但绑定后的 Persona 资源不是纯占位：

- `voice` 资源会复用现有参考音频 TTS 克隆链路
- `avatar` 资源会复用现有数字人 `image_path` 驱动链路

所以 `ready` 后能直接参与聊天主流程。

## ready 后如何绑定到 Persona

当前实现采用自动绑定：

### voice `ready` 后

自动更新 Persona：

- `persona.voice_id = voice_id`
- `persona.voice_name = voice_name`
- `persona.voice_provider = voice_provider`
- `persona.voice_config = voice_config`

### avatar `ready` 后

自动更新 Persona：

- `persona.avatar_id = avatar_id`
- `persona.avatar_name = avatar_name`
- `persona.avatar_provider = avatar_provider`
- `persona.avatar_config = avatar_config`
- `persona.avatar_preview_url = avatar_preview_url`

## 聊天主流程如何使用新资源

聊天主流程保持不变：

1. 根据 `persona_id` 解析 Persona
2. LLM 注入 Persona prompt
3. TTS 使用：
   - `persona.voice_id`
   - `persona.voice_config.source_audio_path`
   - 缺失或失败则回退默认音色
4. 数字人使用：
   - `persona.avatar_id`
   - `persona.avatar_config.source_image_path`
   - 缺失或失败则回退默认数字人形象

## 如何测试

### 1. 上传音频样本

请求：

```http
POST /api/personas/{persona_id}/voice/upload
```

表单字段：

- `file`
- `voice_name`
- `voice_provider`
- `consent_confirmed=true`

然后轮询：

```http
GET /api/personas/{persona_id}/voice/{voice_id}/status
```

直到 `status=ready`。

### 2. 上传亲属照片

请求：

```http
POST /api/personas/{persona_id}/avatar/upload
```

表单字段：

- `file`
- `avatar_name`
- `avatar_provider`
- `consent_confirmed=true`

然后轮询：

```http
GET /api/personas/{persona_id}/avatar/{avatar_id}/status
```

直到 `status=ready`。

### 3. 查询资源列表

```http
GET /api/personas/{persona_id}/assets
```

### 4. 聊天时验证是否使用新资源

- 语音：
  - 看返回里的 `tts_voice_id / tts_voice_provider`
- 数字人：
  - 看返回里的 `digital_human_avatar_id / digital_human_avatar_provider`
  - 看 `digital_human` 或分段数字人事件里的 `avatar_id`

## 如何回退默认配置

- 清空 `persona.voice_id`：回退默认音色
- 清空 `persona.avatar_id`：回退默认数字人形象
- 如果上传任务失败：不会影响聊天主流程
- 如果已绑定资源在运行时失败：
  - TTS 自动回退默认音色
  - 数字人自动回退默认形象或至少保持文本/TTS 返回

## 授权确认字段

上传接口必须带：

- `consent_confirmed=true`

这是当前阶段的基础授权确认字段，用于显式记录用户已确认获得亲属授权。
