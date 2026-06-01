# Persona 第三阶段：数字人形象绑定

## 本阶段新增字段

在 Persona 中新增了以下数字人形象绑定字段：

- `avatar_id`
- `avatar_name`
- `avatar_provider`
- `avatar_config`
- `avatar_preview_url`
- `updated_at`

当前 SQLite 存储会在启动时自动检查 `personas` 表，如果是前两阶段数据库，会自动补齐这些列，不需要额外引入迁移框架。

## 新增或修改的 API

- `GET /api/personas`
  - Persona 列表现在会返回 `avatar_id / avatar_name / avatar_provider / avatar_preview_url`
- `GET /api/personas/{persona_id}`
  - Persona 详情现在会返回完整数字人形象字段
- `PUT /api/personas/{persona_id}/avatar`
  - 绑定或修改当前用户该 Persona 的数字人形象
- `DELETE /api/personas/{persona_id}/avatar`
  - 清空当前 Persona 的数字人形象绑定，恢复默认数字人形象

请求示例：

```json
{
  "avatar_id": "son_avatar_001",
  "avatar_name": "儿子形象",
  "avatar_provider": "musetalk",
  "avatar_config": {},
  "avatar_preview_url": "/static/personas/son_avatar_001/preview.png"
}
```

## 聊天流程里 avatar_id 如何传递到数字人服务

1. 前端聊天请求可选携带 `persona_id`
2. 后端先按 `user_id + persona_id` 解析当前 Persona
3. Persona 对象进入 `ChatGraph` state
4. 回复文本和 TTS 音频准备好后，数字人链路会读取：
   - 当前会话已上传的人脸参考图
   - Persona 绑定的 `avatar_id / avatar_provider / avatar_config`
   - 系统默认数字人形象
5. 当前优先级为：
   - 已上传的人脸参考图
   - Persona 绑定数字人形象
   - 系统默认数字人形象
6. Persona 数字人形象会透传到数字人请求体：
   - `avatar_id`
   - `avatar_provider`
   - `avatar_config`

## 没有 avatar_id 时如何回退默认数字人形象

- 如果没有传 `persona_id`，继续走原有默认聊天/数字人逻辑
- 如果 Persona 存在但没有 `avatar_id`，继续使用默认数字人形象
- 如果 `avatar_provider` 不受当前数字人服务支持，会直接忽略该 Persona 形象绑定并回到默认模式
- 如果 `avatar_id` 无效导致请求失败：
  - 分段数字人模式会在本轮后续片段中切回默认形象
  - 整视频数字人模式会自动重试默认形象

## 数字人服务失败时如何保证文本/TTS 不受影响

- 数字人生成发生在文本回复和 TTS 之后
- 即使数字人服务失败，也不会让聊天文本和 TTS 音频主链路崩溃
- 返回结果中仍然会保留文本与音频结果
- 数字人结果会以：
  - `digital_human.ok=false`
  - 或 `avatar_fallback=true`
  的方式对外体现

## 如何手动测试

### 1. 儿子 Persona 使用儿子形象

1. 登录并创建一个 `relation_type=son` 的 Persona
2. 调用：

```http
PUT /api/personas/{persona_id}/avatar
```

请求体：

```json
{
  "avatar_id": "son_avatar_001",
  "avatar_name": "儿子形象",
  "avatar_provider": "flashhead",
  "avatar_config": {},
  "avatar_preview_url": "/static/personas/son_avatar_001/preview.png"
}
```

3. 聊天时传该 `persona_id`
4. 检查返回结果里的：
   - `digital_human_avatar_id`
   - `digital_human_avatar_provider`
   - `digital_human`
   - 分段事件里的 `avatar_id / avatar_provider`

### 2. 孙子 Persona 使用孙子形象

1. 创建 `relation_type=grandson` 的 Persona
2. 绑定：

```json
{
  "avatar_id": "grandson_avatar_001",
  "avatar_name": "孙子形象",
  "avatar_provider": "musetalk",
  "avatar_config": {},
  "avatar_preview_url": "/static/personas/grandson_avatar_001/preview.png"
}
```

3. 使用该 `persona_id` 发起聊天
4. 对比返回的 `digital_human_avatar_id` 应变成 `grandson_avatar_001`

### 3. 恢复默认数字人形象

调用：

```http
DELETE /api/personas/{persona_id}/avatar
```

之后再次聊天，系统会回到默认数字人形象。

## 日志与回退

当前日志会记录：

- 当前 `user_id`
- 当前 `persona_id`
- 请求的 `avatar_id`
- 请求的 `avatar_provider`
- 当前数字人实际生效模式
- 是否从 Persona 形象回退到了默认形象

日志中不会输出敏感密钥或完整私密图片路径。

## 当前阶段边界

- 当前阶段只支持“绑定已有数字人形象 ID”
- 不支持形象克隆
- 不支持上传亲属照片来训练新形象
- 不支持异步形象克隆任务
- 不改音色克隆能力
