# Persona 第一阶段：角色配置打通

## 本次新增文件

- `cognitive_module/services/persona_service.py`
- `tests/test_persona.py`
- `docs/persona_phase1_role_config.md`

## 本次修改文件

- `cognitive_module/auth/store.py`
- `cognitive_module/api/routes.py`
- `cognitive_module/main.py`
- `cognitive_module/orchestration/chat_graph.py`
- `frontend/src/services/api.ts`
- `frontend/src/hooks/useChatRobot.ts`
- `frontend/src/pages/ChatPage.tsx`
- `frontend/src/styles/app.css`
- `frontend/src/types.ts`
- `tests/test_auth.py`

## 新增 API

- `GET /api/personas`
  获取当前登录用户 Persona 列表，并返回当前生效角色与系统回退角色信息。
- `POST /api/personas`
  为当前登录用户创建 Persona。
- `GET /api/personas/{persona_id}`
  获取当前用户下指定 Persona 详情。
- `PUT /api/personas/{persona_id}`
  修改当前用户下指定 Persona。
- `DELETE /api/personas/{persona_id}`
  软删除/禁用当前用户下指定 Persona。
- `POST /api/personas/{persona_id}/activate`
  将指定 Persona 设置为当前用户默认 Persona。

## 聊天流程里 Persona 如何加载

1. 前端文本/语音请求可选携带 `persona_id`。
2. 路由层先根据当前登录用户 `user_id` 调用 `persona_service.resolve_chat_persona(...)`。
3. 如果显式传了 `persona_id`，只允许在 `user_id + persona_id` 双条件命中时使用。
4. 如果没有传 `persona_id`，优先取当前用户默认 Persona。
5. 如果当前用户没有任何启用中的 Persona，则自动回退到系统内置“普通助手”。
6. 路由把解析后的 Persona 传入 `ChatGraph` 初始 state。
7. `ChatGraph._build_prompt()` 在进入 LLM 回复前注入 Persona 设定，不改 ASR、TTS、数字人、记忆、异常检测核心逻辑。

## 如何测试“儿子/孙子角色”的 prompt 注入

1. 登录后调用 `POST /api/personas` 创建角色，例如：
   - `relation_type=son`
   - `display_name=儿子`
   - `user_call=爸`
   - `prompt_style=像儿子一样亲切、自然、会主动关心日常起居`
2. 聊天时调用 `POST /api/chat/text/stream` 或前端聊天页，下发该 `persona_id`。
3. 观察返回结果中的：
   - `persona`
   - `persona_source`
4. 如需白盒验证，可查看 `ChatGraph._build_prompt()` 生成的 prompt，其中会注入：
   - 角色展示名
   - 关系类型
   - 对用户称呼
   - 自称
   - 说话风格
   - “不要声称自己就是现实中的亲属本人”等约束

## 如何回退到原有普通助手模式

- 前端聊天页角色下拉框选择“普通助手（系统默认）”。
- 或聊天请求里不传 `persona_id`，且当前用户没有启用中的 Persona。
- 或将现有 Persona 禁用/删除后继续聊天，系统会自动回退到内置普通助手配置，不会让聊天接口崩溃。

## 本次实现边界

- 只做角色配置、角色查询、角色切换、聊天 prompt 注入。
- 没有改动音色克隆、形象克隆、素材上传、异步任务、TTS voice_id、数字人 avatar_id 切换。
- TTS 和数字人仍走现有默认配置。
