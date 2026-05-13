# Intent / Memory Boundary Fix Report

## 1. 问题根因

- `utterance_type` 之前没有稳定地区分 `statement` 和 `request`，导致“我比较喜欢舒缓的音乐吧”这类偏好陈述被误路由到 `music_request`。
- `pending_clarification` 的处理里，旧的 `music_request` 会把新的偏好陈述继续当成补槽输入，造成追问循环。
- `memory_update` 没有作为优先路由，长期记忆写入被动作执行链路抢走了。

## 2. 修改文件

- `cognitive_module/main.py`
- `memory/memory_extractor.py`
- `tests/test_memory.py`
- `cognitive_module/requirements.txt`
- `docker-compose.yml`
- `.env.example`

## 3. 核心函数

- `classify_utterance_type` 的能力已并入 `_detect_utterance_type`
- `resolve_pending_clarification`
- `detect_memory_update` 的能力已并入 `_detect_utterance_type`
- `memory_extractor.extract`
- `route_after_intent_slot` 的能力已并入 `ChatGraph._intent_slot_node`

## 4. `utterance_type`

- `statement`: 陈述事实 / 偏好 / 习惯，优先写记忆
- `request`: 明确动作请求，进入执行链路
- `answer`: 对上一轮 clarification 的补槽回答
- `cancel`: 取消任务
- `greeting`: 问候
- `unknown`: 未识别

## 5. 边界规则

- `memory_update / preference_statement` 优先写长期记忆，不进入播放 / 推荐动作
- `music_request` 只在存在明显动作触发词时成立
- `statement` 遇到 pending clarification 时，会取消旧 pending 并转写记忆
- `answer` 只在补槽语境下生效

## 6. 测试结果

- `python3 -m py_compile cognitive_module/main.py memory/*.py tests/test_memory.py` ✅
- `python3 -m pytest tests/test_memory.py -q` ✅ `9 passed`

## 7. 当前仍为占位的服务

- MCP 内容服务仍以现有实现为主，部分能力仍是外部搜索/模拟封装
- TTS / ASR / 数字人等链路未在本次中重做

## 8. 诊断方式

- 调用 `POST /api/graph/diagnose`
- 查看返回里的：
  - `utterance_type`
  - `intent`
  - `should_write_memory`
  - `should_execute_action`
  - `requires_clarification`
  - `pending_before / pending_after`
  - `memory_candidates`
  - `route`
  - `final_response`

## 9. 记忆接口一致性

- 记忆类 API 在单用户模式下统一通过 `resolve_session_id` 归一化 user id，避免“写到主用户、查原始 session_id 为空”的假阴性。

## 10. 复现与验证

1. 发送：`我现在住在上海，平时喜欢散散步，听听音乐`
2. 预期：`statement`，写入长期记忆，不进入 `music_request`
3. 发送：`我比较喜欢舒缓的音乐吧`
4. 预期：`statement`，写入偏好记忆，不再追问音乐风格
5. 再问：`我喜欢什么类型的音乐？`
6. 预期：召回 `用户比较喜欢舒缓的音乐`
