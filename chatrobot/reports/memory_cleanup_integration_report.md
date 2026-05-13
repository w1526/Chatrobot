# 自动无用记忆清理接入报告

## 实现内容

- 在 LangGraph 主流程中新增 `memory_cleanup` 节点，位于 `memory_writer` 之后。
- 新增后端接口 `POST /api/memory/cleanup`，支持：
  - `dry_run: true` 只返回候选，不删除；
  - `dry_run: false` 执行自动清理。
- 流式聊天 `done` 事件和普通聊天返回体均增加：
  - `memory_cleanup`
  - `memory_cleanup_status`
- 前端右侧“无用记忆清理”卡片改为展示真实后端结果。
- `/api/graph/nodes` 与 `/api/nodes/memory_cleanup` 支持该节点调试。

## 清理策略

- 自动删除：
  - 低价值记忆，例如“好的”“嗯”“测试记忆”等；
  - 精确重复记忆，只删除后出现的重复项。
- 默认不自动删除：
  - 偏好冲突记忆，例如“用户喜欢苹果”和“用户不喜欢苹果”。
  - 冲突会返回到 `conflicts`，用于 UI 或人工确认。

## 配置项

- `MEMORY_CLEANUP_ENABLED=1`
- `MEMORY_CLEANUP_MAX_SCAN=200`
- `MEMORY_CLEANUP_MAX_DELETE=20`
- `MEMORY_CLEANUP_DELETE_CONFLICTS=0`

## 测试结果

- `python3 -m py_compile cognitive_module/main.py cognitive_module/tests/test_memory_cleanup.py tests/test_memory.py`：通过
- `python3 -m unittest cognitive_module.tests.test_memory_cleanup`：3 个测试通过
- `python3 -m unittest cognitive_module.tests.test_tts_streaming_voice cognitive_module.tests.test_memory_cleanup`：16 个测试通过
- `python3 -m pytest tests/test_memory.py`：41 个测试通过
- `node -e "...new vm.Script(script)..."`：前端脚本语法通过
- `docker compose config`：通过

本地测试环境中 Redis / sentence_transformers 仍会出现既有降级日志，测试使用项目已有 fallback，不影响本次清理功能验证。
