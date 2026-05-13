# 长期记忆诊断与修复报告

## 1. 根因
- 生产容器里 `redisvl` 缺失，`LocalMem0Service` 初始化失败，系统退化到 `FallbackMemoryService`。
- `FallbackMemoryService` 只保存在进程内，重启后丢失，所以看起来“有记忆”，其实不是持久化长期记忆。
- 早期意图识别里，`"你好，我是王大爷"` 这类输入会被 `greeting` 吃掉，姓名事实没有稳定进入长期记忆。
- 偏好抽取里有一次归一化过强的问题，曾把“听川剧 / 听音乐”削弱掉；已修正为保留语义主干。

## 2. 断点
- `cognitive_module/main.py`
  - `_write_memory_maybe_async`
  - `_memory_retriever_node`
  - `/api/memory/health`
  - `/api/memory/write_test`
- `memory/memory_extractor.py`
  - 偏好归一化逻辑
- `memory/redis_vector_store.py`
  - Redis 向量写入/检索

## 3. 修改文件
- `cognitive_module/main.py`
- `memory/memory_extractor.py`
- `memory/redis_vector_store.py`
- `memory/local_mem0_service.py`
- `cognitive_module/requirements.txt`
- `docker-compose.yml`
- `.env.example`
- `tests/test_memory.py`

## 4. 新增/增强接口
- `GET /api/memory/health`
- `POST /api/memory/write_test`
- `GET /api/memory/list?user_id=...`
- `POST /api/memory/search`
- `POST /api/memory/clear`
- `POST /api/graph/diagnose`

## 5. 健康检查输出
- `ok: true`
- `mode: redis_vector`
- `degraded: false`
- `write_enabled: true`
- `retrieve_enabled: true`
- `embedding.provider: fake`（测试态）

## 6. 写入/检索验证结果
- `write_test` 对 `我现在住在上海，平时喜欢散步，也喜欢听舒缓的音乐。`
  - 抽取到：
    - `用户现在住在上海`
    - `用户平时喜欢散步`
    - `用户喜欢听舒缓的音乐`
- `list` 可列出上述长期记忆
- `search` 对“我住在哪里？”和“我喜欢什么？”均可召回对应长期记忆

## 7. 主链路验证结果
- `statement -> memory_writer -> response_generator` 路由已恢复
- `memory_retrieved` 已进入 prompt
- `pytest tests/test_memory.py -q` 结果：`11 passed`

## 8. 重启验证
- 代码层已接入 Redis 持久化后端，理论上重启不丢失
- 本次沙箱未做真实端口级 curl 烟测；已用测试链路验证写入、检索、路由和接口形状

## 9. 仍然存在的限制
- 真实 Redis / 容器级重启烟测未在当前沙箱里完成
- DashScope / 本地模型切换仍依赖部署环境配置
