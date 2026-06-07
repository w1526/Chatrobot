# ScopeMem 长期记忆迁移说明

日期：2026-06-03

## 结论

这次改动把 ChatRobot 的长期记忆默认后端从 Mem0 切换为 ScopeMem，并保留原有对外 API 形态：

- `GET /api/memory/health`
- `GET /api/memory/list`
- `POST /api/memory/search`
- `POST /api/chat/text`
- `POST /api/chat/text/stream`

排查结论是：原问题不是“前端读 Mem0、聊天读 ScopeMem”导致的。当时运行时仍是 `MEMORY_BACKEND=mem0`，问题核心在于“你知道我喜欢做什么吗”这类偏好查询没有稳定进入长期记忆检索/本地记忆回答路径，LLM 失败后退化成了泛化回复。

## 架构变化

ScopeMem 算法包不再复制到 ChatRobot 内部。ChatRobot 只保留适配层代码，运行时通过 `HOST_SCOPEMEM_DIR` 将工作区原始包 `memory/ScopeMem` 只读挂载到容器，并从 `memory/ScopeMem/src/scopemem` 导入原包模块。

`memory.scopemem_memory.ScopeMemMemoryService` 现在通过 native `ScopeMemory` API 工作：

- 写入时调用 ScopeMem session construction，生成原子记忆、用户 episodic evidence、local contracts/reflection 记录。
- 检索时调用 ScopeMem retrieval，使用 query variants、contract injection、hybrid rerank。
- LLM 构造适配为 ChatRobot 的本地 `MemoryExtractor`，避免引入 Ollama 作为运行依赖。
- embedding 复用 ChatRobot 的 `EmbeddingService`，优先本地 BGE；当 `EMBEDDING_PROVIDER=auto` 且配置了 `DASHSCOPE_API_KEY` 时可回退到 DashScope embedding。两者都不可用时，ScopeMem 适配层会启动失败，不走确定性 hash 降级。
- 对外 `write_memory/list_memories` 默认只返回稳定长期事实，不把 raw episodic chunk 暴露成用户记忆；底层仍保留 evidence 供检索排序使用。

## 配置

默认后端已经改为 ScopeMem：

```bash
MEMORY_BACKEND=scopemem
SCOPEMEM_PROFILE=balanced
```

Docker Compose 默认值也已切换：

```yaml
MEMORY_BACKEND: ${MEMORY_BACKEND:-scopemem}
SCOPEMEM_PROFILE: ${SCOPEMEM_PROFILE:-balanced}
SCOPEMEM_RUN_DIR: ${SCOPEMEM_RUN_DIR:-/app/runtime/scopemem}
PYTHONPATH: /opt/scopemem/src:/app
```

ScopeMem 原包路径默认来自：

```bash
HOST_SCOPEMEM_DIR=../memory/ScopeMem
```

容器挂载为：

```yaml
${HOST_SCOPEMEM_DIR:-../memory/ScopeMem}:/opt/scopemem:ro
```

可选 profile：

- `full`：默认，开启完整 reflection、search-ready reflection、answer contract、contradiction guard、local contracts、query variants、hybrid rerank。
- `balanced`：较轻量，开启 episodic chunks、主要 reflection、local contracts、query variants、hybrid rerank，但不启用 search-ready reflection / answer contract / contradiction guard。
- `longmemeval_s`：更轻量。

当前生产接入的 memory bank 是 ScopeMem 原生 `JSONL + local Qdrant`：

- JSONL 保存统一 memory records。
- local Qdrant 保存向量索引和 payload。
- `/api/memory/health.redis` 字段保留给旧前端兼容展示，不代表 ScopeMem 继续使用 Redis 作为 memory bank。

## 迁移

新增一次性迁移脚本：

```bash
python3 tools/migrate_mem0_to_scopemem.py --user-id <user_id> --limit 1000 --dry-run
python3 tools/migrate_mem0_to_scopemem.py --user-id <user_id> --limit 1000
```

转换会尽量保留：

- `user_id`
- `content/memory`
- `memory_type`
- `importance`
- `created_at/updated_at`
- `metadata.fact_key`
- legacy memory id

迁移后的 ScopeMem metadata 会包含：

- `memory_source=migrated_mem0_atomic`
- `memory_kind`
- `memory_topic`
- `memory_type`
- `legacy_backend=mem0`
- `legacy_memory_id`

写入使用 ScopeMem repository 的 `replace_similar=True`，默认相似阈值 `SCOPEMEM_REPLACE_SIMILARITY=0.95`，重复运行同一批迁移时会尽量更新相似记录而不是无限追加。

## 行为修复

以下查询现在会触发长期记忆检索/本地记忆回答路径：

- `你知道我喜欢做什么吗`
- `我喜欢做什么`
- `我平时喜欢干什么`
- `我平时喜欢干嘛`
- `我的爱好是什么`
- `我有什么爱好`

如果记忆中有：

```text
用户喜欢散步
用户喜欢听音乐
```

本地记忆回答会返回：

```text
我记得你喜欢散步，也喜欢听音乐。
```

`memory_query` 不会写入新的长期记忆；问题类文本仍会被 `question_not_write` 拦截。

## 健康检查

`/api/memory/health` 现在除了原有字段外，会透传 ScopeMem 细节：

- `profile`
- `features`
- `scopemem.package_file`
- `scopemem.config`
- `scopemem.llm_call_counts`
- `scopemem.llm_token_counts`
- `scopemem.llm_adapter`
- `scopemem.llm_adapter.provider`
- `scopemem.llm_adapter.model`
- `scopemem.llm_adapter.api_key_configured`

用于确认当前运行时是否真正落在 ScopeMem，而不是只改了前端显示。

## 验证记录

已通过：

```bash
cd chatrobot
PYTHONPATH=../memory/ScopeMem/src:. python3 -m pytest \
  tests/test_scopemem_integration.py \
  tests/test_memory.py::test_memory_manager_uses_scopemem_compatible_service \
  tests/test_memory.py::test_memory_health_exposes_scopemem_details
```

结果：`7 passed`，并确认 `scopemem.__file__` 指向工作区原包。

已通过编译检查：

```bash
cd chatrobot
PYTHONPATH=../memory/ScopeMem/src:. python3 -m py_compile \
  memory/scopemem_memory.py \
  memory/memory_manager.py \
  memory/memory_config.py \
  cognitive_module/orchestration/chat_graph.py \
  cognitive_module/api/routes.py \
  tools/migrate_mem0_to_scopemem.py \
  tests/test_scopemem_integration.py \
  tests/test_memory.py
PYTHONPATH=../memory/ScopeMem/src:. python3 -m compileall -q ../memory/ScopeMem/src/scopemem
```

结果：退出码 `0`

容器内导入路径验证：

```bash
docker compose run --rm --no-deps cognitive_service \
  python -c "import scopemem; print(scopemem.__file__)"
```

结果：`/opt/scopemem/src/scopemem/__init__.py`

真实 ScopeMem 写入/搜索脚本验证：

```bash
SCOPEMEM_RUN_DIR=/tmp/chatrobot_scopemem_verify3 python3 -c "..."
```

结果摘要：

```json
{
  "written": 1,
  "written_memories": ["用户喜欢散步"],
  "hits": ["用户喜欢散步", "我喜欢散步"],
  "listed": ["用户喜欢散步"]
}
```

说明：`hits` 中第二条是用户 episodic evidence，用于检索证据；公开 list 只显示稳定事实。

## 当前限制

ScopeMem 当前要求 embedding 后端健康：上线应挂载 `HOST_EMBEDDING_MODEL_DIR` 对应的本地 BGE 模型并安装 `sentence_transformers`，或设置 `EMBEDDING_PROVIDER=auto` / `dashscope` 且配置 `DASHSCOPE_API_KEY`。如果本地模型和 DashScope 都不可用，`ScopeMemMemoryService` 会启动失败。旧 `memory/embedding.py` 里的 `CHATROBOT_MEMORY_EMBEDDING_MODE=hash` 仅用于旧/离线记忆链路，不代表当前 ScopeMem 适配层会降级到 hash embedding。

全量 `chatrobot/tests/test_memory.py` 在当前环境中会进入较慢的图流程/TTS 资源任务路径；首次不设置 `CHATROBOT_ENGINEERING_DB_PATH` 时还会命中只读 sqlite `engineering.db`。本次针对 ScopeMem 迁移和偏好查询的目标测试已单独通过。
