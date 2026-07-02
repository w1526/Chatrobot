# .env 配置梳理说明

## 本次已做

- 在 `.env` 中为需要选择的参数补充了注释选项。
- 将数字人主链路收敛为单一测试入口：
  - `DIGITAL_HUMAN_2D=FlashHead`
  - 可切换为 `DIGITAL_HUMAN_2D=MuseTalk`
- 后端 Python 已增加兼容映射：`FlashHead` 会映射为 `flashhead_2d`，`MuseTalk` 会映射为 `livetalking_musetalk`。
- 旧的 `DIGITAL_HUMAN_MODE` / `DIGITAL_HUMAN_BACKEND` / `DIGITAL_HUMAN_DEFAULT_MODE` / `DIGITAL_HUMAN_STREAM_MODE` 已在 `.env` 末尾注释保留，方便后续手动决定是否删除。

## 当前 .env 中确实偏冗余的部分

`.env` 里混合了三类配置：

1. 必须保留在部署层的配置
   - API key、端口、挂载目录、模型目录、服务 URL、GPU 选择。
   - 这些不建议写死到 Python。

2. 应该保留可调的运行模式
   - `LLM_BACKEND`
   - `ASR_BACKEND`
   - `DIGITAL_HUMAN_2D`
   - `FLASHHEAD_MODEL_TYPE`
   - `FLASHHEAD_AUDIO_ENCODE_MODE`
   - `TAVILY_SEARCH_DEPTH`
   - `CHATROBOT_MEMORY_EMBEDDING_MODE`
   - `NOTIFICATION_PROVIDER`

3. 可以从本机 `.env` 移除、依赖代码或 compose 默认值的参数
   - 大多数 timeout / batch / tuning 默认值，例如 `DIGITAL_HUMAN_MAX_WORKERS=1`、`DIGITAL_HUMAN_QUEUE_LIMIT=4`、`TAVILY_HTTP_TIMEOUT=20`。
   - 当前不用的后端参数，例如 FlashHead 主链路下的 `MUSETALK_*`。
   - DashScope 模式下的本地 LLM 挂载参数，例如 `HOST_LLM_MODELS_DIR`、`LLM_MODEL_DIR`。

## 可以写入 Python 默认值的候选

这些适合继续作为 Python 默认值，不必在 `.env` 中每次显式设置：

- `DIGITAL_HUMAN_MAX_WORKERS=1`
- `DIGITAL_HUMAN_QUEUE_LIMIT=4`
- `DIGITAL_HUMAN_REALTIME_TARGET_MS=1200`
- `FLASHHEAD_AUDIO_ENCODE_MODE=stream`
- `FLASHHEAD_INPROCESS_ENABLED=1`
- `TAVILY_MAX_RESULTS=3`
- `TAVILY_HTTP_TIMEOUT=20`
- `NOTIFICATION_WEBHOOK_TIMEOUT_SEC=5`
- 大部分 `MUSETALK_*` 调参项

注意：这些值目前多数已经在对应 Python 文件或 `docker-compose.yml` 中有默认值。后续可以把本机 `.env` 精简成“只保留实际改动项”，但不建议在没有完整端到端回归前批量删除。

## 建议保留在 .env 的参数

- `DASHSCOPE_API_KEY`
- `TAVILY_API_KEY`
- `*_PORT`
- `HOST_*_DIR`
- `LLM_BACKEND`
- `ASR_BACKEND`
- `DIGITAL_HUMAN_2D`
- `FLASHHEAD_ROOT`
- `SOULX_MODEL_PATH`
- `FLASHHEAD_WAV2VEC_DIR`
- `FLASHHEAD_MODEL_TYPE`
- `MEMORY_BACKEND`
- `CHATROBOT_MEMORY_EMBEDDING_MODE`

## 选项注释已覆盖的重点参数

- `LLM_BACKEND`: `dashscope | zhipu | qwen25_text/local`
- `TAVILY_SEARCH_DEPTH`: `basic | advanced`
- `CHATROBOT_MEMORY_EMBEDDING_MODE`: `hash | bge | disabled`
- `EMBEDDING_PROVIDER`: `local_bge | dashscope | hash | auto`
- `ASR_BACKEND`: `dashscope | local`
- `DIGITAL_HUMAN_2D`: `FlashHead | MuseTalk | mock | none`
- `FLASHHEAD_MODEL_TYPE`: `lite | pro`
- `FLASHHEAD_AUDIO_ENCODE_MODE`: `stream | once`
- `NOTIFICATION_PROVIDER`: `mock_provider | webhook`

## 后续精简建议

建议后续新增一个 `.env.minimal.example`，只保留毕业展示/本机运行必需项。当前 `.env.example` 可继续作为“全量参数索引”。
