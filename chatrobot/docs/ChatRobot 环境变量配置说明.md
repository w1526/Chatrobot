# ChatRobot 环境变量配置说明

本项目现在使用三层配置文件：

- `.env`：真实运行配置，会被 `docker compose` 和启动脚本读取，可以放真实 API Key。
- `.env.example`：最小模板，适合第一次部署时复制成 `.env`。
- `.env.full.example`：完整模板，面向调优、排错和工程化上线。

## 推荐启动方式

第一次部署：

```bash
cp .env.example .env
```

然后只改 `.env` 里的常用项。启动前可以先运行：

```bash
python3 tools/check_env.py
```

`start_chatrobot.sh` 默认也会运行同一个检查。需要临时跳过时：

```bash
CHATROBOT_SKIP_ENV_CHECK=1 ./start_chatrobot.sh
```

## 必填项

### `DASHSCOPE_API_KEY`

默认 LLM、ASR、TTS 都走 DashScope，因此生产和普通本地运行都需要设置。

### `AUTH_TOKEN_SECRET`

账号登录 token 的签名密钥。必须通过 `.env` 或部署环境变量显式提供随机长字符串，不允许使用开发默认值或空值。

当 `AUTH_ENABLED=1` 时，后端启动阶段会直接拒绝空密钥和已知开发占位值，例如：

```env
AUTH_TOKEN_SECRET=chatrobot-dev-secret-change-me
AUTH_TOKEN_SECRET=change-me-before-production
```

生产环境请使用密码管理器生成的高熵随机字符串，并避免提交到 Git。

## 账号配置

推荐上线配置：

```env
CHATROBOT_ENV=production
AUTH_ENABLED=1
AUTH_ALLOW_ANONYMOUS=0
SINGLE_USER_MODE=false
```

含义：

- `CHATROBOT_ENV=production`：开启生产启动安全检查。也可用 `CHATROBOT_PRODUCTION=1`。
- `AUTH_ENABLED=1`：启用注册、登录、退出。
- `AUTH_ALLOW_ANONYMOUS=0`：未登录用户不能继续使用业务接口。
- `SINGLE_USER_MODE=false`：按真实 `user.id` 隔离记忆、提醒、头像、音色数据。

生产模式下如果出现以下任一配置，后端会直接启动失败：

- `AUTH_ENABLED=0`
- `AUTH_ALLOW_ANONYMOUS=1`
- `SINGLE_USER_MODE=true`
- `AUTH_TOKEN_SECRET` 为空或使用开发占位值

如果确实需要调试旧的单用户链路，必须显式指定独立的调试用户 ID，不要使用生产数据：

```env
AUTH_ENABLED=0
AUTH_ALLOW_ANONYMOUS=1
SINGLE_USER_MODE=true
PRIMARY_USER_ID=local-debug-user
```

注意：这只适合本地临时调试。`AUTH_ENABLED=1` 同时 `SINGLE_USER_MODE=true` 时，用户虽然能登录，但业务数据仍会落到同一个 `PRIMARY_USER_ID`，不适合多用户上线。

## 常用运行模式

轻量本地模式：

```env
ASR_BACKEND=dashscope
TTS_ENABLED=0
DIGITAL_HUMAN_ENABLED=0
DIGITAL_HUMAN_CLIENT_ENABLED=0
DIGITAL_HUMAN_2D=none
```

完整演示模式：

```env
ASR_BACKEND=dashscope
TTS_ENABLED=1
DIGITAL_HUMAN_ENABLED=1
DIGITAL_HUMAN_CLIENT_ENABLED=1
DIGITAL_HUMAN_2D=FlashHead
VISION_GPUS=all
```

## 内容检索

```env
MCP_CONTENT_SEARCH_ENABLED=1
TAVILY_API_KEY=...
```

如果没有 Tavily Key，可以关闭：

```env
MCP_CONTENT_SEARCH_ENABLED=0
TAVILY_API_KEY=
```

## 端口

这些变量只控制宿主机端口映射：

```env
REDIS_PORT=16379
LLM_PORT=8000
SPEECH_PORT=8001
COGNITIVE_PORT=8002
VISION_PORT=8003
FRONTEND_PORT=8080
```

容器内部服务名和端口通常不要改，例如 `LLM_SERVICE_URL=http://llm_service:8000`。

## ScopeMem embedding 上线检查

长期记忆默认使用 ScopeMem：

```env
MEMORY_BACKEND=scopemem
SCOPEMEM_PROFILE=balanced
EMBEDDING_PROVIDER=auto
EMBEDDING_MODEL_PATH=/models/embedding/bge-small-zh-v1.5
HOST_EMBEDDING_MODEL_DIR=./models/embedding
```

`EMBEDDING_PROVIDER=auto` 会优先加载本地 BGE；如果本地模型不可用且设置了 `DASHSCOPE_API_KEY`，会改用 DashScope embedding。两者都不可用时，ScopeMem 记忆服务会启动失败，不会降级到 hash embedding。

## 什么时候看 `.env.full.example`

只有下面情况才建议看完整模板：

- 要切本地模型路径。
- 要调 TTS 分句、缓存、音色克隆。
- 要调数字人 FlashHead / MuseTalk 参数。
- 要接真实通知 webhook。
- 要排查 Redis 记忆、embedding、向量检索问题。

日常上线只改 `.env.example` 里的最小项就够了。
