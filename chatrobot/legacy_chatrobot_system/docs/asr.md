# ASR 数据流与配置

## 路径

- 微服务：[`services/asr_server.py`](../services/asr_server.py)（`/asr/transcribe`）
- Chat API：[`backend/app.py`](../backend/app.py)（`/api/chat/audio`、`/api/chat/audio/stream`）
- 方言归一化词典：[`data/sichuan_lexicon.json`](../data/sichuan_lexicon.json)

## 环境变量（与 `run_all.sh` 对齐）

| 变量 | 说明 |
|------|------|
| `ASR_SERVICE_URL` | Chat 调 ASR 的基址（默认 `http://127.0.0.1:8001`） |
| `ASR_MODEL_ID` | 模型 ID 或本地目录名 |
| `ASR_LANGUAGE` | 可选，传入 `transcribe`；不支持时服务会自动回退无参调用 |
| `ASR_MAX_UPLOAD_BYTES` | 上传字节上限（默认 25MB） |
| `ASR_MAX_DURATION_SEC` | 时长上限秒（需 ffprobe；默认 120） |
| `ASR_FFMPEG_CONVERT` | 是否用 ffmpeg 转为 16k 单声道 WAV（默认开启） |

## 耗时统计（语音）

`node_timings` 含：`asr.upload_read`、`asr.transcribe`、`asr.normalize`，并与图节点合并写入 `node_timing.log`。

## 依赖

- 推荐安装系统包 **ffmpeg**（通常自带 **ffprobe**），以便转码与时长检测。

### ffmpeg 与 env_main（推荐）

ASR 与全栈微服务由 **`ENV_MAIN_PY`**（默认 `env_main`）启动。请在该 conda 环境中安装 ffmpeg（可执行文件会在 `envs/env_main/bin/`）：

```bash
conda activate env_main
conda install -c conda-forge ffmpeg
```

[`asr_server.py`](../services/asr_server.py) 会 **优先使用与 `sys.executable` 同目录的 `ffmpeg` / `ffprobe`**，因此即使系统 PATH 未包含 conda 的 `bin`，只要装进了 `env_main`，转码即可生效。也可用环境变量 **`FFMPEG_PATH` / `FFPROBE_PATH`** 显式指定。

### 系统级安装（备选）

仓库脚本：[`scripts/container_install_deps.sh`](../scripts/container_install_deps.sh)（`apt-get`/`apk` 等，用于未使用 conda 安装 ffmpeg 的镜像）。

无 ffmpeg 时 ASR 会回退为「原样写 wav」；有 ffmpeg 时做 16k 单声道转换与时长检测。
