#!/usr/bin/env bash
# chatrobot_system 一键启动：集中配置见下文 export 区块。
# 密钥勿写入本文件；复制 secrets.env.example -> secrets.env 后填写。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
# 自本脚本开始执行起的 epoch 秒，用于 CHAT 就绪时打印「可打开网页」耗时
RUN_ALL_START_TS="$(date +%s)"
mkdir -p logs runtime

# 可选加载本地密钥（CHATROBOT_ENV_FILE 可指向其它路径）
CHATROBOT_ENV_FILE="${CHATROBOT_ENV_FILE:-${SCRIPT_DIR}/secrets.env}"
if [[ -f "${CHATROBOT_ENV_FILE}" ]]; then
  set -a
  # shellcheck source=/dev/null
  source "${CHATROBOT_ENV_FILE}"
  set +a
fi

# =============================================================================
# 通用
# =============================================================================
export TZ="${TZ:-Asia/Shanghai}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-180}"

# =============================================================================
# Chat API（backend/app.py）
# =============================================================================
export LLM_SERVICE_URL="${LLM_SERVICE_URL:-http://127.0.0.1:8000}"
export ASR_SERVICE_URL="${ASR_SERVICE_URL:-http://127.0.0.1:8001}"
# SenseVoice 语音情感（SER），与 Chat API 同机；与 ASR 等同用 env_main 启动
export SENSEVOICE_EMOTION_URL="${SENSEVOICE_EMOTION_URL:-http://127.0.0.1:8002}"
export SENSEVOICE_MODEL_DIR="${SENSEVOICE_MODEL_DIR:-${SCRIPT_DIR}/models/SenseVoice/iic/SenseVoiceSmall}"
export VISION_SERVICE_URL="${VISION_SERVICE_URL:-http://127.0.0.1:8003}"
export TTS_SERVICE_URL="${TTS_SERVICE_URL:-http://127.0.0.1:8005}"
# true：语音入口 ASR 与 SenseVoice 并行；false：先 ASR 后情绪，单卡显存紧张时优先转写线路
export CHAT_AUDIO_ASR_EMOTION_PARALLEL="${CHAT_AUDIO_ASR_EMOTION_PARALLEL:-1}"

# 长期记忆：Mem0 OSS + Redis Stack 向量库（需 RediSearch/向量模块），与 backend/app.py 中 REDIS_URL / MEM0_REDIS_COLLECTION 一致
export REDIS_URL="${REDIS_URL:-redis://127.0.0.1:6379}"
# 若 Chat 在 Docker 内、Redis 在宿主机：backend 会将 127.0.0.1 改写为 host.docker.internal；Linux 可设 REDIS_DOCKER_HOST=172.17.0.1
export MEM0_REDIS_COLLECTION="${MEM0_REDIS_COLLECTION:-chatrobot_memories}"
# 须与 embedder 一致：all-MiniLM-L6-v2 为 384
export MEM0_EMBEDDING_DIMS="${MEM0_EMBEDDING_DIMS:-384}"
# Mem0 内部 history 表：默认 :memory: 不落盘；长期向量仍在 Redis
export MEM0_HISTORY_DB_PATH="${MEM0_HISTORY_DB_PATH:-:memory:}"
# 改为0便于调试写入错误（原来异步失败难以发现）
export MEM0_WRITE_ASYNC="${MEM0_WRITE_ASYNC:-0}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-dummy-local}"

export TAVILY_API_KEY="${TAVILY_API_KEY:-}"
export TAVILY_SEARCH_DEPTH="${TAVILY_SEARCH_DEPTH:-basic}"
export TAVILY_MAX_RESULTS="${TAVILY_MAX_RESULTS:-3}"
export TAVILY_HTTP_TIMEOUT="${TAVILY_HTTP_TIMEOUT:-20}"

# 单人模式：Mem0 user_id 恒为 PRIMARY_USER_ID（勿频繁改，否则视为新用户）
export SINGLE_USER_MODE="${SINGLE_USER_MODE:-true}"
export PRIMARY_USER_ID="${PRIMARY_USER_ID:-wca}"

# 意图 + 槽位：默认 DashScope（需 DASHSCOPE_API_KEY；无密钥时回退 general_chat）
export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-}"
export DASHSCOPE_BASE_URL="${DASHSCOPE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
export INTENT_LLM_MODEL="${INTENT_LLM_MODEL:-qwen3-30b-a3b}"
export INTENT_LLM_TIMEOUT="${INTENT_LLM_TIMEOUT:-12}"
export INTENT_LLM_MAX_TOKENS="${INTENT_LLM_MAX_TOKENS:-192}"
export INTENT_LLM_TEMPERATURE="${INTENT_LLM_TEMPERATURE:-0}"

export DEFAULT_CITY="${DEFAULT_CITY:-上海}"

# =============================================================================
# LLM 微服务（services/llm_server.py）— LLM 决策中枢 (J in updated Mermaid)
# =============================================================================
# 后端：dashscope | qwen25_text | zhipu_glm（推荐开启 thinking 以支持复杂决策融合）
export LLM_BACKEND="${LLM_BACKEND:-dashscope}"
# dashscope：须用百炼 OpenAI 兼容接口模型名（如 qwen3-30b-a3b）
export LLM_MODEL_ID="${LLM_MODEL_ID:-qwen3-30b-a3b}"
# 可单独设决策中枢模型
export LLM_MODEL_DIR="${LLM_MODEL_DIR:-/app/chatrobot_system/models/Qwen2.5-32B-Int4/Qwen/Qwen2___5-32B-Instruct-GPTQ-Int4}"
export LLM_MAX_NEW_TOKENS="${LLM_MAX_NEW_TOKENS:-128}"  # increased for fusion prompt
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-0.7}"
export LLM_DO_SAMPLE="${LLM_DO_SAMPLE:-1}"
export DASHSCOPE_HTTP_TIMEOUT="${DASHSCOPE_HTTP_TIMEOUT:-120}"

export ZHIPU_API_KEY="${ZHIPU_API_KEY:-}"
export ZHIPU_API_URL="${ZHIPU_API_URL:-https://open.bigmodel.cn/api/paas/v4/chat/completions}"
export ZHIPU_MODEL="${ZHIPU_MODEL:-glm-5-turbo}"
export ZHIPU_MAX_TOKENS="${ZHIPU_MAX_TOKENS:-1024}"
export ZHIPU_HTTP_TIMEOUT="${ZHIPU_HTTP_TIMEOUT:-90}"
export ZHIPU_STREAM="${ZHIPU_STREAM:-}"
export ZHIPU_THINKING_ENABLED="${ZHIPU_THINKING_ENABLED:-}"  # 默认开启，支持 llm决策中枢 复杂推理 (Mermaid target)

# New for updated diagram: MCP, dialect, high_risk flags
export MCP_ENABLED="${MCP_ENABLED:-1}"
export DIALECT_MODEL_ENABLED="${DIALECT_MODEL_ENABLED:-1}"

export STREAM_BATCH_MS="${STREAM_BATCH_MS:-30}"
export STREAM_BATCH_CHARS="${STREAM_BATCH_CHARS:-16}"

# =============================================================================
# ASR 微服务（services/asr_server.py）— 由 env_main 的 Python 启动（见下方 nohup）
# ffmpeg/ffprobe：推荐 conda install -n env_main -c conda-forge ffmpeg
# 服务会优先使用与当前 Python 同目录下的 ffmpeg（无需系统 PATH 含 conda bin）
# =============================================================================
export ASR_MODEL_ID="${ASR_MODEL_ID:-Qwen/Qwen3-ASR-0.6B}"
# 留空则不传 language；若模型支持可设 zh 等
export ASR_LANGUAGE="${ASR_LANGUAGE:-}"
export ASR_MAX_UPLOAD_BYTES="${ASR_MAX_UPLOAD_BYTES:-26214400}"
export ASR_MAX_DURATION_SEC="${ASR_MAX_DURATION_SEC:-120}"
# 1：可用时通过 ffmpeg 转为 16kHz 单声道 WAV
export ASR_FFMPEG_CONVERT="${ASR_FFMPEG_CONVERT:-1}"
# 可选：显式指定二进制（一般不必设，同环境 bin 已自动解析）
export FFMPEG_PATH="${FFMPEG_PATH:-}"
export FFPROBE_PATH="${FFPROBE_PATH:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# =============================================================================
# 进程 Python 解释器：统一使用 Anaconda base python（当前环境无 env_main）
# 支持通过 ENV_MAIN_PY 环境变量覆盖
# =============================================================================
if [[ -n "${ENV_MAIN_PY}" && -x "${ENV_MAIN_PY}" ]]; then
  : # 使用用户指定的
elif [[ -x "/home/wca/anaconda3/bin/python" ]]; then
  ENV_MAIN_PY="/home/wca/anaconda3/bin/python"
  echo "[run_all] Using Anaconda base python: ${ENV_MAIN_PY}"
elif [[ -x "/opt/conda/envs/env_main/bin/python" ]]; then
  ENV_MAIN_PY="/opt/conda/envs/env_main/bin/python"
else
  ENV_MAIN_PY="$(which python3 || which python || echo 'python')"
  echo "[run_all] WARNING: env_main not found, using system python: ${ENV_MAIN_PY}" >&2
fi

# ASR / Chat / Mem0 依赖安装（qwen-asr 需要较新的 transformers/huggingface_hub）
if [[ -x "${ENV_MAIN_PY}" ]]; then
  echo "[run_all] Installing/upgrading ASR dependencies (qwen-asr, transformers...)..." >&2
  # 使用官方源避免 aliyun mirror 解析问题；qwen-asr 提供 Qwen3ASRModel
  "${ENV_MAIN_PY}" -m pip install --index-url https://pypi.org/simple/ -q --upgrade \
    "huggingface_hub>=0.20" "transformers>=4.40" "qwen-asr" soundfile librosa pydub accelerate || {
    echo '[run_all] WARNING: Some ASR deps failed to install. ASR may have limited functionality.' >&2
  }

  if ! "${ENV_MAIN_PY}" -c "import redis, redisvl" 2>/dev/null; then
    echo "[run_all] Mem0 Redis: installing redis + redisvl..." >&2
    "${ENV_MAIN_PY}" -m pip install -q redis redisvl || {
      echo '[run_all] error: pip install redis redisvl failed. Run manually:' >&2
      echo "  ${ENV_MAIN_PY} -m pip install redis redisvl" >&2
      exit 1
    }
  fi
fi

# =============================================================================
# 运维提示（Nginx 流式：proxy_buffering off 或 X-Accel-Buffering: no）
# =============================================================================

if [[ -z "${DASHSCOPE_API_KEY}" ]]; then
  echo '[run_all] warning: DASHSCOPE_API_KEY is empty; intent+slots will fall back to general_chat.' >&2
fi
if [[ "${LLM_BACKEND}" == 'dashscope' && -z "${DASHSCOPE_API_KEY}" ]]; then
  echo '[run_all] warning: DASHSCOPE_API_KEY is empty; LLM (决策中枢) will not generate text.' >&2
fi
if [[ "${LLM_BACKEND}" == 'zhipu_glm' && -z "${ZHIPU_API_KEY}" ]]; then
  echo '[run_all] warning: ZHIPU_API_KEY is empty; LLM service will not generate text.' >&2
fi

pkill -f 'uvicorn services.llm_server:app' || true
pkill -f 'uvicorn services.asr_server:app' || true
pkill -f 'uvicorn services.sensevoice_emotion_server:app' || true
pkill -f 'uvicorn services.vision_server:app' || true
pkill -f 'uvicorn services.tts_server:app' || true
pkill -f 'uvicorn backend.app:app' || true
sleep 1

wait_for_port() {
  local host="$1"
  local port="$2"
  local timeout="$3"
  local start_ts elapsed
  start_ts="$(date +%s)"

  while true; do
    if (echo >"/dev/tcp/${host}/${port}") >/dev/null 2>&1; then
      return 0
    fi
    elapsed="$(( $(date +%s) - start_ts ))"
    if (( elapsed >= timeout )); then
      return 1
    fi
    sleep 1
  done
}

check_service_ready() {
  local name="$1"
  local port="$2"
  local pid="$3"
  local log_file="$4"
  local timeout="$5"

  printf '[run_all] waiting %-4s ready (pid=%s, port=%s, timeout=%ss)\n' "${name}" "${pid}" "${port}" "${timeout}"

  if ! kill -0 "${pid}" >/dev/null 2>&1; then
    printf '[run_all] %-4s failed: process exited\n' "${name}"
    return 1
  fi

  if ! wait_for_port "127.0.0.1" "${port}" "${timeout}"; then
    if kill -0 "${pid}" >/dev/null 2>&1; then
      printf '[run_all] %-4s timeout: port %s not listening\n' "${name}" "${port}"
    else
      printf '[run_all] %-4s failed: process exited early\n' "${name}"
    fi
    printf '[run_all] %-4s recent log lines:\n' "${name}"
    tail -n 20 "${log_file}" || true
    return 1
  fi

  if [[ "${name}" == "CHAT" ]] && [[ -n "${RUN_ALL_START_TS:-}" ]]; then
    local elapsed_s
    elapsed_s="$(($(date +%s) - RUN_ALL_START_TS))"
    printf '[run_all] %-4s ready: http://127.0.0.1:%s  (自 run_all 启动至此时: %ss，可打开网页)\n' "${name}" "${port}" "${elapsed_s}"
  else
    printf '[run_all] %-4s ready: http://127.0.0.1:%s\n' "${name}" "${port}"
  fi
  return 0
}

# LLM 服务
nohup "${ENV_MAIN_PY}" -m uvicorn services.llm_server:app --host 0.0.0.0 --port 8000 > logs/llm_stdout.log 2>&1 &
LLM_PID=$!
# ASR 服务
nohup "${ENV_MAIN_PY}" -m uvicorn services.asr_server:app --host 0.0.0.0 --port 8001 > logs/asr_stdout.log 2>&1 &
ASR_PID=$!
# SenseVoice 语音情感（SER，与 ASR 同 env_main）
nohup "${ENV_MAIN_PY}" -m uvicorn services.sensevoice_emotion_server:app --host 0.0.0.0 --port 8002 > logs/sensevoice_emotion_stdout.log 2>&1 &
SV_EMOTION_PID=$!
# Vision + 数字人服务 (SoulX, IDOL, Emotalk)
nohup "${ENV_MAIN_PY}" -m uvicorn services.vision_server:app --host 0.0.0.0 --port 8003 > logs/vision_stdout.log 2>&1 &
VISION_PID=$!
# TTS 服务 (Qwen3 TTS)
nohup "${ENV_MAIN_PY}" -m uvicorn services.tts_server:app --host 0.0.0.0 --port 8005 > logs/tts_stdout.log 2>&1 &
TTS_PID=$!
# Chat 主服务 (含 Mem0 记忆)
nohup "${ENV_MAIN_PY}" -m uvicorn backend.app:app --host 0.0.0.0 --port 7860 > logs/chat_stdout.log 2>&1 &
CHAT_PID=$!

# -----------------------------------------------------------------------------
# Mem0 独立服务（可选，当前主要由 Chat 服务集成）
# nohup "${ENV_MAIN_PY}" -m uvicorn services.mem_server:app --host 0.0.0.0 --port 8004 > logs/mem_stdout.log 2>&1 &
# MEM_PID=$!
# -----------------------------------------------------------------------------

ok=0
fail=0
check_service_ready "LLM"  "8000" "${LLM_PID}"  "logs/llm_stdout.log"  "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))
check_service_ready "ASR"  "8001" "${ASR_PID}"  "logs/asr_stdout.log"  "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))
check_service_ready "SVEM" "8002" "${SV_EMOTION_PID}" "logs/sensevoice_emotion_stdout.log" "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))
check_service_ready "VISION" "8003" "${VISION_PID}" "logs/vision_stdout.log" "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))
check_service_ready "TTS"   "8005" "${TTS_PID}" "logs/tts_stdout.log" "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))
check_service_ready "CHAT" "7860" "${CHAT_PID}" "logs/chat_stdout.log" "${STARTUP_TIMEOUT}" && ((ok+=1)) || ((fail+=1))

echo
printf '[run_all] startup result: success %s, failed %s\n' "${ok}" "${fail}"

if (( fail > 0 )); then
  echo '[run_all] system is not fully started, check logs/*.log.'
  exit 1
fi

echo '[run_all] all services are up: llm:8000 asr:8001 sensevoice:8002 vision:8003 tts:8005 chat:7860 (Mem0 integrated in Chat)'

