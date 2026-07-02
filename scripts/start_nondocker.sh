#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROJECT_ROOT="${PROJECT_ROOT:-$ROOT_DIR}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-$(cd "$PROJECT_ROOT/.." && pwd)}"
MODEL_ROOT="${MODEL_ROOT:-${PROJECT_ROOT}/models}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
REDIS_DATA_DIR="${REDIS_DATA_DIR:-${DATA_ROOT}/redis-data}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs/chatrobot}"
RUNTIME_DIR="${PROJECT_ROOT}/.runtime"
NONDOCKER_RUNTIME_DIR="${RUNTIME_DIR}/nondocker"
NGINX_CONF_SRC="${NGINX_CONF_SRC:-${PROJECT_ROOT}/deploy/nondocker/nginx.conf}"
NGINX_CONF_DST="${NGINX_CONF_DST:-/etc/nginx/conf.d/chatrobot-nondocker.conf}"

REDIS_PORT="${REDIS_PORT:-6379}"
LLM_PORT="${LLM_PORT:-8000}"
SPEECH_PORT="${SPEECH_PORT:-8001}"
COGNITIVE_PORT="${COGNITIVE_PORT:-8002}"
VISION_PORT="${VISION_PORT:-8003}"
FRONTEND_PORT="${FRONTEND_PORT:-6006}"

CORE_PYTHON="${CORE_PYTHON:-python3}"
SPEECH_PYTHON="${SPEECH_PYTHON:-python3}"
VISION_PYTHON="${VISION_PYTHON:-python3}"

log() {
  printf '[chatrobot:nondocker:start] %s\n' "$*"
}

die() {
  printf '[chatrobot:nondocker:start][error] %s\n' "$*" >&2
  exit 1
}

have() {
  command -v "$1" >/dev/null 2>&1
}

port_listening() {
  local port="$1"
  timeout 1 bash -c ":</dev/tcp/127.0.0.1/${port}" >/dev/null 2>&1
}

redis_module_list() {
  if [[ "$REDIS_PORT" == "6379" ]]; then
    redis-cli MODULE LIST
  else
    redis-cli -p "$REDIS_PORT" MODULE LIST
  fi
}

wait_http() {
  local name="$1"
  local url="$2"
  local timeout_s="${3:-240}"
  local start_ts
  start_ts="$(date +%s)"

  while true; do
    if curl -fsS --max-time 4 "$url" >/dev/null 2>&1; then
      log "$name is reachable: $url"
      return 0
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      return 1
    fi
    sleep 3
  done
}

load_env() {
  if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.env"
    set +a
  elif [[ -f "${PROJECT_ROOT}/deploy/nondocker/env.example" ]]; then
    log ".env not found; using deploy/nondocker/env.example defaults for non-secret paths."
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/deploy/nondocker/env.example"
    set +a
  else
    die ".env is missing and deploy/nondocker/env.example was not found."
  fi
}

append_no_proxy() {
  local current="${1:-}"
  shift
  local item
  for item in "$@"; do
    if [[ ",${current}," != *",${item},"* ]]; then
      if [[ -n "$current" ]]; then
        current="${current},${item}"
      else
        current="$item"
      fi
    fi
  done
  printf '%s' "$current"
}

clear_external_proxy_env() {
  unset http_proxy https_proxy all_proxy
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY
}

write_ports_file() {
  mkdir -p "$RUNTIME_DIR"
  log "Writing .runtime/chatrobot_ports.env for smoke_test.sh."
  cat > "${RUNTIME_DIR}/chatrobot_ports.env" <<EOF
REDIS_PORT=${REDIS_PORT}
LLM_PORT=${LLM_PORT}
SPEECH_PORT=${SPEECH_PORT}
COGNITIVE_PORT=${COGNITIVE_PORT}
VISION_PORT=${VISION_PORT}
FRONTEND_PORT=${FRONTEND_PORT}
EOF
}

pid_running() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] || return 1
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" >/dev/null 2>&1
}

start_background() {
  local name="$1"
  local workdir="$2"
  shift 2
  local pid_file="${NONDOCKER_RUNTIME_DIR}/${name}.pid"
  local log_file="${LOG_DIR}/${name}.log"

  if pid_running "$pid_file"; then
    log "$name already running with pid $(cat "$pid_file")."
    return 0
  fi

  mkdir -p "$LOG_DIR" "$NONDOCKER_RUNTIME_DIR"
  log "Starting $name."
  nohup bash -c 'cd "$1" || exit 1; shift; exec "$@"' bash "$workdir" "$@" >>"$log_file" 2>&1 &
  printf '%s\n' "$!" > "$pid_file"
}

start_redis() {
  if redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1; then
    log "Redis already reachable on ${REDIS_PORT}."
  else
    have redis-stack-server || die "redis-stack-server is required for RediSearch vector indexes."
    mkdir -p "$REDIS_DATA_DIR" "$LOG_DIR" "$NONDOCKER_RUNTIME_DIR"
    log "Starting Redis Stack on 127.0.0.1:${REDIS_PORT} with dir ${REDIS_DATA_DIR}."
    redis-stack-server --bind 127.0.0.1 --port "$REDIS_PORT" --dir "$REDIS_DATA_DIR" \
      >>"${LOG_DIR}/redis.log" 2>&1 &
    printf '%s\n' "$!" > "${NONDOCKER_RUNTIME_DIR}/redis.pid"
    sleep 2
  fi

  redis-cli -p "$REDIS_PORT" ping >/dev/null || die "Redis did not become reachable."
  redis_module_list | grep -iq search || die "RediSearch module missing; Redis Stack Server is required."
}

install_nginx_config() {
  have nginx || die "nginx is required for the frontend reverse proxy."
  [[ -f "$NGINX_CONF_SRC" ]] || die "Nginx template missing: $NGINX_CONF_SRC"

  local runtime_conf="${NONDOCKER_RUNTIME_DIR}/chatrobot-nondocker.conf"
  mkdir -p "$NONDOCKER_RUNTIME_DIR"
  sed "s|/root/autodl-tmp/chatrobot_rebuild_workspace/chatrobot|${PROJECT_ROOT}|g" "$NGINX_CONF_SRC" > "$runtime_conf"

  if [[ "$NGINX_CONF_DST" == /etc/* ]]; then
    if [[ "$(id -u)" -ne 0 ]]; then
      die "Installing ${NGINX_CONF_DST} requires root. Re-run as root or set NGINX_CONF_DST to a writable path for testing."
    fi
    cp "$runtime_conf" "$NGINX_CONF_DST"
  else
    cp "$runtime_conf" "$NGINX_CONF_DST"
  fi

  nginx -t
  if pgrep -x nginx >/dev/null 2>&1; then
    nginx -s reload
  else
    nginx
  fi
}

load_env

clear_external_proxy_env
NO_PROXY="$(append_no_proxy "${NO_PROXY:-${no_proxy:-}}" localhost 127.0.0.1 ::1)"
no_proxy="$NO_PROXY"
export NO_PROXY no_proxy

export PROJECT_ROOT
export WORKSPACE_ROOT
export MODEL_ROOT
export REDIS_PORT LLM_PORT SPEECH_PORT COGNITIVE_PORT VISION_PORT FRONTEND_PORT
export REDIS_URL="redis://127.0.0.1:${REDIS_PORT}/0"
export LLM_SERVICE_URL="http://127.0.0.1:${LLM_PORT}"
export SPEECH_SERVICE_URL="http://127.0.0.1:${SPEECH_PORT}"
export ASR_SERVICE_URL="http://127.0.0.1:${SPEECH_PORT}"
export SENSEVOICE_EMOTION_URL="http://127.0.0.1:${SPEECH_PORT}"
export VISION_SERVICE_URL="http://127.0.0.1:${VISION_PORT}"
export DIGITAL_HUMAN_STREAM_MODE="${DIGITAL_HUMAN_STREAM_MODE:-segment_video}"
export AUTH_DB_PATH="${PROJECT_ROOT}/runtime/auth.db"
export SCOPEMEM_RUN_DIR="${PROJECT_ROOT}/runtime/scopemem"
export HOST_SCOPEMEM_DIR="${WORKSPACE_ROOT}/memory/ScopeMem"
export PYTHONPATH="${HOST_SCOPEMEM_DIR}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export EMBEDDING_MODEL_PATH="${MODEL_ROOT}/embedding/bge-small-zh-v1.5"
export MEMORY_EMBEDDING_MODEL_PATH="${MODEL_ROOT}/embedding/bge-small-zh-v1.5"
export LLM_MODEL_DIR="${MODEL_ROOT}/llm/Qwen2.5-32B"
export ASR_MODEL_PATH="${MODEL_ROOT}/speech/Qwen3-ASR-0.6B"
export QWEN_ASR_MODEL_DIR="${MODEL_ROOT}/speech/Qwen3-ASR-0.6B"
export SENSEVOICE_MODEL_PATH="${MODEL_ROOT}/speech/SenseVoiceSmall"
export SENSEVOICE_MODEL_DIR="${MODEL_ROOT}/speech/SenseVoiceSmall"
export QWEN_TTS_OUTPUT_DIR="${PROJECT_ROOT}/record/tts_audio"
export TTS_AUDIO_DIR="${TTS_AUDIO_DIR:-${QWEN_TTS_OUTPUT_DIR}}"
export VOICE_CLONE_DIR="${PROJECT_ROOT}/data/voice_clone"
export DIGITAL_HUMAN_FACE_DIR="${PROJECT_ROOT}/record/digital_human_faces"
export DIGITAL_HUMAN_OUTPUT_DIR="${PROJECT_ROOT}/record/digital_human_outputs"
export SOULX_MODEL_PATH="${MODEL_ROOT}/digital_human/SoulX-FlashHead"
export FLASHHEAD_ROOT="${MODEL_ROOT}/digital_human/SoulX-FlashHead-code"
export FLASHHEAD_CKPT_DIR="${MODEL_ROOT}/digital_human/SoulX-FlashHead"
export FLASHHEAD_WAV2VEC_DIR="${MODEL_ROOT}/wav2vec2-base-960h"
export FLASHHEAD_DEFAULT_IMAGE="${MODEL_ROOT}/digital_human/SoulX-FlashHead-code/examples/girl.png"
export FLASHHEAD_LITE_STREAMING_ENABLED="${FLASHHEAD_LITE_STREAMING_ENABLED:-1}"
export FLASHHEAD_LITE_FALLBACK_TO_CURRENT="${FLASHHEAD_LITE_FALLBACK_TO_CURRENT:-1}"
export FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS="${FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS:-2500}"
export FLASHHEAD_EMIT_FRAME_COUNT="${FLASHHEAD_EMIT_FRAME_COUNT:-8}"
export MUSETALK_ROOT="${MODEL_ROOT}/digital_human/MuseTalk"
export MUSETALK_MODEL_DIR="${MODEL_ROOT}/digital_human/musetalk"
export MUSETALK_V15_MODEL_DIR="${MODEL_ROOT}/digital_human/musetalkV15"
export MUSETALK_VAE_DIR="${MODEL_ROOT}/digital_human/sd-vae"
export MUSETALK_WHISPER_DIR="${MODEL_ROOT}/digital_human/whisper"
export MUSETALK_DWPOSE_DIR="${MODEL_ROOT}/digital_human/dwpose"
export MUSETALK_FACE_PARSE_DIR="${MODEL_ROOT}/digital_human/face-parse-bisent"
export S3FD_CKPT_PATH="${MODEL_ROOT}/digital_human/face_detection/s3fd-619a316812.pth"
export AVATAR_ASSET_DIR="${MODEL_ROOT}/digital_human/avatars"
export NOTIFICATION_AUDIT_LOG_PATH="${LOG_DIR}/notification_events.jsonl"

mkdir -p \
  "$LOG_DIR" \
  "$NONDOCKER_RUNTIME_DIR" \
  "$PROJECT_ROOT/runtime" \
  "$PROJECT_ROOT/record/tts_audio" \
  "$PROJECT_ROOT/record/digital_human_outputs" \
  "$PROJECT_ROOT/record/digital_human_faces" \
  "$PROJECT_ROOT/data/voice_clone"

write_ports_file
start_redis

start_background llm "$PROJECT_ROOT/llm_module" "$CORE_PYTHON" -m uvicorn llm_server:app --host 0.0.0.0 --port "$LLM_PORT"
start_background speech "$PROJECT_ROOT/speech_module" "$SPEECH_PYTHON" -m uvicorn main:app --host 0.0.0.0 --port "$SPEECH_PORT"
start_background vision "$PROJECT_ROOT/digital_human_module" "$VISION_PYTHON" -m uvicorn vision_server:app --host 0.0.0.0 --port "$VISION_PORT"
start_background cognitive "$PROJECT_ROOT" "$CORE_PYTHON" -m uvicorn cognitive_module.main:app --host 0.0.0.0 --port "$COGNITIVE_PORT"

if [[ "${CHATROBOT_BUILD_FRONTEND_LOCAL:-1}" == "1" ]]; then
  if have npm; then
    log "Building frontend static assets."
    (cd "$PROJECT_ROOT/frontend" && npm ci && npm run build)
  else
    log "npm not found; using existing frontend/dist."
  fi
fi

install_nginx_config

if [[ "${CHATROBOT_WAIT_HEALTH:-1}" == "1" ]]; then
  wait_timeout="${CHATROBOT_WAIT_TIMEOUT:-300}"
  wait_http "llm" "http://127.0.0.1:${LLM_PORT}/health" "$wait_timeout" || die "llm health check timed out."
  wait_http "speech" "http://127.0.0.1:${SPEECH_PORT}/health" "$wait_timeout" || die "speech health check timed out."
  wait_http "vision" "http://127.0.0.1:${VISION_PORT}/health" "$wait_timeout" || die "vision health check timed out."
  wait_http "cognitive" "http://127.0.0.1:${COGNITIVE_PORT}/health" "$wait_timeout" || die "cognitive health check timed out."
  wait_http "frontend" "http://127.0.0.1:${FRONTEND_PORT}/" "$wait_timeout" || die "frontend health check timed out."
fi

log "Startup complete."
log "Run: bash scripts/smoke_test.sh"
