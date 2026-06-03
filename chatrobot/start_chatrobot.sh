#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PROJECT_NAME="${COMPOSE_PROJECT_NAME:-chatrobot_rebuild}"
export COMPOSE_PROJECT_NAME="$PROJECT_NAME"

# Demo switch: set to 1/on/开 to enable TTS, or 0/off/关 to skip TTS synthesis.
# Leave empty to use $TTS_ENABLED from the shell or .env, then default to enabled.
CHATROBOT_TTS_ENABLED="${CHATROBOT_TTS_ENABLED:-}"

log() {
  printf '[chatrobot:start] %s\n' "$*"
}

die() {
  printf '[chatrobot:start][error] %s\n' "$*" >&2
  docker compose -p "$PROJECT_NAME" ps >&2 || true
  docker compose -p "$PROJECT_NAME" logs --tail="${CHATROBOT_LOG_TAIL:-120}" >&2 || true
  exit 1
}

port_listening() {
  local port="$1"
  timeout 1 bash -c ":</dev/tcp/127.0.0.1/${port}" >/dev/null 2>&1
}

port_owned_by_container() {
  local port="$1"
  local container="$2"
  docker ps --filter "name=^/${container}$" --format '{{.Ports}}' 2>/dev/null | grep -Eq "(:|\\])${port}->"
}

normalize_bool() {
  local raw
  raw="$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')"
  case "$raw" in
    1|true|yes|on|open|enable|enabled|kai|开)
      printf '1'
      ;;
    0|false|no|off|close|closed|disable|disabled|guan|关)
      printf '0'
      ;;
    *)
      die "Invalid boolean value '$1'. Use 1/0, on/off, true/false, or 开/关."
      ;;
  esac
}

env_file_value() {
  local name="$1"
  local line
  if [[ ! -f ".env" ]]; then
    return 1
  fi
  line="$(grep -E "^${name}=" .env | tail -n 1 || true)"
  [[ -n "$line" ]] || return 1
  printf '%s' "${line#*=}"
}

choose_port() {
  local var_name="$1"
  local default_port="$2"
  local fallback_start="$3"
  local container_name="$4"
  local current_port="${!var_name:-$default_port}"

  if ! port_listening "$current_port" || port_owned_by_container "$current_port" "$container_name"; then
    export "$var_name=$current_port"
    return
  fi

  local candidate
  for candidate in $(seq "$fallback_start" "$((fallback_start + 199))"); do
    if ! port_listening "$candidate"; then
      export "$var_name=$candidate"
      log "$var_name=$current_port is already in use; using $candidate for this startup."
      return
    fi
  done

  die "No free host port found for $var_name near $fallback_start."
}

wait_http() {
  local name="$1"
  local url="$2"
  local timeout_s="${3:-180}"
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

if ! docker compose version >/dev/null 2>&1; then
  die "docker compose is not available."
fi

if [[ ! -f ".env" ]]; then
  if [[ -f ".env.example" ]]; then
    cp .env.example .env
    log "Created .env from .env.example. Review it if you need real API keys or custom model paths."
  else
    die ".env is missing and .env.example was not found."
  fi
fi

scope_mem_dir="${HOST_SCOPEMEM_DIR:-$(env_file_value HOST_SCOPEMEM_DIR || true)}"
scope_mem_dir="${scope_mem_dir:-../memory/ScopeMem}"
if [[ "$scope_mem_dir" != /* ]]; then
  scope_mem_dir="${ROOT_DIR}/${scope_mem_dir}"
fi
if [[ ! -f "${scope_mem_dir}/src/scopemem/__init__.py" ]]; then
  die "ScopeMem source package not found at ${scope_mem_dir}. Set HOST_SCOPEMEM_DIR to a directory containing src/scopemem/__init__.py."
fi

mkdir -p logs record/tts_audio record/digital_human_outputs record/digital_human_faces .runtime

if [[ "${CHATROBOT_SKIP_ENV_CHECK:-0}" != "1" ]]; then
  if command -v python3 >/dev/null 2>&1 && [[ -f "tools/check_env.py" ]]; then
    log "Checking .env configuration."
    python3 tools/check_env.py --quiet-ok || die ".env configuration check failed. Fix .env or set CHATROBOT_SKIP_ENV_CHECK=1 to bypass temporarily."
  else
    log "Skipping .env configuration check because python3 or tools/check_env.py is unavailable."
  fi
fi

if [[ "${CHATROBOT_BUILD_FRONTEND_LOCAL:-1}" == "1" ]]; then
  if command -v npm >/dev/null 2>&1; then
    log "Building frontend static assets from ./frontend."
    (cd frontend && npm run build) || die "frontend build failed."
  else
    log "Skipping frontend build because npm is not available; existing frontend/dist will be served."
  fi
fi

if [[ -z "${CHATROBOT_TTS_ENABLED}" ]]; then
  CHATROBOT_TTS_ENABLED="${TTS_ENABLED:-$(env_file_value TTS_ENABLED || true)}"
fi
CHATROBOT_TTS_ENABLED="${CHATROBOT_TTS_ENABLED:-1}"
CHATROBOT_TTS_ENABLED="$(normalize_bool "$CHATROBOT_TTS_ENABLED")"
export CHATROBOT_TTS_ENABLED
export TTS_ENABLED="$CHATROBOT_TTS_ENABLED"
export TTS_STREAM_ENABLED="$CHATROBOT_TTS_ENABLED"
if [[ "$CHATROBOT_TTS_ENABLED" == "0" ]]; then
  export ENABLE_TTS_QUICK_ACK=0
  export QWEN_TTS_PRELOAD=0
  export QWEN_TTS_WARMUP=0
  log "TTS is disabled for this startup. Set CHATROBOT_TTS_ENABLED=1 in start_chatrobot.sh or the shell to enable it."
else
  export ENABLE_TTS_QUICK_ACK="${ENABLE_TTS_QUICK_ACK:-1}"
  log "TTS is enabled for this startup. Set CHATROBOT_TTS_ENABLED=0 to skip synthesis during demos."
fi

choose_port REDIS_PORT 6379 16379 chatrobot_rebuild_redis
choose_port LLM_PORT 8000 18000 chatrobot_rebuild_llm
choose_port SPEECH_PORT 8001 18001 chatrobot_rebuild_speech
choose_port COGNITIVE_PORT 8002 18002 chatrobot_rebuild_cognitive
choose_port VISION_PORT 8003 18003 chatrobot_rebuild_vision
FRONTEND_PORT="${FRONTEND_PORT:-80}"
if port_listening "$FRONTEND_PORT" && ! port_owned_by_container "$FRONTEND_PORT" chatrobot_rebuild_frontend; then
  die "FRONTEND_PORT=${FRONTEND_PORT} is already in use. Free host port 80 before running start_chatrobot.sh so ngrok http 80 can reach the frontend."
fi
export FRONTEND_PORT

cat > .runtime/chatrobot_ports.env <<EOF
REDIS_PORT=${REDIS_PORT}
LLM_PORT=${LLM_PORT}
SPEECH_PORT=${SPEECH_PORT}
COGNITIVE_PORT=${COGNITIVE_PORT}
VISION_PORT=${VISION_PORT}
FRONTEND_PORT=${FRONTEND_PORT}
EOF

log "Validating docker compose config."
docker compose -p "$PROJECT_NAME" config --quiet || die "docker compose config validation failed."

up_args=(up -d)
if [[ "${CHATROBOT_BUILD:-0}" == "1" ]]; then
  up_args+=(--build)
fi

log "Starting services with project '$PROJECT_NAME'."
docker compose -p "$PROJECT_NAME" "${up_args[@]}" "$@" || die "docker compose up failed."

if [[ "${CHATROBOT_WAIT_HEALTH:-1}" == "1" ]]; then
  wait_timeout="${CHATROBOT_WAIT_TIMEOUT:-240}"
  wait_http "llm_service" "http://127.0.0.1:${LLM_PORT}/health" "$wait_timeout" || die "llm_service health check timed out."
  wait_http "speech_service" "http://127.0.0.1:${SPEECH_PORT}/health" "$wait_timeout" || die "speech_service health check timed out."
  wait_http "vision_service" "http://127.0.0.1:${VISION_PORT}/health" "$wait_timeout" || die "vision_service health check timed out."
  wait_http "cognitive_service" "http://127.0.0.1:${COGNITIVE_PORT}/health" "$wait_timeout" || die "cognitive_service health check timed out."
  wait_http "frontend" "http://127.0.0.1:${FRONTEND_PORT}/" "$wait_timeout" || die "frontend health check timed out."
fi

log "Startup complete."
log "Frontend:  http://127.0.0.1:${FRONTEND_PORT}/"
log "Cognitive: http://127.0.0.1:${COGNITIVE_PORT}/health"
log "Ports saved to .runtime/chatrobot_ports.env"
