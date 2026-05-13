#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PROJECT_NAME="${COMPOSE_PROJECT_NAME:-chatrobot_rebuild}"
export COMPOSE_PROJECT_NAME="$PROJECT_NAME"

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

mkdir -p logs record/tts_audio record/digital_human_outputs .runtime

choose_port REDIS_PORT 6379 16379 chatrobot_rebuild_redis
choose_port LLM_PORT 8000 18000 chatrobot_rebuild_llm
choose_port SPEECH_PORT 8001 18001 chatrobot_rebuild_speech
choose_port COGNITIVE_PORT 8002 18002 chatrobot_rebuild_cognitive_v2
choose_port VISION_PORT 8003 18003 chatrobot_rebuild_vision
choose_port FRONTEND_PORT 8080 18080 chatrobot_rebuild_frontend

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
