#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
MINICONDA_ROOT="${MINICONDA_ROOT:-${DATA_ROOT}/miniconda3}"
FRONTEND_STATIC_ROOT="${FRONTEND_STATIC_ROOT:-/var/www/chatrobot}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs/chatrobot}"

CORE_PYTHON="${CORE_PYTHON:-${MINICONDA_ROOT}/envs/chatrobot-core/bin/python}"
SPEECH_PYTHON="${SPEECH_PYTHON:-${MINICONDA_ROOT}/envs/chatrobot-speech/bin/python}"
VISION_PYTHON="${VISION_PYTHON:-${MINICONDA_ROOT}/envs/chatrobot-vision/bin/python}"

CHATROBOT_WAIT_TIMEOUT="${CHATROBOT_WAIT_TIMEOUT:-600}"
CHATROBOT_BUILD_FRONTEND_LOCAL="${CHATROBOT_BUILD_FRONTEND_LOCAL:-0}"
CHATROBOT_PERSON_ID_LOGIN_ENABLED="${CHATROBOT_PERSON_ID_LOGIN_ENABLED:-1}"
CHATROBOT_MANAGE_PERSON_ID_LOGIN="${CHATROBOT_MANAGE_PERSON_ID_LOGIN:-0}"

log() {
  printf '[chatrobot:start] %s\n' "$*"
}

die() {
  printf '[chatrobot:start][error] %s\n' "$*" >&2
  exit 1
}

have() {
  command -v "$1" >/dev/null 2>&1
}

set_env_value() {
  local key="$1"
  local value="$2"
  local tmp_file

  [[ -f ".env" ]] || die ".env is missing. Restore or create it before starting ChatRobot."
  tmp_file="$(mktemp)"
  if grep -qE "^${key}=" ".env"; then
    sed -E "s|^${key}=.*|${key}=${value}|" ".env" > "$tmp_file"
  else
    cp ".env" "$tmp_file"
    printf '\n%s=%s\n' "$key" "$value" >> "$tmp_file"
  fi
  install -m 600 "$tmp_file" ".env"
  rm -f "$tmp_file"
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || die "Required file not found: $path"
}

require_executable() {
  local path="$1"
  [[ -x "$path" ]] || die "Required executable not found: $path"
}

copy_frontend_static() {
  local dist_dir="${ROOT_DIR}/frontend/dist"
  [[ -f "${dist_dir}/index.html" ]] || die "Frontend dist is missing: ${dist_dir}/index.html"

  install -d -m 0755 "$FRONTEND_STATIC_ROOT"
  if have rsync; then
    rsync -a --delete "${dist_dir}/" "${FRONTEND_STATIC_ROOT}/"
  else
    cp -a "${dist_dir}/." "${FRONTEND_STATIC_ROOT}/"
  fi
  chmod -R a+rX "$FRONTEND_STATIC_ROOT"
  log "Frontend static files are ready at ${FRONTEND_STATIC_ROOT}."
}

write_runtime_nginx_template() {
  local src="${ROOT_DIR}/deploy/nondocker/nginx.conf"
  local dst="${ROOT_DIR}/.runtime/nondocker/nginx.chatrobot-wrapper.conf"
  require_file "$src"
  mkdir -p "$(dirname "$dst")"
  sed -E "s|^[[:space:]]*root .*/frontend/dist;|    root ${FRONTEND_STATIC_ROOT};|" "$src" > "$dst"
  printf '%s\n' "$dst"
}

require_file "scripts/start_nondocker.sh"
require_file "scripts/check_nondocker_env.sh"
require_executable "$CORE_PYTHON"
require_executable "$SPEECH_PYTHON"
require_executable "$VISION_PYTHON"

mkdir -p "$LOG_DIR" ".runtime/nondocker"

if [[ "$CHATROBOT_MANAGE_PERSON_ID_LOGIN" == "1" ]]; then
  set_env_value "AUTH_PERSON_ID_LOGIN_ENABLED" "$CHATROBOT_PERSON_ID_LOGIN_ENABLED"
  log "AUTH_PERSON_ID_LOGIN_ENABLED=${CHATROBOT_PERSON_ID_LOGIN_ENABLED} is set for the current remote flow."
else
  log "Leaving AUTH_PERSON_ID_LOGIN_ENABLED unchanged. Set CHATROBOT_MANAGE_PERSON_ID_LOGIN=1 to update it."
fi

log "Checking .env."
"$CORE_PYTHON" tools/check_env.py --quiet-ok

log "Checking non-Docker runtime prerequisites."
MIN_FREE_GB="${MIN_FREE_GB:-40}" PYTHON_BIN="$CORE_PYTHON" bash scripts/check_nondocker_env.sh

if [[ "$CHATROBOT_BUILD_FRONTEND_LOCAL" == "1" ]]; then
  have npm || die "npm is required when CHATROBOT_BUILD_FRONTEND_LOCAL=1."
  log "Building frontend static assets."
  (cd frontend && npm ci && npm run build)
else
  log "Using existing frontend/dist. Set CHATROBOT_BUILD_FRONTEND_LOCAL=1 to rebuild."
fi

copy_frontend_static
NGINX_CONF_SRC="$(write_runtime_nginx_template)"
export NGINX_CONF_SRC
export CORE_PYTHON SPEECH_PYTHON VISION_PYTHON
export CHATROBOT_BUILD_FRONTEND_LOCAL=0
export CHATROBOT_WAIT_TIMEOUT

log "Starting ChatRobot non-Docker services."
bash scripts/start_nondocker.sh "$@"

if [[ -f ".runtime/chatrobot_ports.env" ]]; then
  # shellcheck disable=SC1091
  source ".runtime/chatrobot_ports.env"
fi

log "Startup complete."
log "Frontend:  http://127.0.0.1:${FRONTEND_PORT:-6008}/"
log "Health:    curl -fsS http://127.0.0.1:8002/health"
log "Logs:      ${LOG_DIR}"
