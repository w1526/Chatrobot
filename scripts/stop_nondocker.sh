#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$ROOT_DIR}"
NONDOCKER_RUNTIME_DIR="${PROJECT_ROOT}/.runtime/nondocker"
NGINX_CONF_DST="${NGINX_CONF_DST:-/etc/nginx/conf.d/chatrobot-nondocker.conf}"

log() {
  printf '[chatrobot:nondocker:stop] %s\n' "$*"
}

stop_pid_file() {
  local name="$1"
  local pid_file="${NONDOCKER_RUNTIME_DIR}/${name}.pid"

  if [[ ! -f "$pid_file" ]]; then
    log "$name pid file not found; skipping."
    return 0
  fi

  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -z "$pid" ]]; then
    log "$name pid file is empty; skipping."
    return 0
  fi

  if kill -0 "$pid" >/dev/null 2>&1; then
    log "Stopping $name pid $pid."
    kill "$pid"
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    if kill -0 "$pid" >/dev/null 2>&1; then
      log "$name pid $pid did not exit after TERM; sending KILL."
      kill -9 "$pid"
    fi
  else
    log "$name pid $pid is not running."
  fi
}

for name in cognitive vision speech llm redis; do
  stop_pid_file "$name"
done

if [[ "${CHATROBOT_STOP_NGINX:-0}" == "1" ]]; then
  log "Removing Nginx config ${NGINX_CONF_DST##*/} and reloading nginx."
  if [[ -f "$NGINX_CONF_DST" ]]; then
    if [[ "$(id -u)" -ne 0 && "$NGINX_CONF_DST" == /etc/* ]]; then
      printf '[chatrobot:nondocker:stop][error] root required to remove %s\n' "$NGINX_CONF_DST" >&2
      exit 1
    fi
    rm -f "$NGINX_CONF_DST"
  fi
  if command -v nginx >/dev/null 2>&1 && pgrep -x nginx >/dev/null 2>&1; then
    nginx -t && nginx -s reload
  fi
else
  log "Leaving Nginx running. Set CHATROBOT_STOP_NGINX=1 to remove chatrobot-nondocker.conf."
fi

log "Stop complete."
