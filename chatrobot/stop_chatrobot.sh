#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PROJECT_NAME="${COMPOSE_PROJECT_NAME:-chatrobot_rebuild}"
export COMPOSE_PROJECT_NAME="$PROJECT_NAME"

log() {
  printf '[chatrobot:stop] %s\n' "$*"
}

if ! docker compose version >/dev/null 2>&1; then
  printf '[chatrobot:stop][error] docker compose is not available.\n' >&2
  exit 1
fi

if [[ "${CHATROBOT_DOWN:-0}" == "1" ]]; then
  log "Stopping and removing containers for project '$PROJECT_NAME' without deleting volumes."
  docker compose -p "$PROJECT_NAME" down --remove-orphans "$@"
else
  log "Stopping containers for project '$PROJECT_NAME'."
  docker compose -p "$PROJECT_NAME" stop "$@"
fi

log "Stop complete."
