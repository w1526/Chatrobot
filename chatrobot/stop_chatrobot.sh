#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CHATROBOT_STOP_NGINX="${CHATROBOT_STOP_NGINX:-1}"

log() {
  printf '[chatrobot:stop] %s\n' "$*"
}

die() {
  printf '[chatrobot:stop][error] %s\n' "$*" >&2
  exit 1
}

[[ -f "scripts/stop_nondocker.sh" ]] || die "Required file not found: scripts/stop_nondocker.sh"

export CHATROBOT_STOP_NGINX
log "Stopping ChatRobot non-Docker services."
bash scripts/stop_nondocker.sh "$@"

log "Stop complete."
log "Set CHATROBOT_STOP_NGINX=0 to keep the nginx ChatRobot config installed during stop."
