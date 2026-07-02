#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${CONFIRM_REDIS_RESTORE:-0}" != "1" ]]; then
  printf '[chatrobot:nondocker:redis][error] Refusing to restore Redis data. Set CONFIRM_REDIS_RESTORE=1 on the new server after maintenance sync.\n' >&2
  exit 1
fi

WORKSPACE_ROOT="${WORKSPACE_ROOT:-/root/autodl-tmp/chatrobot_rebuild_workspace}"
REDIS_DATA_DIR="${REDIS_DATA_DIR:-/root/autodl-tmp/redis-data}"
REDIS_BACKUP="${REDIS_BACKUP:-${WORKSPACE_ROOT}/migration_backup/redis_data.tgz}"
REDIS_PORT="${REDIS_PORT:-6379}"

log() {
  printf '[chatrobot:nondocker:redis] %s\n' "$*"
}

if [[ ! -f "$REDIS_BACKUP" ]]; then
  printf '[chatrobot:nondocker:redis][error] Redis backup not found: %s\n' "$REDIS_BACKUP" >&2
  exit 1
fi

if redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1; then
  printf '[chatrobot:nondocker:redis][error] Redis is running on port %s. Stop it before restoring data.\n' "$REDIS_PORT" >&2
  exit 1
fi

if [[ -d "$REDIS_DATA_DIR" ]] && [[ -n "$(find "$REDIS_DATA_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  if [[ "${CONFIRM_REDIS_DATA_OVERWRITE:-0}" != "1" ]]; then
    printf '[chatrobot:nondocker:redis][error] %s is not empty. Set CONFIRM_REDIS_DATA_OVERWRITE=1 to move it aside before restore.\n' "$REDIS_DATA_DIR" >&2
    exit 1
  fi
  backup_existing="${REDIS_DATA_DIR}.backup.$(date +%Y%m%d_%H%M%S)"
  log "Moving existing Redis data to ${backup_existing}."
  mv "$REDIS_DATA_DIR" "$backup_existing"
fi

mkdir -p "$REDIS_DATA_DIR"
log "Restoring redis_data.tgz into ${REDIS_DATA_DIR}."
tar xzf "$REDIS_BACKUP" -C "$REDIS_DATA_DIR"

if [[ -f "${REDIS_DATA_DIR}/dump.rdb" ]]; then
  log "Found dump.rdb."
fi
if find "$REDIS_DATA_DIR" -maxdepth 2 -iname '*aof*' -print -quit | grep -q .; then
  log "Found AOF data."
fi

log "Redis restore complete. Start with: bash scripts/start_nondocker.sh"
