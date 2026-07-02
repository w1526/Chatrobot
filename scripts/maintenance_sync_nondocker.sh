#!/usr/bin/env bash
set -Eeuo pipefail

if [[ "${CONFIRM_MAINTENANCE_WINDOW:-0}" != "1" ]]; then
  printf '[chatrobot:nondocker:maintenance][error] Refusing to stop or sync live data. Set CONFIRM_MAINTENANCE_WINDOW=1 during the approved maintenance window.\n' >&2
  exit 1
fi

SRC_WORKSPACE="${SRC_WORKSPACE:-/mnt/data4/wca/chatrobot_rebuild_workspace}"
SRC_PROJECT="${SRC_PROJECT:-${SRC_WORKSPACE}/chatrobot}"
REDIS_VOLUME_DIR="${REDIS_VOLUME_DIR:-/mnt/data4/wca/docker/volumes/chatrobot_rebuild_redis_data/_data}"
BACKUP_DIR="${BACKUP_DIR:-/tmp/chatrobot_migration_20260619_nondocker}"
REMOTE="${REMOTE:-root@connect.cqa1.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-29746}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-/root/autodl-tmp/chatrobot_rebuild_workspace}"
REMOTE_BACKUP_DIR="${REMOTE_BACKUP_DIR:-${REMOTE_WORKSPACE}/migration_backup}"
SSH_OPTS="${SSH_OPTS:--p ${REMOTE_PORT} -o UserKnownHostsFile=/dev/null -o GlobalKnownHostsFile=/dev/null -o StrictHostKeyChecking=no}"

log() {
  printf '[chatrobot:nondocker:maintenance] %s\n' "$*"
}

log "Stopping current ChatRobot service inside the approved maintenance window."
cd "$SRC_PROJECT"
./stop_chatrobot.sh

mkdir -p "$BACKUP_DIR"
log "Packing Redis data from ${REDIS_VOLUME_DIR}."
tar czf "${BACKUP_DIR}/redis_data.tgz" -C "$REDIS_VOLUME_DIR" .
tar tzf "${BACKUP_DIR}/redis_data.tgz" >/dev/null

log "Preparing remote backup directory."
ssh ${SSH_OPTS} "$REMOTE" "mkdir -p '${REMOTE_BACKUP_DIR}' '${REMOTE_WORKSPACE}/chatrobot'"

log "Syncing runtime, record, data, .env, and redis_data.tgz."
rsync -aHAX --numeric-ids --delete --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  "${SRC_PROJECT}/runtime/" \
  "${REMOTE}:${REMOTE_WORKSPACE}/chatrobot/runtime/"

rsync -aHAX --numeric-ids --delete --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  "${SRC_PROJECT}/record/" \
  "${REMOTE}:${REMOTE_WORKSPACE}/chatrobot/record/"

rsync -aHAX --numeric-ids --delete --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  "${SRC_PROJECT}/data/" \
  "${REMOTE}:${REMOTE_WORKSPACE}/chatrobot/data/"

rsync -aH --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  "${SRC_PROJECT}/.env" \
  "${REMOTE}:${REMOTE_WORKSPACE}/chatrobot/.env"

rsync -aH --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  "${BACKUP_DIR}/redis_data.tgz" \
  "${REMOTE}:${REMOTE_BACKUP_DIR}/redis_data.tgz"

ssh ${SSH_OPTS} "$REMOTE" "chmod 600 '${REMOTE_WORKSPACE}/chatrobot/.env'"

log "Maintenance sync complete. Restore Redis on the new server, start non-Docker services, then run smoke tests before switching traffic."
