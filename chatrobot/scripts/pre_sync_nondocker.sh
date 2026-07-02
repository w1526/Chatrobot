#!/usr/bin/env bash
set -Eeuo pipefail

SRC_WORKSPACE="${SRC_WORKSPACE:-/mnt/data4/wca/chatrobot_rebuild_workspace}"
REMOTE="${REMOTE:-root@connect.cqa1.seetacloud.com}"
REMOTE_PORT="${REMOTE_PORT:-29746}"
REMOTE_WORKSPACE="${REMOTE_WORKSPACE:-/root/autodl-tmp/chatrobot_rebuild_workspace}"
SSH_OPTS="${SSH_OPTS:--p ${REMOTE_PORT} -o UserKnownHostsFile=/dev/null -o GlobalKnownHostsFile=/dev/null -o StrictHostKeyChecking=no}"

log() {
  printf '[chatrobot:nondocker:presync] %s\n' "$*"
}

log "Pre-syncing static project files to ${REMOTE}:${REMOTE_WORKSPACE}."
ssh ${SSH_OPTS} "$REMOTE" "mkdir -p '${REMOTE_WORKSPACE}'"

rsync -aHAX --numeric-ids --info=progress2 \
  -e "ssh ${SSH_OPTS}" \
  --exclude 'chatrobot/.env' \
  --exclude 'chatrobot/.runtime/' \
  --exclude 'chatrobot/runtime/' \
  --exclude 'chatrobot/record/' \
  --exclude 'chatrobot/data/voice_clone/' \
  --exclude 'chatrobot/logs/' \
  "${SRC_WORKSPACE}/chatrobot" \
  "${SRC_WORKSPACE}/memory" \
  "${REMOTE}:${REMOTE_WORKSPACE}/"

log "Pre-sync complete. Production service was not stopped."
log "Compare sizes with: du -sh ${SRC_WORKSPACE}/chatrobot/models and ssh ${REMOTE} du -sh ${REMOTE_WORKSPACE}/chatrobot/models"
