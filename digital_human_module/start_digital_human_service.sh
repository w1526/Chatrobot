#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export DIGITAL_HUMAN_2D="${DIGITAL_HUMAN_2D:-FlashHead}"
export DIGITAL_HUMAN_STREAM_MODE="${DIGITAL_HUMAN_STREAM_MODE:-flashhead_frames}"
export VISION_PORT="${VISION_PORT:-8003}"

mkdir -p logs record/digital_human_outputs record/digital_human_faces

exec docker compose up -d vision_service
