#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "${CONFIRM_BUILD:-0}" != "1" ]]; then
  echo "This script builds rebuild images but does not push or delete anything."
  echo "Set CONFIRM_BUILD=1 to proceed, for example:"
  echo "  CONFIRM_BUILD=1 bash scripts/build_images.sh"
  exit 2
fi

docker compose build "$@"
