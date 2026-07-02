#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[check] workspace: $ROOT_DIR"

required_files=(
  "docker-compose.yml"
  ".env.example"
  "cognitive_module/Dockerfile"
  "speech_module/Dockerfile"
  "llm_module/Dockerfile"
  "digital_human_module/Dockerfile"
  "frontend/Dockerfile"
)

for file in "${required_files[@]}"; do
  if [[ ! -f "$file" ]]; then
    echo "[missing] $file" >&2
    exit 1
  fi
  echo "[ok] $file"
done

if [[ ! -f ".env" ]]; then
  echo "[warn] .env is missing. Copy .env.example to .env and fill local paths/API keys before build/start."
fi

if docker compose version >/dev/null 2>&1; then
  docker compose config --quiet
  echo "[ok] docker compose config is syntactically valid"
else
  echo "[warn] docker compose is not available in PATH; skipped compose validation"
fi

echo "[done] Docker config check completed without build/start."
