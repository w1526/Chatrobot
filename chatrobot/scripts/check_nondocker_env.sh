#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PROJECT_ROOT="${PROJECT_ROOT:-$ROOT_DIR}"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
MIN_FREE_GB="${MIN_FREE_GB:-80}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REDIS_PORT="${REDIS_PORT:-6379}"
LLM_PORT="${LLM_PORT:-8000}"
SPEECH_PORT="${SPEECH_PORT:-8001}"
COGNITIVE_PORT="${COGNITIVE_PORT:-8002}"
VISION_PORT="${VISION_PORT:-8003}"
FRONTEND_PORT="${FRONTEND_PORT:-6008}"

errors=0
warnings=0

log() {
  printf '[chatrobot:nondocker:check] %s\n' "$*"
}

warn() {
  warnings=$((warnings + 1))
  printf '[chatrobot:nondocker:check][warn] %s\n' "$*" >&2
}

fail() {
  errors=$((errors + 1))
  printf '[chatrobot:nondocker:check][error] %s\n' "$*" >&2
}

have() {
  command -v "$1" >/dev/null 2>&1
}

port_listening() {
  local port="$1"
  timeout 1 bash -c ":</dev/tcp/127.0.0.1/${port}" >/dev/null 2>&1
}

redis_module_list() {
  if [[ "$REDIS_PORT" == "6379" ]]; then
    redis-cli MODULE LIST
  else
    redis-cli -p "$REDIS_PORT" MODULE LIST
  fi
}

check_command() {
  local name="$1"
  if have "$name"; then
    log "command ok: $name"
  else
    fail "command missing: $name"
  fi
}

if [[ ! -d "$DATA_ROOT" ]]; then
  fail "data root not found: $DATA_ROOT"
else
  free_kb="$(df -Pk "$DATA_ROOT" | awk 'NR == 2 {print $4}')"
  min_kb=$((MIN_FREE_GB * 1024 * 1024))
  if [[ "${free_kb:-0}" -lt "$min_kb" ]]; then
    fail "$DATA_ROOT has less than ${MIN_FREE_GB}G free."
  else
    log "$DATA_ROOT free space ok."
  fi
fi

check_command "$PYTHON_BIN"
check_command node
check_command npm
check_command nginx
check_command redis-stack-server
check_command redis-cli
check_command nvidia-smi

for port in "$FRONTEND_PORT" "$REDIS_PORT" "$LLM_PORT" "$SPEECH_PORT" "$COGNITIVE_PORT" "$VISION_PORT"; do
  if port_listening "$port"; then
    warn "127.0.0.1:${port} is already listening; stop the conflicting process before first startup unless it is ChatRobot."
  else
    log "port available: $port"
  fi
done

if have nvidia-smi; then
  nvidia-smi >/dev/null || fail "nvidia-smi is present but cannot query the GPU."
fi

if have "$PYTHON_BIN"; then
  if "$PYTHON_BIN" - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    print(f"torch import failed: {exc}", file=sys.stderr)
    raise SystemExit(1)
ok = bool(torch.cuda.is_available())
print(f"torch.cuda.is_available()={ok}")
raise SystemExit(0 if ok else 1)
PY
  then
    log "torch CUDA check ok."
  else
    fail "torch.cuda.is_available() is not true in ${PYTHON_BIN}."
  fi
fi

if [[ -f ".env" ]]; then
  "$PYTHON_BIN" tools/check_env.py --quiet-ok || fail ".env validation failed."
else
  warn ".env not found. Copy deploy/nondocker/env.example to .env and fill real secrets."
fi

if redis-cli -p "$REDIS_PORT" ping >/dev/null 2>&1; then
  if redis_module_list | grep -iq search; then
    log "Redis RediSearch module ok."
  else
    fail "Redis is reachable but RediSearch is not loaded. Use Redis Stack Server."
  fi
else
  warn "Redis is not running yet on port ${REDIS_PORT}; start_nondocker.sh will start redis-stack-server."
fi

for path in \
  "$PROJECT_ROOT/cognitive_module" \
  "$PROJECT_ROOT/speech_module" \
  "$PROJECT_ROOT/llm_module" \
  "$PROJECT_ROOT/digital_human_module" \
  "$PROJECT_ROOT/frontend"; do
  [[ -d "$path" ]] || fail "required project path missing: $path"
done

printf '[chatrobot:nondocker:check][summary] %d error(s), %d warning(s).\n' "$errors" "$warnings"
[[ "$errors" -eq 0 ]]
