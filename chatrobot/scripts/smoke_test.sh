#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -f ".runtime/chatrobot_ports.env" ]]; then
  # shellcheck disable=SC1091
  source ".runtime/chatrobot_ports.env"
fi

: "${LLM_PORT:=8000}"
: "${SPEECH_PORT:=8001}"
: "${COGNITIVE_PORT:=8002}"
: "${VISION_PORT:=8003}"
: "${FRONTEND_PORT:=8080}"

log() {
  printf '[chatrobot:smoke] %s\n' "$*"
}

check_http() {
  local name="$1"
  local url="$2"
  local timeout_s="${CHATROBOT_SMOKE_WAIT_TIMEOUT:-90}"
  local start_ts
  start_ts="$(date +%s)"
  log "Checking $name: $url"
  while true; do
    if curl -fsS --max-time "${CHATROBOT_SMOKE_CURL_TIMEOUT:-10}" "$url" >/dev/null 2>&1; then
      return 0
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      curl -fsS --max-time "${CHATROBOT_SMOKE_CURL_TIMEOUT:-10}" "$url" >/dev/null
      return
    fi
    sleep 3
  done
}

check_http "llm health" "http://127.0.0.1:${LLM_PORT}/health"
check_http "speech health" "http://127.0.0.1:${SPEECH_PORT}/health"
check_http "vision health" "http://127.0.0.1:${VISION_PORT}/health"
check_http "cognitive health" "http://127.0.0.1:${COGNITIVE_PORT}/health"
check_http "frontend" "http://127.0.0.1:${FRONTEND_PORT}/"

session_id="smoke-$(date +%s)"
body="$(
  curl -fsS --max-time "${CHATROBOT_SMOKE_CHAT_TIMEOUT:-30}" \
    -H 'Content-Type: application/json' \
    -d "{\"session_id\":\"${session_id}\",\"text\":\"提醒我\"}" \
    "http://127.0.0.1:${COGNITIVE_PORT}/api/chat/text"
)"

CHATROBOT_SMOKE_BODY="$body" python3 -c 'import json, os, sys
data = json.loads(os.environ["CHATROBOT_SMOKE_BODY"])
resp = str(data.get("response", "")).strip()
if not resp:
    raise SystemExit("empty chat response")
print("[chatrobot:smoke] Chat response:", resp[:160])
print("[chatrobot:smoke] Risk level:", data.get("risk_level", ""))
'

frontend_body="$(
  curl -fsS --max-time "${CHATROBOT_SMOKE_CHAT_TIMEOUT:-30}" \
    -H 'Content-Type: application/json' \
    -d "{\"session_id\":\"${session_id}-frontend\",\"text\":\"提醒我\"}" \
    "http://127.0.0.1:${FRONTEND_PORT}/api/chat/text"
)"

CHATROBOT_SMOKE_BODY="$frontend_body" python3 -c 'import json, os
data = json.loads(os.environ["CHATROBOT_SMOKE_BODY"])
resp = str(data.get("response", "")).strip()
if not resp:
    raise SystemExit("empty frontend-proxied chat response")
print("[chatrobot:smoke] Frontend-proxied API response:", resp[:160])
'

log "Smoke test passed."
