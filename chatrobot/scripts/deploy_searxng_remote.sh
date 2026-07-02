#!/usr/bin/env bash
set -Eeuo pipefail

# Deploy a local SearXNG instance for the non-Docker 4090 ChatRobot runtime.
# Run this script on the remote server, not on your local workstation.

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-${DATA_ROOT}/chatrobot_rebuild_workspace}"
CHATROBOT_DIR="${CHATROBOT_DIR:-${WORKSPACE_ROOT}/chatrobot}"
SEARXNG_HOME="${SEARXNG_HOME:-${CHATROBOT_DIR}/searxng_runtime}"
SEARXNG_PORT="${SEARXNG_PORT:-8088}"
SEARXNG_HOST="${SEARXNG_HOST:-127.0.0.1}"
SEARXNG_URL="http://${SEARXNG_HOST}:${SEARXNG_PORT}"
SEARXNG_VENV="${SEARXNG_HOME}/venv"
SEARXNG_PY311="${SEARXNG_HOME}/python311"
SEARXNG_SRC="${SEARXNG_HOME}/src"
SEARXNG_CONF="${SEARXNG_HOME}/settings.yml"
SEARXNG_PID="${SEARXNG_HOME}/searxng.pid"
SEARXNG_REPO="${SEARXNG_REPO:-https://github.com/searxng/searxng.git}"
SEARXNG_ARCHIVE_URLS="${SEARXNG_ARCHIVE_URLS:-https://codeload.github.com/searxng/searxng/tar.gz/refs/heads/master https://github.com/searxng/searxng/archive/refs/heads/master.tar.gz}"
SEARXNG_PROXY_URL="${SEARXNG_PROXY_URL:-}"
SEARXNG_PROXY_CANDIDATES="${SEARXNG_PROXY_CANDIDATES:-http://127.0.0.1:7897}"
SEARXNG_NO_PROXY="${SEARXNG_NO_PROXY:-localhost,127.0.0.1,::1}"
GIT_TIMEOUT="${GIT_TIMEOUT:-90}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs/chatrobot}"
SEARXNG_LOG="${LOG_DIR}/searxng.log"
PYTHON_BIN="${PYTHON_BIN:-/root/autodl-tmp/miniconda3/envs/chatrobot-core/bin/python}"
CONDA_BIN="${CONDA_BIN:-/root/miniconda3/bin/conda}"

log() {
  printf '[chatrobot:searxng] %s\n' "$*" >&2
}

die() {
  printf '[chatrobot:searxng][error] %s\n' "$*" >&2
  exit 1
}

have() {
  command -v "$1" >/dev/null 2>&1
}

load_env() {
  local env_file="${CHATROBOT_DIR}/.env"
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
}

python_at_least_311() {
  "$1" - <<'PY'
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY
}

python_version() {
  "$1" - <<'PY'
import sys
print(".".join(map(str, sys.version_info[:3])))
PY
}

ensure_base_python() {
  if [[ -n "${SEARXNG_PYTHON_BIN:-}" ]]; then
    [[ -x "$SEARXNG_PYTHON_BIN" ]] || die "SEARXNG_PYTHON_BIN is not executable: ${SEARXNG_PYTHON_BIN}"
    if ! python_at_least_311 "$SEARXNG_PYTHON_BIN"; then
      die "SEARXNG_PYTHON_BIN must be Python >= 3.11, got $(python_version "$SEARXNG_PYTHON_BIN")."
    fi
    printf '%s\n' "$SEARXNG_PYTHON_BIN"
    return 0
  fi

  if [[ -x "${SEARXNG_PY311}/bin/python" ]] && python_at_least_311 "${SEARXNG_PY311}/bin/python"; then
    printf '%s\n' "${SEARXNG_PY311}/bin/python"
    return 0
  fi

  if [[ -x "$PYTHON_BIN" ]] && python_at_least_311 "$PYTHON_BIN"; then
    printf '%s\n' "$PYTHON_BIN"
    return 0
  fi

  if [[ -x "$CONDA_BIN" ]]; then
    log "Creating dedicated Python 3.11 environment at ${SEARXNG_PY311}."
    "$CONDA_BIN" create -y -p "$SEARXNG_PY311" python=3.11 pip
    printf '%s\n' "${SEARXNG_PY311}/bin/python"
    return 0
  fi

  die "SearXNG needs Python >= 3.11. Set SEARXNG_PYTHON_BIN or install conda at ${CONDA_BIN}."
}

ensure_venv() {
  local base_python="$1"
  if [[ -x "${SEARXNG_VENV}/bin/python" ]]; then
    if python_at_least_311 "${SEARXNG_VENV}/bin/python"; then
      log "Using existing SearXNG virtualenv Python $(python_version "${SEARXNG_VENV}/bin/python")."
      return 0
    fi
    log "Recreating old SearXNG virtualenv Python $(python_version "${SEARXNG_VENV}/bin/python"); Python >= 3.11 is required."
    rm -rf "$SEARXNG_VENV"
  fi

  log "Creating SearXNG virtualenv at ${SEARXNG_VENV} with Python $(python_version "$base_python")."
  "$base_python" -m venv "$SEARXNG_VENV"
}

fetch_source_archive() {
  local archive="${SEARXNG_HOME}/searxng-source.tar.gz"
  local tmp_dir="${SEARXNG_HOME}/src.download"
  local url

  for url in $SEARXNG_ARCHIVE_URLS; do
    log "Trying SearXNG source archive: ${url}"
    rm -rf "$archive" "$tmp_dir"
    mkdir -p "$tmp_dir"
    if curl -fL --retry 2 --connect-timeout 15 --max-time 300 "$url" -o "$archive"; then
      tar -xzf "$archive" -C "$tmp_dir" --strip-components=1
      [[ -f "${tmp_dir}/pyproject.toml" || -f "${tmp_dir}/setup.py" ]] || die "Downloaded SearXNG archive did not contain a Python project."
      rm -rf "$SEARXNG_SRC"
      mv "$tmp_dir" "$SEARXNG_SRC"
      return 0
    fi
  done

  rm -rf "$archive" "$tmp_dir"
  return 1
}

ensure_source() {
  if [[ -f "${SEARXNG_SRC}/pyproject.toml" || -f "${SEARXNG_SRC}/setup.py" ]]; then
    log "Using existing SearXNG source in ${SEARXNG_SRC}."
    return 0
  fi

  if [[ -d "${SEARXNG_SRC}/.git" ]]; then
    log "Updating existing SearXNG source in ${SEARXNG_SRC}."
    if timeout "$GIT_TIMEOUT" git -C "$SEARXNG_SRC" fetch --depth 1 origin && git -C "$SEARXNG_SRC" reset --hard origin/master; then
      return 0
    fi
    if [[ -f "${SEARXNG_SRC}/pyproject.toml" ]]; then
      log "Git update failed; using existing SearXNG checkout."
      return 0
    fi
  fi

  log "Cloning SearXNG source to ${SEARXNG_SRC}."
  rm -rf "$SEARXNG_SRC"
  if timeout "$GIT_TIMEOUT" git clone --depth 1 "$SEARXNG_REPO" "$SEARXNG_SRC"; then
    return 0
  fi

  log "Git clone failed; falling back to source archive download."
  if fetch_source_archive; then
    return 0
  fi

  die "Unable to fetch SearXNG source from git or archive URLs."
}

port_listening() {
  local port="$1"
  timeout 1 bash -c ":</dev/tcp/127.0.0.1/${port}" >/dev/null 2>&1
}

wait_http() {
  local url="$1"
  local timeout_s="${2:-45}"
  local start_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -fsS --max-time 5 "$url" >/dev/null 2>&1; then
      return 0
    fi
    if (( "$(date +%s)" - start_ts >= timeout_s )); then
      return 1
    fi
    sleep 2
  done
}

proxy_works() {
  local proxy_url="$1"
  curl -I -fsS --proxy "$proxy_url" --connect-timeout 5 --max-time 10 https://www.google.com >/dev/null 2>&1
}

configure_searxng_proxy() {
  local candidate=""
  if [[ -n "$SEARXNG_PROXY_URL" ]]; then
    candidate="$SEARXNG_PROXY_URL"
    if ! proxy_works "$candidate"; then
      log "Configured SearXNG proxy is not reachable right now: ${candidate}"
      candidate=""
    fi
  fi

  if [[ -z "$candidate" ]]; then
    for candidate in $SEARXNG_PROXY_CANDIDATES; do
      if proxy_works "$candidate"; then
        SEARXNG_PROXY_URL="$candidate"
        log "Auto-detected SearXNG outbound proxy: ${SEARXNG_PROXY_URL}"
        break
      fi
    done
  fi

  if [[ -z "$SEARXNG_PROXY_URL" ]]; then
    log "No outbound proxy configured for SearXNG; remote search engines must be reachable directly."
    return 0
  fi

  export HTTP_PROXY="$SEARXNG_PROXY_URL"
  export HTTPS_PROXY="$SEARXNG_PROXY_URL"
  export ALL_PROXY="$SEARXNG_PROXY_URL"
  export http_proxy="$SEARXNG_PROXY_URL"
  export https_proxy="$SEARXNG_PROXY_URL"
  export all_proxy="$SEARXNG_PROXY_URL"
  export NO_PROXY="$SEARXNG_NO_PROXY"
  export no_proxy="$SEARXNG_NO_PROXY"
}

set_env_value() {
  local key="$1"
  local value="$2"
  local env_file="${CHATROBOT_DIR}/.env"
  [[ -f "$env_file" ]] || die ".env not found: ${env_file}"
  if grep -q "^${key}=" "$env_file"; then
    sed -i "s|^${key}=.*|${key}=${value}|" "$env_file"
  else
    printf '\n%s=%s\n' "$key" "$value" >> "$env_file"
  fi
}

stop_pid_file() {
  local pid_file="$1"
  if [[ ! -f "$pid_file" ]]; then
    return 0
  fi
  local pid
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  if kill -0 "$pid" >/dev/null 2>&1; then
    log "Stopping existing SearXNG pid ${pid}."
    kill "$pid" || true
    for _ in $(seq 1 15); do
      if ! kill -0 "$pid" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill -9 "$pid" || true
    fi
  fi
}

restart_cognitive() {
  local pid_file="${CHATROBOT_DIR}/.runtime/nondocker/cognitive.pid"
  local core_python="${CORE_PYTHON:-/root/autodl-tmp/miniconda3/envs/chatrobot-core/bin/python}"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" >/dev/null 2>&1; then
      log "Stopping cognitive service pid ${pid}."
      kill "$pid" || true
      for _ in $(seq 1 20); do
        if ! kill -0 "$pid" >/dev/null 2>&1; then
          break
        fi
        sleep 1
      done
      if kill -0 "$pid" >/dev/null 2>&1; then
        kill -9 "$pid" || true
      fi
    fi
  fi
  log "Starting non-Docker services; already-running services will be reused."
  (
    cd "$CHATROBOT_DIR"
    CORE_PYTHON="$core_python" bash scripts/start_nondocker.sh
  )
}

log "Preparing directories."
[[ -d "$CHATROBOT_DIR" ]] || die "ChatRobot directory not found: ${CHATROBOT_DIR}"
mkdir -p "$SEARXNG_HOME" "$LOG_DIR"
load_env

have curl || die "curl is required."
have git || die "git is required."
have sed || die "sed is required."
have tar || die "tar is required."
have timeout || die "timeout is required."
have "$PYTHON_BIN" || die "Python command not found: ${PYTHON_BIN}"

configure_searxng_proxy

if port_listening "$SEARXNG_PORT"; then
  log "Port ${SEARXNG_PORT} is already listening; the script will still verify ${SEARXNG_URL}."
fi

BASE_PYTHON="$(ensure_base_python)"
ensure_venv "$BASE_PYTHON"

log "Installing/updating SearXNG Python packages."
"${SEARXNG_VENV}/bin/python" -m pip install -U pip wheel setuptools

ensure_source

"${SEARXNG_VENV}/bin/python" -m pip install -U pyyaml msgspec typing-extensions pybind11
(
  cd "$SEARXNG_SRC"
  if [[ -f pyproject.toml ]]; then
    "${SEARXNG_VENV}/bin/python" -m pip install --use-pep517 --no-build-isolation -e .
  else
    [[ -f requirements.txt ]] && "${SEARXNG_VENV}/bin/python" -m pip install -U -r requirements.txt
    [[ -f requirements-server.txt ]] && "${SEARXNG_VENV}/bin/python" -m pip install -U -r requirements-server.txt
    "${SEARXNG_VENV}/bin/python" -m pip install -U --no-build-isolation -e .
  fi
)

SEARXNG_OUTGOING_BLOCK=""
if [[ -n "$SEARXNG_PROXY_URL" ]]; then
  log "Writing SearXNG outgoing proxy settings for ${SEARXNG_PROXY_URL}."
  SEARXNG_OUTGOING_BLOCK="$(cat <<EOF
outgoing:
  request_timeout: 10.0
  max_request_timeout: 15.0
  proxies:
    all://:
      - ${SEARXNG_PROXY_URL}

EOF
)"
fi

log "Writing SearXNG settings to ${SEARXNG_CONF}."
cat > "$SEARXNG_CONF" <<YAML
use_default_settings: true

general:
  debug: false
  instance_name: "ChatRobot SearXNG"

search:
  safe_search: 0
  autocomplete: ""
  default_lang: "zh-CN"
  formats:
    - html
    - json

server:
  bind_address: "${SEARXNG_HOST}"
  port: ${SEARXNG_PORT}
  secret_key: "chatrobot-local-searxng-change-me"
  limiter: false
  public_instance: false

${SEARXNG_OUTGOING_BLOCK}
engines:
  - name: bing
    disabled: false
  - name: duckduckgo
    disabled: false
  - name: wikipedia
    disabled: false
  - name: arxiv
    disabled: false
YAML

stop_pid_file "$SEARXNG_PID"

log "Starting SearXNG on ${SEARXNG_URL}."
(
  export SEARXNG_SETTINGS_PATH="$SEARXNG_CONF"
  export PYTHONPATH="$SEARXNG_SRC"
  cd "$SEARXNG_SRC"
  nohup "${SEARXNG_VENV}/bin/python" -m searx.webapp >>"$SEARXNG_LOG" 2>&1 &
  printf '%s\n' "$!" > "$SEARXNG_PID"
)

if ! wait_http "${SEARXNG_URL}/search?q=chatrobot&format=json" 60; then
  tail -120 "$SEARXNG_LOG" >&2 || true
  die "SearXNG did not become healthy at ${SEARXNG_URL}."
fi

log "SearXNG JSON search endpoint is reachable."

log "Updating ChatRobot .env keys without printing secrets."
set_env_value "SEARXNG_BASE_URL" "$SEARXNG_URL"
set_env_value "SEARXNG_HTTP_TIMEOUT" "10"
chmod 600 "${CHATROBOT_DIR}/.env"

restart_cognitive

log "Verifying ChatRobot cognitive health search block."
if ! curl -fsS --max-time 10 "http://127.0.0.1:8002/health" >/tmp/chatrobot_health.json; then
  die "Cognitive health endpoint is not reachable after restart."
fi

python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path('/tmp/chatrobot_health.json').read_text())
search = data.get('search') or {}
print('[chatrobot:searxng] health.search.provider=' + str(search.get('provider')))
print('[chatrobot:searxng] health.search.configured=' + str(search.get('configured')))
print('[chatrobot:searxng] health.search.fallback=' + str(search.get('fallback')))
if search.get('provider') != 'searxng' or not search.get('configured'):
    raise SystemExit('ChatRobot health does not report configured SearXNG search')
PY

log "Done. ChatRobot SEARXNG_BASE_URL=${SEARXNG_URL}"
log "SearXNG log: ${SEARXNG_LOG}"
