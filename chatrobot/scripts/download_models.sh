#!/usr/bin/env bash
set -Eeuo pipefail

# Download ChatRobot runtime models into:
#   /mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models
#
# Defaults prefer Mainland China friendly sources:
#   1) ModelScope for models that are known there
#   2) Hugging Face through https://hf-mirror.com
#
# This script never deletes model files. Existing successful downloads are
# skipped by a .download_complete marker. Interrupted downloads can be rerun.

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot}"
MODEL_ROOT="${MODEL_ROOT:-${PROJECT_ROOT}/models}"
LOG_DIR="${PROJECT_ROOT}/logs"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/download_models_$(date +%Y%m%d_%H%M%S).log}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

USE_MODELSCOPE="${USE_MODELSCOPE:-1}"
USE_HF_MIRROR="${USE_HF_MIRROR:-1}"
DOWNLOAD_DIGITAL_HUMAN="${DOWNLOAD_DIGITAL_HUMAN:-1}"
DOWNLOAD_TTS_CODE="${DOWNLOAD_TTS_CODE:-1}"
DOWNLOAD_FLASHHEAD_CODE="${DOWNLOAD_FLASHHEAD_CODE:-1}"
DOWNLOAD_LIVETALKING_CODE="${DOWNLOAD_LIVETALKING_CODE:-1}"
DOWNLOAD_MUSETALK_CODE="${DOWNLOAD_MUSETALK_CODE:-1}"
DOWNLOAD_MUSETALK_WEIGHTS="${DOWNLOAD_MUSETALK_WEIGHTS:-0}"
DOWNLOAD_MUSETALK_AUX_WEIGHTS="${DOWNLOAD_MUSETALK_AUX_WEIGHTS:-1}"
INCLUDE_LOCAL_LLM="${INCLUDE_LOCAL_LLM:-0}"

# IDOL and EmoTalk public checkpoint locations vary by implementation.
# Set these if you have an exact repo id, for example:
#   IDOL_REPO_ID=owner/repo EMOTALK_REPO_ID=owner/repo bash scripts/download_models.sh
IDOL_REPO_ID="${IDOL_REPO_ID:-}"
EMOTALK_REPO_ID="${EMOTALK_REPO_ID:-}"
MUSETALK_HF_REPO_ID="${MUSETALK_HF_REPO_ID:-TMElyralab/MuseTalk}"

mkdir -p "${LOG_DIR}" "${MODEL_ROOT}"

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "${LOG_FILE}"
}

run_logged() {
  log "+ $*"
  "$@" 2>&1 | tee -a "${LOG_FILE}"
}

need_command() {
  command -v "$1" >/dev/null 2>&1
}

install_python_tooling() {
  if ! need_command "${PYTHON_BIN}"; then
    log "ERROR: ${PYTHON_BIN} not found. Please install Python 3 first."
    exit 1
  fi

  if [[ "${USE_MODELSCOPE}" == "1" ]] && ! need_command modelscope; then
    log "ModelScope CLI not found; installing with Tsinghua PyPI mirror."
    run_logged "${PYTHON_BIN}" -m pip install --user -U -i "${PIP_INDEX_URL}" modelscope
    export PATH="${HOME}/.local/bin:${PATH}"
  fi

  if [[ "${USE_HF_MIRROR}" == "1" ]] && ! need_command hf && ! need_command huggingface-cli; then
    log "Hugging Face CLI not found; installing with Tsinghua PyPI mirror."
    run_logged "${PYTHON_BIN}" -m pip install --user -U -i "${PIP_INDEX_URL}" "huggingface_hub[cli]"
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
}

is_done() {
  [[ -f "$1/.download_complete" ]]
}

mark_done() {
  mkdir -p "$1"
  {
    printf 'downloaded_at=%s\n' "$(date -Iseconds)"
    printf 'source=%s\n' "$2"
  } > "$1/.download_complete"
}

download_modelscope() {
  local model_id="$1"
  local dest="$2"

  if [[ "${USE_MODELSCOPE}" != "1" ]]; then
    return 1
  fi
  if ! need_command modelscope; then
    return 1
  fi

  mkdir -p "${dest}"
  log "Downloading via ModelScope: ${model_id} -> ${dest}"
  if modelscope download --model "${model_id}" --local_dir "${dest}" 2>&1 | tee -a "${LOG_FILE}"; then
    mark_done "${dest}" "modelscope:${model_id}"
    return 0
  fi

  log "ModelScope download failed for ${model_id}; will try fallback if configured."
  return 1
}

download_hf() {
  local repo_id="$1"
  local dest="$2"

  if [[ "${USE_HF_MIRROR}" != "1" ]]; then
    return 1
  fi

  mkdir -p "${dest}"
  export HF_ENDPOINT
  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

  log "Downloading via Hugging Face mirror ${HF_ENDPOINT}: ${repo_id} -> ${dest}"
  if need_command hf; then
    if hf download "${repo_id}" --local-dir "${dest}" 2>&1 | tee -a "${LOG_FILE}"; then
      mark_done "${dest}" "hf:${repo_id}"
      return 0
    fi
  elif need_command huggingface-cli; then
    if huggingface-cli download "${repo_id}" --local-dir "${dest}" 2>&1 | tee -a "${LOG_FILE}"; then
      mark_done "${dest}" "hf:${repo_id}"
      return 0
    fi
  fi

  log "Hugging Face mirror download failed for ${repo_id}."
  return 1
}

download_model() {
  local name="$1"
  local dest="$2"
  local modelscope_id="$3"
  local hf_id="$4"

  if is_done "${dest}"; then
    log "SKIP ${name}: already marked complete at ${dest}"
    return 0
  fi

  log "START ${name}"
  if [[ -n "${modelscope_id}" ]] && download_modelscope "${modelscope_id}" "${dest}"; then
    log "DONE ${name}"
    return 0
  fi

  if [[ -n "${hf_id}" ]] && download_hf "${hf_id}" "${dest}"; then
    log "DONE ${name}"
    return 0
  fi

  log "ERROR ${name}: all configured download methods failed."
  return 1
}

download_git_repo() {
  local name="$1"
  local repo_url="$2"
  local dest="$3"
  local enabled="${4:-${DOWNLOAD_TTS_CODE}}"

  if [[ "${enabled}" != "1" ]]; then
    log "SKIP ${name}: download flag disabled"
    return 0
  fi
  if is_done "${dest}"; then
    log "SKIP ${name}: already marked complete at ${dest}"
    return 0
  fi
  if [[ -d "${dest}/.git" ]]; then
    log "SKIP ${name}: git repo already exists at ${dest}; not pulling automatically."
    mark_done "${dest}" "existing-git:${repo_url}"
    return 0
  fi
  if [[ -e "${dest}" ]] && [[ -n "$(find "${dest}" -mindepth 1 -maxdepth 1 2>/dev/null | head -n 1)" ]]; then
    log "SKIP ${name}: ${dest} is not empty; not overwriting."
    return 0
  fi
  if ! need_command git; then
    log "SKIP ${name}: git command not found."
    return 0
  fi

  mkdir -p "$(dirname "${dest}")"
  log "Cloning ${name}: ${repo_url} -> ${dest}"
  if git clone --depth 1 "${repo_url}" "${dest}" 2>&1 | tee -a "${LOG_FILE}"; then
    mark_done "${dest}" "git:${repo_url}"
    return 0
  fi
  log "WARN ${name}: git clone failed. You can manually place code at ${dest}."
  return 0
}

create_qwen_tts_alias() {
  local target="${MODEL_ROOT}/speech/Qwen3-TTS-12Hz-0.6B-Base"
  local alias="${MODEL_ROOT}/speech/Qwen3-TTS"

  if [[ -e "${alias}" ]]; then
    log "SKIP Qwen3-TTS alias: ${alias} already exists."
    return 0
  fi
  if [[ -d "${target}" ]]; then
    ln -s "Qwen3-TTS-12Hz-0.6B-Base" "${alias}"
    log "Created symlink: ${alias} -> Qwen3-TTS-12Hz-0.6B-Base"
  else
    log "WARN Qwen3-TTS alias not created because ${target} does not exist."
  fi
}

download_optional_hf_repo() {
  local name="$1"
  local repo_id="$2"
  local dest="$3"

  if [[ -z "${repo_id}" ]]; then
    mkdir -p "${dest}"
    log "SKIP ${name}: repo id is not configured. Place checkpoints manually at ${dest}, or rerun with ${name}_REPO_ID."
    return 0
  fi
  download_model "${name}" "${dest}" "" "${repo_id}"
}

download_hf_files() {
  local name="$1"
  local repo_id="$2"
  local dest="$3"
  shift 3

  if is_done "${dest}"; then
    log "SKIP ${name}: already marked complete at ${dest}"
    return 0
  fi
  if [[ "${USE_HF_MIRROR}" != "1" ]]; then
    log "SKIP ${name}: USE_HF_MIRROR=0"
    return 0
  fi
  if ! need_command hf && ! need_command huggingface-cli; then
    log "SKIP ${name}: Hugging Face CLI not found."
    return 0
  fi

  mkdir -p "${dest}"
  export HF_ENDPOINT
  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
  log "Downloading selected files via Hugging Face mirror ${HF_ENDPOINT}: ${repo_id} -> ${dest}"
  if need_command hf; then
    if hf download "${repo_id}" --local-dir "${dest}" "$@" 2>&1 | tee -a "${LOG_FILE}"; then
      mark_done "${dest}" "hf:${repo_id}:selected"
      return 0
    fi
  elif need_command huggingface-cli; then
    if huggingface-cli download "${repo_id}" --local-dir "${dest}" "$@" 2>&1 | tee -a "${LOG_FILE}"; then
      mark_done "${dest}" "hf:${repo_id}:selected"
      return 0
    fi
  fi
  log "WARN ${name}: selected-file download failed. Place files manually at ${dest}."
  return 0
}

create_musetalk_model_links() {
  local repo_dir="${MODEL_ROOT}/digital_human/MuseTalk"
  local link_dir="${repo_dir}/models"
  if [[ ! -d "${repo_dir}" ]]; then
    log "SKIP MuseTalk model links: ${repo_dir} does not exist."
    return 0
  fi
  mkdir -p "${link_dir}"
  ln -sfn "../../musetalkV15" "${link_dir}/musetalkV15"
  ln -sfn "../../sd-vae" "${link_dir}/sd-vae"
  ln -sfn "../../whisper" "${link_dir}/whisper"
  ln -sfn "../../dwpose" "${link_dir}/dwpose"
  ln -sfn "../../face-parse-bisent" "${link_dir}/face-parse-bisent"
  log "Ensured MuseTalk model symlinks under ${link_dir}"
}

main() {
  log "ChatRobot model download started"
  log "PROJECT_ROOT=${PROJECT_ROOT}"
  log "MODEL_ROOT=${MODEL_ROOT}"
  log "HF_ENDPOINT=${HF_ENDPOINT}"
  log "PIP_INDEX_URL=${PIP_INDEX_URL}"

  install_python_tooling

  mkdir -p \
    "${MODEL_ROOT}/speech" \
    "${MODEL_ROOT}/embedding" \
    "${MODEL_ROOT}/llm" \
    "${MODEL_ROOT}/digital_human"

  # Speech and emotion
  download_model \
    "Qwen3-ASR-0.6B" \
    "${MODEL_ROOT}/speech/Qwen3-ASR-0.6B" \
    "Qwen/Qwen3-ASR-0.6B" \
    "Qwen/Qwen3-ASR-0.6B"

  download_model \
    "Qwen3-TTS-12Hz-0.6B-Base" \
    "${MODEL_ROOT}/speech/Qwen3-TTS-12Hz-0.6B-Base" \
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base" \
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

  download_model \
    "Qwen3-TTS-12Hz-0.6B-CustomVoice" \
    "${MODEL_ROOT}/speech/Qwen3-TTS-12Hz-0.6B-CustomVoice" \
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice" \
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

  download_git_repo \
    "Qwen3-TTS source code" \
    "https://github.com/QwenLM/Qwen3-TTS.git" \
    "${MODEL_ROOT}/speech/Qwen3-TTS-src"

  create_qwen_tts_alias

  download_model \
    "SenseVoiceSmall" \
    "${MODEL_ROOT}/speech/SenseVoiceSmall" \
    "iic/SenseVoiceSmall" \
    "FunAudioLLM/SenseVoiceSmall"

  # Memory embedding
  download_model \
    "bge-small-zh-v1.5" \
    "${MODEL_ROOT}/embedding/bge-small-zh-v1.5" \
    "BAAI/bge-small-zh-v1.5" \
    "BAAI/bge-small-zh-v1.5"

  # Local LLM is optional because the rebuilt project defaults to DashScope.
  if [[ "${INCLUDE_LOCAL_LLM}" == "1" ]]; then
    download_model \
      "Qwen2.5-32B-Instruct local LLM" \
      "${MODEL_ROOT}/llm/Qwen2.5-32B" \
      "Qwen/Qwen2.5-32B-Instruct" \
      "Qwen/Qwen2.5-32B-Instruct"
  else
    log "SKIP local Qwen2.5-32B: INCLUDE_LOCAL_LLM=0, current service uses DashScope API."
  fi

  # Digital human models. SoulX has a known public HF repo; IDOL/EmoTalk are
  # left configurable because different projects use different checkpoint sets.
  if [[ "${DOWNLOAD_DIGITAL_HUMAN}" == "1" ]]; then
    download_git_repo \
      "LiveTalking realtime digital human service code" \
      "https://github.com/lipku/LiveTalking.git" \
      "${MODEL_ROOT}/digital_human/LiveTalking" \
      "${DOWNLOAD_LIVETALKING_CODE}"

    download_git_repo \
      "MuseTalk inference code" \
      "https://github.com/TMElyralab/MuseTalk.git" \
      "${MODEL_ROOT}/digital_human/MuseTalk" \
      "${DOWNLOAD_MUSETALK_CODE}"

    if [[ "${DOWNLOAD_MUSETALK_WEIGHTS}" == "1" ]]; then
      download_optional_hf_repo \
        "MuseTalk 1.5 weights" \
        "${MUSETALK_HF_REPO_ID}" \
        "${MODEL_ROOT}/digital_human/musetalk"
    else
      log "SKIP MuseTalk 1.5 weights: DOWNLOAD_MUSETALK_WEIGHTS=0"
    fi

    if [[ "${DOWNLOAD_MUSETALK_AUX_WEIGHTS}" == "1" ]]; then
      download_hf_files \
        "MuseTalk SD-VAE" \
        "stabilityai/sd-vae-ft-mse" \
        "${MODEL_ROOT}/digital_human/sd-vae" \
        config.json diffusion_pytorch_model.bin

      download_hf_files \
        "MuseTalk Whisper tiny" \
        "openai/whisper-tiny" \
        "${MODEL_ROOT}/digital_human/whisper" \
        config.json pytorch_model.bin preprocessor_config.json

      download_hf_files \
        "MuseTalk DWPose" \
        "yzd-v/DWPose" \
        "${MODEL_ROOT}/digital_human/dwpose" \
        dw-ll_ucoco_384.pth

      download_hf_files \
        "MuseTalk face-parse-bisent" \
        "ManyOtherFunctions/face-parse-bisent" \
        "${MODEL_ROOT}/digital_human/face-parse-bisent" \
        79999_iter.pth resnet18-5c106cde.pth
    else
      log "SKIP MuseTalk auxiliary weights: DOWNLOAD_MUSETALK_AUX_WEIGHTS=0"
    fi

    download_model \
      "SoulX-FlashHead-1_3B" \
      "${MODEL_ROOT}/digital_human/SoulX-FlashHead" \
      "" \
      "Soul-AILab/SoulX-FlashHead-1_3B"

    download_model \
      "wav2vec2-base-960h for FlashHead" \
      "${MODEL_ROOT}/digital_human/wav2vec2-base-960h" \
      "" \
      "facebook/wav2vec2-base-960h"

    download_git_repo \
      "SoulX-FlashHead inference code" \
      "https://github.com/Soul-AILab/SoulX-FlashHead.git" \
      "${MODEL_ROOT}/digital_human/SoulX-FlashHead-code" \
      "${DOWNLOAD_FLASHHEAD_CODE}"

    create_musetalk_model_links

    download_optional_hf_repo \
      "IDOL" \
      "${IDOL_REPO_ID}" \
      "${MODEL_ROOT}/digital_human/IDOL"

    download_optional_hf_repo \
      "EMOTALK" \
      "${EMOTALK_REPO_ID}" \
      "${MODEL_ROOT}/digital_human/Emotalk"
  else
    log "SKIP digital human models: DOWNLOAD_DIGITAL_HUMAN=0"
  fi

  log "Download task finished. Inspect log: ${LOG_FILE}"
  log "Model tree root: ${MODEL_ROOT}"
}

main "$@"
