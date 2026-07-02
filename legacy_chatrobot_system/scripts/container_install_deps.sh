#!/usr/bin/env bash
# 备选：用系统包管理器安装 ffmpeg。ASR 与全栈统一跑在 conda env_main，更推荐：
#   conda install -n env_main -c conda-forge ffmpeg
# 用法（需 root）：bash scripts/container_install_deps.sh
set -euo pipefail

if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
  echo "[install] ffmpeg 已存在：$(command -v ffmpeg)"
  ffmpeg -version | head -1
  exit 0
fi

if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y --no-install-recommends ffmpeg
elif command -v apk >/dev/null 2>&1; then
  apk add --no-cache ffmpeg
elif command -v yum >/dev/null 2>&1; then
  yum install -y ffmpeg
else
  echo "[install] 未识别包管理器，请手动安装 ffmpeg（需含 ffprobe）。" >&2
  exit 1
fi

ffmpeg -version | head -1
ffprobe -version | head -1
echo "[install] 完成。"
