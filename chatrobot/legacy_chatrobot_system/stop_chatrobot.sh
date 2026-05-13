#!/usr/bin/env bash
# 停止聊天机器人相关 uvicorn：LLM(8000)、ASR(8001)、SenseVoice(8002)、Vision(8003)、TTS(8005)、Chat(7860)。
# 在容器内执行：cd /app/chatrobot_system && ./stop_chatrobot.sh
# 可选：FORCE=1 ./stop_chatrobot.sh 使用 SIGKILL
set -euo pipefail

FORCE="${FORCE:-0}"
GRACE_SECONDS="${GRACE_SECONDS:-3}"
if [[ "${FORCE}" == "1" || "${FORCE}" == "true" ]]; then
  SIG=(-9)
else
  SIG=()
fi

echo "[stop_chatrobot] 正在结束 uvicorn 进程…"

pkill "${SIG[@]}" -f "uvicorn services.llm_server:app" 2>/dev/null || true
pkill "${SIG[@]}" -f "uvicorn services.asr_server:app" 2>/dev/null || true
pkill "${SIG[@]}" -f "uvicorn services.sensevoice_emotion_server:app" 2>/dev/null || true
pkill "${SIG[@]}" -f "uvicorn services.vision_server:app" 2>/dev/null || true
pkill "${SIG[@]}" -f "uvicorn services.tts_server:app" 2>/dev/null || true
pkill "${SIG[@]}" -f "uvicorn backend.app:app" 2>/dev/null || true

sleep "${GRACE_SECONDS}"

rem="$(pgrep -af "uvicorn services.llm_server:app|uvicorn services.asr_server:app|uvicorn services.sensevoice_emotion_server:app|uvicorn services.vision_server:app|uvicorn services.tts_server:app|uvicorn backend.app:app" 2>/dev/null || true)"
if [[ -n "${rem}" && -z "${SIG[*]}" ]]; then
  echo "[stop_chatrobot] 温和停止超时，自动升级为强制停止…"
  pkill -9 -f "uvicorn services.llm_server:app" 2>/dev/null || true
  pkill -9 -f "uvicorn services.asr_server:app" 2>/dev/null || true
  pkill -9 -f "uvicorn services.sensevoice_emotion_server:app" 2>/dev/null || true
  pkill -9 -f "uvicorn services.vision_server:app" 2>/dev/null || true
  pkill -9 -f "uvicorn services.tts_server:app" 2>/dev/null || true
  pkill -9 -f "uvicorn backend.app:app" 2>/dev/null || true
  sleep 1
fi

rem="$(pgrep -af "uvicorn services.llm_server:app|uvicorn services.asr_server:app|uvicorn services.sensevoice_emotion_server:app|uvicorn services.vision_server:app|uvicorn services.tts_server:app|uvicorn backend.app:app" 2>/dev/null || true)"
if [[ -n "${rem}" ]]; then
  echo "[stop_chatrobot] 仍有残留，可执行: FORCE=1 $0"
  echo "${rem}"
  exit 1
fi

echo "[stop_chatrobot] 已全部停止。"
