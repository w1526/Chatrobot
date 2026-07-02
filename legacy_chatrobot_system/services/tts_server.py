"""TTS Service（与全栈共用 env_main）
支持 Qwen3 TTS
"""
from __future__ import annotations

import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

LOG_PATH = Path('/app/chatrobot_system/logs/tts_stdout.log')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

app = FastAPI(title='TTS Service')

class TTSRequest(BaseModel):
    text: str
    speaker: str = "default"
    emotion: str = "neutral"

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "tts", "model": "Qwen3-TTS"}

@app.post("/tts/synthesize")
async def synthesize_speech(req: TTSRequest):
    """文本转语音"""
    try:
        logger.info(f"TTS request: {req.text[:60]}... emotion={req.emotion}")
        
        # TODO: 集成 Qwen3 TTS 或其他TTS模型 (当前返回模拟)
        return {
            "status": "success",
            "audio_url": f"/audio/generated_{hash(req.text)}.wav",
            "duration": 5.2,
            "text": req.text
        }
    except Exception as e:
        logger.error(f"TTS failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005)
