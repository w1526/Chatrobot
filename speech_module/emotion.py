"""Speech emotion client."""
from __future__ import annotations

import hashlib
import time
from typing import Optional

import requests

try:
    from cognitive_module.config import SENSEVOICE_EMOTION_TIMEOUT, SENSEVOICE_EMOTION_URL
except Exception:
    from config import SENSEVOICE_EMOTION_TIMEOUT, SENSEVOICE_EMOTION_URL
try:
    from record.logging_utils import logger
except Exception:
    from logging_utils import logger
try:
    from speech_module.audio_utils import _audio_multipart_file
except Exception:
    from audio_utils import _audio_multipart_file

def _audio_multipart_file(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[str, bytes, str]:
    safe_name = (filename or '').strip() or 'audio.webm'
    safe_type = (content_type or '').strip() or 'application/octet-stream'
    return safe_name, audio_bytes, safe_type


def fetch_sensevoice_emotion_coarse(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> Optional[str]:
    """调用 SenseVoice 情绪微服务，返回 coarse 标签；失败返回 None（上层 emotion 为 neutral）。"""
    if not audio_bytes or not SENSEVOICE_EMOTION_URL:
        return None
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()[:16]
    t0 = time.perf_counter()
    try:
        logger.info(
            'sensevoice client request start url=%s bytes=%d sha256=%s filename=%s content_type=%s timeout_sec=%s',
            SENSEVOICE_EMOTION_URL,
            len(audio_bytes),
            audio_hash,
            filename,
            content_type,
            SENSEVOICE_EMOTION_TIMEOUT,
        )
        r = requests.post(
            f'{SENSEVOICE_EMOTION_URL}/emotion/sensevoice',
            files={'file': _audio_multipart_file(audio_bytes, filename, content_type)},
            timeout=SENSEVOICE_EMOTION_TIMEOUT,
        )
        data = r.json() if r.headers.get('content-type', '').startswith('application/json') else {}
        if r.status_code == 200 and data.get('ok'):
            c = (data.get('emotion_coarse') or '').strip()
            if c in ('neutral', 'negative', 'positive', 'curious'):
                logger.info(
                    'sensevoice client request done status=%s elapsed_ms=%.2f sha256=%s emotion=%s raw_preview=%s',
                    r.status_code,
                    (time.perf_counter() - t0) * 1000,
                    audio_hash,
                    c,
                    str(data.get('emotion_raw', ''))[:120],
                )
                return c
        logger.warning(
            'sensevoice emotion not ok status=%s elapsed_ms=%.2f sha256=%s body=%s',
            r.status_code,
            (time.perf_counter() - t0) * 1000,
            audio_hash,
            str(data)[:200],
        )
    except Exception as e:
        logger.warning('sensevoice emotion request failed elapsed_ms=%.2f sha256=%s err=%s', (time.perf_counter() - t0) * 1000, audio_hash, e)
    return None
def _timed_sensevoice_emotion(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[Optional[str], float]:
    """SenseVoice 情绪调用 wall 耗时（与 fetch_sensevoice_emotion_coarse 一致）。"""
    t0 = time.perf_counter()
    emo = fetch_sensevoice_emotion_coarse(audio_bytes, filename, content_type)
    return emo, (time.perf_counter() - t0) * 1000
