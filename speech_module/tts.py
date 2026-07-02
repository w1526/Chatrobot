"""TTS service client."""
from __future__ import annotations

import hashlib
import math
import os
import struct
import time
import wave
from pathlib import Path

import requests

try:
    from cognitive_module.config import ASR_URL
except Exception:
    from config import ASR_URL
try:
    from record.logging_utils import logger
except Exception:
    from logging_utils import logger

_TTS_AUDIO_DIR = Path(__file__).resolve().parents[1] / 'record' / 'tts_audio'
try:
    _TTS_TIMEOUT_SEC = max(10, int(os.getenv('CHATROBOT_TTS_TIMEOUT_SEC', '180')))
except ValueError:
    _TTS_TIMEOUT_SEC = 180
_TTS_PLACEHOLDER_ENABLED = os.getenv('CHATROBOT_TTS_PLACEHOLDER_ON_FAIL', '').strip().lower() in ('1', 'true', 'yes', 'on')


def synthesize_tts(
    text: str,
    emotion: str = 'neutral',
    voice_clone: dict | None = None,
    voice_id: str | None = None,
    voice_provider: str | None = None,
    voice_config: dict | None = None,
) -> str:
    if not text.strip():
        return ''
    t0 = time.perf_counter()
    try:
        logger.info(
            'tts client request start text_len=%d emotion=%s timeout_sec=%d voice_id=%s voice_provider=%s',
            len(text),
            emotion,
            _TTS_TIMEOUT_SEC,
            str(voice_id or '')[:64],
            str(voice_provider or '')[:32],
        )
        if voice_clone:
            ref_path = Path(str(voice_clone.get('reference_audio_path') or ''))
            if not ref_path.exists():
                raise FileNotFoundError(f'voice reference missing: {ref_path}')
            ref_text = str(voice_clone.get('ref_text') or '').strip()
            with ref_path.open('rb') as f:
                resp = requests.post(
                    f'{ASR_URL}/tts/clone',
                    files={'file': (voice_clone.get('filename') or ref_path.name, f, voice_clone.get('content_type') or 'application/octet-stream')},
                    data={
                        'text': text,
                        'ref_text': ref_text,
                        'language': voice_clone.get('language') or 'Chinese',
                        'x_vector_only_mode': 'true' if not ref_text else 'false',
                    },
                    timeout=_TTS_TIMEOUT_SEC,
                )
        else:
            resp = requests.post(
                f'{ASR_URL}/tts/synthesize',
                json={
                    'text': text,
                    'speaker': 'default',
                    'emotion': emotion,
                    'voice_id': str(voice_id or '').strip(),
                    'voice_provider': str(voice_provider or '').strip(),
                    'voice_config': voice_config if isinstance(voice_config, dict) else {},
                },
                timeout=_TTS_TIMEOUT_SEC,
            )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code == 200:
            audio_url = str(data.get('audio_url') or '')
            logger.info(
                'tts client request done status=%s elapsed_ms=%.2f audio_url=%s sample_rate=%s path=%s',
                resp.status_code,
                (time.perf_counter() - t0) * 1000,
                audio_url,
                data.get('sample_rate'),
                data.get('path'),
            )
            return audio_url
        logger.warning(
            'tts client non_ok status=%s elapsed_ms=%.2f body=%s',
            resp.status_code,
            (time.perf_counter() - t0) * 1000,
            str(data)[:300],
        )
    except Exception as e:
        logger.warning('tts synthesize failed elapsed_ms=%.2f err=%s', (time.perf_counter() - t0) * 1000, e)
    if _TTS_PLACEHOLDER_ENABLED:
        logger.warning('tts placeholder tone enabled after failure; returning diagnostic fallback audio')
        return _synthesize_local_placeholder(text, emotion)
    return ''


def _synthesize_local_placeholder(text: str, emotion: str = 'neutral') -> str:
    """Create a tiny local WAV placeholder so downstream voice output has a stable artifact."""
    _TTS_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f'{emotion}:{text}'.encode('utf-8')).hexdigest()[:16]
    path = _TTS_AUDIO_DIR / f'fallback-{digest}.wav'
    if not path.exists():
        sample_rate = 16000
        duration_s = min(1.2, max(0.35, len(text) / 80.0))
        total = int(sample_rate * duration_s)
        amp = 1000
        freq = 440.0 if emotion != 'negative' else 330.0
        with wave.open(str(path), 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            for i in range(total):
                sample = int(amp * math.sin(2 * math.pi * freq * (i / sample_rate)))
                wav.writeframes(struct.pack('<h', sample))
    return f'/audio/{path.name}'
