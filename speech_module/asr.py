"""ASR client and ASR/emotion orchestration."""
from __future__ import annotations

import concurrent.futures
import hashlib
import time
from typing import Any, Dict, List, Optional

import requests

try:
    from cognitive_module.config import ASR_URL
    from cognitive_module.timing import timing_chunk_elapsed
except Exception:
    from config import ASR_URL
    from timing import timing_chunk_elapsed
try:
    from speech_module.audio_utils import _audio_multipart_file
    from speech_module.emotion import _timed_sensevoice_emotion
except Exception:
    from audio_utils import _audio_multipart_file
    from emotion import _timed_sensevoice_emotion
try:
    from record.logging_utils import logger
except Exception:
    from logging_utils import logger

def _audio_multipart_file(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[str, bytes, str]:
    safe_name = (filename or '').strip() or 'audio.webm'
    safe_type = (content_type or '').strip() or 'application/octet-stream'
    return safe_name, audio_bytes, safe_type
def _timed_asr_transcribe(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    session_id: str | None = None,
    chunk_id: int | None = None,
    is_final: bool | None = None,
    vad_verify: bool | None = None,
) -> tuple[bool, str, str, float, List[Dict[str, Any]]]:
    """POST ASR，返回 (ok, raw_text, err_detail, elapsed_ms, service_node_timings)。"""
    t0 = time.perf_counter()
    ok_asr = False
    raw_text = ''
    err_detail = ''
    service_node_timings: List[Dict[str, Any]] = []
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()[:16] if audio_bytes else ''
    try:
        logger.info(
            'asr client request start url=%s bytes=%d sha256=%s filename=%s content_type=%s',
            ASR_URL,
            len(audio_bytes),
            audio_hash,
            filename,
            content_type,
        )
        files = {'file': _audio_multipart_file(audio_bytes, filename, content_type)}
        form_data: dict[str, str] = {}
        if session_id is not None:
            form_data['session_id'] = str(session_id)
        if chunk_id is not None:
            form_data['chunk_id'] = str(chunk_id)
        if is_final is not None:
            form_data['is_final'] = 'true' if is_final else 'false'
        if vad_verify is not None:
            form_data['vad_verify'] = 'true' if vad_verify else 'false'
        r = requests.post(f'{ASR_URL}/asr/transcribe', files=files, data=form_data, timeout=120)
        data = r.json()
        if r.status_code == 200 and data.get('ok'):
            ok_asr = True
            raw_text = data.get('text', '') or ''
            for data_key, node in (
                ('total_ms', 'asr.service_total'),
                ('asr_ms', 'asr.service_model'),
                ('vad_ms', 'asr.service_vad'),
                ('vad_trim_ms', 'asr.service_trim'),
            ):
                value = data.get(data_key)
                if value is not None:
                    service_node_timings.extend(timing_chunk_elapsed(node, value))
            logger.info(
                'asr client request done status=%s ok=%s elapsed_ms=%.2f sha256=%s text_len=%d text_preview=%s',
                r.status_code,
                ok_asr,
                (time.perf_counter() - t0) * 1000,
                audio_hash,
                len(raw_text),
                raw_text[:80],
            )
        else:
            err_detail = str(data.get('error', 'unknown'))
            logger.warning(
                'asr client request non_ok status=%s elapsed_ms=%.2f sha256=%s error=%s body=%s',
                r.status_code,
                (time.perf_counter() - t0) * 1000,
                audio_hash,
                err_detail,
                str(data)[:300],
            )
    except Exception as e:
        err_detail = str(e)
        logger.warning(
            'asr client request failed elapsed_ms=%.2f sha256=%s filename=%s err=%s',
            (time.perf_counter() - t0) * 1000,
            audio_hash,
            filename,
            e,
        )
    return ok_asr, raw_text, err_detail, (time.perf_counter() - t0) * 1000, service_node_timings
def run_asr_and_emotion_for_audio(
    audio_bytes: bytes,
    parallel: bool,
    filename: str | None = None,
    content_type: str | None = None,
    session_id: str | None = None,
    chunk_id: int | None = None,
    is_final: bool | None = None,
    vad_verify: bool | None = None,
) -> tuple[bool, str, str, Optional[str], List[Dict[str, Any]]]:
    """ASR + SenseVoice：parallel=True 时线程池并行；False 时先 ASR 后情绪（显存紧张时优先转写）。"""
    chunks: List[Dict[str, Any]] = []
    if parallel:
        t_par = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_asr = pool.submit(
                _timed_asr_transcribe,
                audio_bytes,
                filename,
                content_type,
                session_id,
                chunk_id,
                is_final,
                vad_verify,
            )
            fut_sv = pool.submit(_timed_sensevoice_emotion, audio_bytes, filename, content_type)
            ok_asr, raw_text, err_detail, ms_asr, asr_service_timings = fut_asr.result()
            emotion_preset, ms_sv = fut_sv.result()
        wall_ms = (time.perf_counter() - t_par) * 1000
        chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
        chunks.extend(asr_service_timings)
        chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
        chunks.extend(timing_chunk_elapsed('asr.parallel_asr_emotion', wall_ms))
        return ok_asr, raw_text, err_detail, emotion_preset, chunks
    ok_asr, raw_text, err_detail, ms_asr, asr_service_timings = _timed_asr_transcribe(
        audio_bytes,
        filename,
        content_type,
        session_id,
        chunk_id,
        is_final,
        vad_verify,
    )
    chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
    chunks.extend(asr_service_timings)
    emotion_preset, ms_sv = _timed_sensevoice_emotion(audio_bytes, filename, content_type)
    chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
    return ok_asr, raw_text, err_detail, emotion_preset, chunks
