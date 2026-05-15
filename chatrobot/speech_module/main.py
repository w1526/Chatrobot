"""
Speech & Emotion 统一微服务 (ASR + SenseVoice + TTS)
职责：在同一个容器内统一管理语音处理相关的深度学习模型，提供高并发的异步 HTTP 接口。
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Any, Optional, Tuple

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import torch
except Exception as exc:  # pragma: no cover - depends on image build profile
    torch = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = str(exc)
else:
    TORCH_IMPORT_ERROR = None

def _runtime_path(primary: str, fallback: str) -> Path:
    for raw in (primary, fallback):
        path = Path(raw)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return path
        except Exception:
            continue
    path = Path(fallback)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _runtime_dir(primary: str, fallback: str) -> Path:
    for raw in (primary, fallback):
        path = Path(raw)
        try:
            path.mkdir(parents=True, exist_ok=True)
            return path
        except Exception:
            continue
    path = Path(fallback)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ================= 配置与路径统一 =================
LOG_PATH = _runtime_path(os.getenv('SPEECH_LOG_PATH', '/app/logs/speech_service.log'), '/tmp/chatrobot/logs/speech_service.log')

# 模型路径 (挂载在宿主机的 models 目录下)
QWEN_ASR_MODEL_DIR = Path(os.getenv('QWEN_ASR_MODEL_DIR') or os.getenv('ASR_MODEL_PATH') or '/app/models/Qwen3-ASR-0.6B')
SENSEVOICE_MODEL_DIR = Path(os.getenv('SENSEVOICE_MODEL_DIR') or os.getenv('SENSEVOICE_MODEL_PATH') or '/app/models/SenseVoiceSmall')
QWEN_TTS_CUSTOM_MODEL_DIR = Path(os.getenv('QWEN_TTS_CUSTOM_MODEL_DIR', '/app/models/Qwen3-TTS-12Hz-0.6B-CustomVoice'))
QWEN_TTS_BASE_MODEL_DIR = Path(os.getenv('QWEN_TTS_BASE_MODEL_DIR', '/app/models/Qwen3-TTS-12Hz-0.6B-Base'))
QWEN_TTS_CODE_DIR = Path(os.getenv('QWEN_TTS_CODE_DIR', '/app/qwen3_tts_src'))
QWEN_TTS_OUTPUT_DIR = _runtime_dir(os.getenv('QWEN_TTS_OUTPUT_DIR', '/app/tts_audio'), '/tmp/chatrobot/tts_audio')
QWEN_TTS_DEFAULT_SPEAKER = os.getenv('QWEN_TTS_DEFAULT_SPEAKER', 'Eric').strip() or 'Eric'
QWEN_TTS_DEFAULT_LANGUAGE = os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese').strip() or 'Chinese'
QWEN_TTS_DEVICE = os.getenv('TTS_DEVICE', os.getenv('QWEN_TTS_DEVICE', 'auto')).strip().lower() or 'auto'
TTS_ENABLED = os.getenv('TTS_ENABLED', os.getenv('CHATROBOT_TTS_ENABLED', '1')).strip().lower() in ('1', 'true', 'yes', 'on', '开')
QWEN_TTS_MAX_NEW_TOKENS = max(256, min(4096, int(os.getenv('QWEN_TTS_MAX_NEW_TOKENS', '2048'))))
QWEN_TTS_USE_FLASH_ATTN = os.getenv('QWEN_TTS_USE_FLASH_ATTN', '0').strip().lower() in ('1', 'true', 'yes', 'on')
QWEN_TTS_PRELOAD = os.getenv('QWEN_TTS_PRELOAD', '0').strip().lower() in ('1', 'true', 'yes', 'on')
QWEN_TTS_WARMUP = TTS_ENABLED and os.getenv('QWEN_TTS_WARMUP', '1').strip().lower() in ('1', 'true', 'yes', 'on')
QWEN_TTS_WARMUP_TEXT = os.getenv('QWEN_TTS_WARMUP_TEXT', '你好。').strip() or '你好。'
ENABLE_VOICE_PROFILE_CACHE = os.getenv('ENABLE_VOICE_PROFILE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
VOICE_PROFILE_CACHE_MAX_ITEMS = max(1, int(os.getenv('VOICE_PROFILE_CACHE_MAX_ITEMS', '32')))

ASR_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ASR_MAX_DURATION_SEC = 120.0
ASR_FFMPEG_CONVERT = True
ASR_VAD_VERIFY = os.getenv('ASR_VAD_VERIFY', '1').strip().lower() in ('1', 'true', 'yes', 'on')
ASR_VAD_FRAME_MS = max(10, min(100, int(os.getenv('ASR_VAD_FRAME_MS', '30'))))
ASR_VAD_RMS_THRESHOLD = max(1, int(os.getenv('ASR_VAD_RMS_THRESHOLD', '350')))
ASR_VAD_MIN_SPEECH_MS = max(0, int(os.getenv('ASR_VAD_MIN_SPEECH_MS', '120')))
ASR_VAD_MIN_SPEECH_RATIO = max(0.0, min(1.0, float(os.getenv('ASR_VAD_MIN_SPEECH_RATIO', '0.08'))))
ASR_VAD_TRIM_SILENCE = os.getenv('ASR_VAD_TRIM_SILENCE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
ASR_VAD_TRIM_PADDING_MS = max(0, min(1000, int(os.getenv('ASR_VAD_TRIM_PADDING_MS', '180'))))

# ================= 日志初始化 =================
class LastNFileHandler(logging.FileHandler):
    def __init__(self, filename: Path, n: int = 500, **kwargs):
        self._keep_n = max(1, n)
        super().__init__(filename, **kwargs)

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        try:
            self.flush()
            with open(self.baseFilename, 'r+', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) > self._keep_n:
                    f.seek(0)
                    f.truncate()
                    f.writelines(lines[-self._keep_n:])
        except Exception:
            pass

logger = logging.getLogger('speech_service')
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    fh = LastNFileHandler(LOG_PATH, n=500, mode='a', encoding='utf-8')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

# ================= 音频处理公共工具 =================
def _ffmpeg_ffprobe_paths() -> Tuple[Optional[str], Optional[str]]:
    return shutil.which('ffmpeg'), shutil.which('ffprobe')

def _ffmpeg_available() -> bool:
    ff, _ = _ffmpeg_ffprobe_paths()
    return bool(ff)

def _probe_audio(path: Path) -> dict[str, Any]:
    """Best-effort audio metadata for diagnosing ASR/TTS file flow."""
    _, fp = _ffmpeg_ffprobe_paths()
    info: dict[str, Any] = {'path': str(path), 'exists': path.exists()}
    if path.exists():
        info['bytes'] = path.stat().st_size
    if not fp or not path.exists():
        return info
    try:
        r = subprocess.run(
            [
                fp,
                '-v',
                'error',
                '-select_streams',
                'a:0',
                '-show_entries',
                'stream=sample_rate,channels,codec_name:format=duration',
                '-of',
                'default=noprint_wrappers=1',
                str(path),
            ],
            capture_output=True,
            timeout=10,
        )
        if r.returncode != 0:
            info['probe_error'] = (r.stderr or b'').decode('utf-8', errors='ignore')[:300]
            return info
        for line in (r.stdout or b'').decode('utf-8', errors='ignore').splitlines():
            if '=' not in line:
                continue
            key, value = line.split('=', 1)
            if key == 'duration':
                try:
                    info['duration_sec'] = round(float(value), 3)
                except ValueError:
                    info['duration_sec'] = value
            elif key == 'sample_rate':
                try:
                    info['sample_rate'] = int(value)
                except ValueError:
                    info['sample_rate'] = value
            elif key == 'channels':
                try:
                    info['channels'] = int(value)
                except ValueError:
                    info['channels'] = value
            elif key == 'codec_name':
                info['codec'] = value
    except Exception as e:
        info['probe_error'] = str(e)
    return info

def _log_audio_info(label: str, path: Path, **extra: Any) -> dict[str, Any]:
    info = _probe_audio(path)
    info.update({k: v for k, v in extra.items() if v is not None})
    logger.info('audio.%s %s', label, info)
    return info

def _convert_to_wav_16k_mono(src: Path, dst: Path) -> tuple[bool, str]:
    ff, _ = _ffmpeg_ffprobe_paths()
    if not ff:
        return False, 'ffmpeg_not_found'
    try:
        r = subprocess.run(
            [ff, '-y', '-hide_banner', '-loglevel', 'error', '-i', str(src), '-ac', '1', '-ar', '16000', '-f', 'wav', str(dst)],
            capture_output=True, timeout=120,
        )
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 0:
            return True, ''
        detail = (r.stderr or b'').decode('utf-8', errors='ignore').strip()
        return False, detail[:500] or f'ffmpeg_returncode_{r.returncode}'
    except subprocess.TimeoutExpired:
        return False, 'ffmpeg_timeout'
    except OSError as e:
        return False, str(e)

def _vad_verify_wav(audio_path: Path) -> dict[str, Any]:
    """Lightweight server-side VAD verification for 16-bit mono wav input."""
    info: dict[str, Any] = {
        'enabled': ASR_VAD_VERIFY,
        'frame_ms': ASR_VAD_FRAME_MS,
        'rms_threshold': ASR_VAD_RMS_THRESHOLD,
        'min_speech_ms': ASR_VAD_MIN_SPEECH_MS,
        'min_speech_ratio': ASR_VAD_MIN_SPEECH_RATIO,
        'trim_silence': ASR_VAD_TRIM_SILENCE,
        'trim_padding_ms': ASR_VAD_TRIM_PADDING_MS,
    }
    try:
        with wave.open(str(audio_path), 'rb') as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
        info.update({'channels': channels, 'sample_width': sample_width, 'sample_rate': sample_rate})
        if channels != 1 or sample_width != 2 or sample_rate <= 0:
            info.update({'has_speech': False, 'error': 'unsupported_wav_for_vad'})
            return info
        samples = array('h')
        samples.frombytes(raw)
        if sys.byteorder != 'little':
            samples.byteswap()
        if not samples:
            info.update({'has_speech': False, 'duration_ms': 0, 'speech_ms': 0, 'speech_ratio': 0.0, 'peak': 0})
            return info

        frame_samples = max(1, int(sample_rate * ASR_VAD_FRAME_MS / 1000))
        total_frames = 0
        speech_frames = 0
        first_speech_sample: int | None = None
        last_speech_sample: int | None = None
        peak = 0
        for start in range(0, len(samples), frame_samples):
            frame = samples[start:start + frame_samples]
            if not frame:
                continue
            total_frames += 1
            sum_sq = 0
            for sample in frame:
                abs_sample = abs(sample)
                if abs_sample > peak:
                    peak = abs_sample
                sum_sq += int(sample) * int(sample)
            rms = (sum_sq / max(1, len(frame))) ** 0.5
            if rms >= ASR_VAD_RMS_THRESHOLD:
                speech_frames += 1
                if first_speech_sample is None:
                    first_speech_sample = start
                last_speech_sample = min(len(samples), start + len(frame))

        duration_ms = len(samples) * 1000.0 / sample_rate
        speech_ms = min(duration_ms, speech_frames * ASR_VAD_FRAME_MS)
        speech_ratio = speech_frames / max(1, total_frames)
        has_speech = speech_ms >= ASR_VAD_MIN_SPEECH_MS and speech_ratio >= ASR_VAD_MIN_SPEECH_RATIO
        info.update(
            {
                'has_speech': bool(has_speech),
                'duration_ms': round(duration_ms, 2),
                'speech_ms': round(speech_ms, 2),
                'speech_ratio': round(speech_ratio, 4),
                'peak': int(peak),
            }
        )
        if first_speech_sample is not None and last_speech_sample is not None:
            info.update(
                {
                    'first_speech_ms': round(first_speech_sample * 1000.0 / sample_rate, 2),
                    'last_speech_ms': round(last_speech_sample * 1000.0 / sample_rate, 2),
                    'first_speech_sample': int(first_speech_sample),
                    'last_speech_sample': int(last_speech_sample),
                }
            )
        return info
    except Exception as e:
        info.update({'has_speech': False, 'error': str(e)})
        return info

def _trim_wav_to_vad_speech(audio_path: Path, vad_info: dict[str, Any]) -> tuple[Path, dict[str, Any] | None]:
    """Trim leading/trailing silence using VAD frame boundaries, preserving natural pauses inside speech."""
    if not ASR_VAD_TRIM_SILENCE or not vad_info.get('has_speech'):
        return audio_path, None
    first = vad_info.get('first_speech_sample')
    last = vad_info.get('last_speech_sample')
    if not isinstance(first, int) or not isinstance(last, int) or last <= first:
        return audio_path, None

    with wave.open(str(audio_path), 'rb') as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    if channels != 1 or sample_width != 2 or sample_rate <= 0:
        return audio_path, None

    padding_samples = int(sample_rate * ASR_VAD_TRIM_PADDING_MS / 1000)
    start_sample = max(0, first - padding_samples)
    end_sample = min(frame_count, last + padding_samples)
    if end_sample <= start_sample:
        return audio_path, None

    original_ms = frame_count * 1000.0 / sample_rate
    trimmed_ms = (end_sample - start_sample) * 1000.0 / sample_rate
    # Avoid rewriting when trimming would only save a tiny tail/head; that keeps logs quieter.
    if original_ms - trimmed_ms < ASR_VAD_FRAME_MS:
        return audio_path, {
            'applied': False,
            'reason': 'saved_less_than_one_frame',
            'original_ms': round(original_ms, 2),
            'trimmed_ms': round(trimmed_ms, 2),
        }

    bytes_per_sample = sample_width * channels
    trimmed_raw = raw[start_sample * bytes_per_sample:end_sample * bytes_per_sample]
    trimmed_path = audio_path.with_name('trimmed.wav')
    with wave.open(str(trimmed_path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(sample_width)
        out.setframerate(sample_rate)
        out.writeframes(trimmed_raw)

    trim_info = {
        'applied': True,
        'source_path': str(audio_path),
        'path': str(trimmed_path),
        'padding_ms': ASR_VAD_TRIM_PADDING_MS,
        'start_ms': round(start_sample * 1000.0 / sample_rate, 2),
        'end_ms': round(end_sample * 1000.0 / sample_rate, 2),
        'original_ms': round(original_ms, 2),
        'trimmed_ms': round(trimmed_ms, 2),
        'saved_ms': round(original_ms - trimmed_ms, 2),
    }
    vad_info['trim'] = trim_info
    return trimmed_path, trim_info

def _upload_suffix(filename: str | None, content_type: str | None) -> str:
    ext = Path(filename or '').suffix.lower()
    if ext in {'.wav', '.mp3', '.m4a', '.aac', '.ogg', '.oga', '.webm', '.flac', '.opus'}:
        return ext
    ct = (content_type or '').lower()
    if 'webm' in ct:
        return '.webm'
    if 'ogg' in ct or 'opus' in ct:
        return '.ogg'
    if 'mpeg' in ct or 'mp3' in ct:
        return '.mp3'
    if 'wav' in ct or 'wave' in ct:
        return '.wav'
    if 'flac' in ct:
        return '.flac'
    if 'mp4' in ct or 'm4a' in ct:
        return '.m4a'
    return '.bin'

def _prepare_audio_file(
    audio_bytes: bytes,
    prefix: str,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[Optional[Path], Optional[str]]:
    tag = prefix.rstrip('_') or 'audio'
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()[:16] if audio_bytes else ''
    if len(audio_bytes) > ASR_MAX_UPLOAD_BYTES:
        logger.warning(
            'audio.%s rejected reason=too_large bytes=%d max_bytes=%d filename=%s content_type=%s sha256=%s',
            tag,
            len(audio_bytes),
            ASR_MAX_UPLOAD_BYTES,
            filename,
            content_type,
            audio_hash,
        )
        return None, f'upload_too_large max_bytes={ASR_MAX_UPLOAD_BYTES}'
    if not audio_bytes:
        logger.warning('audio.%s rejected reason=empty filename=%s content_type=%s', tag, filename, content_type)
        return None, 'empty_audio'
    
    suffix = _upload_suffix(filename, content_type)
    raw = Path(tempfile.mkdtemp(prefix=prefix)) / f'upload{suffix}'
    raw.write_bytes(audio_bytes)
    _log_audio_info(
        f'{tag}.raw_saved',
        raw,
        filename=filename,
        content_type=content_type,
        upload_bytes=len(audio_bytes),
        sha256=audio_hash,
    )
    
    if ASR_FFMPEG_CONVERT and _ffmpeg_available():
        wav = raw.parent / 'converted.wav'
        t_convert = time.perf_counter()
        ok, detail = _convert_to_wav_16k_mono(raw, wav)
        if ok:
            converted_info = _log_audio_info(
                f'{tag}.converted',
                wav,
                source_path=str(raw),
                convert_ms=round((time.perf_counter() - t_convert) * 1000, 2),
                sha256=audio_hash,
            )
            duration = converted_info.get('duration_sec')
            if isinstance(duration, (int, float)) and duration > ASR_MAX_DURATION_SEC:
                logger.warning('audio.%s rejected reason=too_long duration_sec=%s max_sec=%s path=%s', tag, duration, ASR_MAX_DURATION_SEC, wav)
                raw.unlink(missing_ok=True)
                wav.unlink(missing_ok=True)
                try:
                    raw.parent.rmdir()
                except OSError:
                    pass
                return None, f'audio_too_long max_sec={ASR_MAX_DURATION_SEC}'
            raw.unlink(missing_ok=True)
            return wav, None
        logger.warning(
            'audio.%s convert_failed filename=%s content_type=%s bytes=%d sha256=%s error=%s',
            tag,
            filename,
            content_type,
            len(audio_bytes),
            audio_hash,
            detail,
        )
        raw.unlink(missing_ok=True)
        return None, f'invalid_audio_format: {detail}'
            
    if suffix == '.wav':
        info = _log_audio_info(f'{tag}.wav_ready', raw, sha256=audio_hash)
        duration = info.get('duration_sec')
        if isinstance(duration, (int, float)) and duration > ASR_MAX_DURATION_SEC:
            logger.warning('audio.%s rejected reason=too_long duration_sec=%s max_sec=%s path=%s', tag, duration, ASR_MAX_DURATION_SEC, raw)
            raw.unlink(missing_ok=True)
            try:
                raw.parent.rmdir()
            except OSError:
                pass
            return None, f'audio_too_long max_sec={ASR_MAX_DURATION_SEC}'
        return raw, None
    raw.unlink(missing_ok=True)
    return None, 'ffmpeg_not_available_for_non_wav_audio'

def _cleanup_audio_workdir(audio_path: Path) -> None:
    parent = audio_path.parent
    try:
        for child in parent.iterdir():
            if child.is_file():
                child.unlink(missing_ok=True)
    except OSError:
        audio_path.unlink(missing_ok=True)
    try:
        parent.rmdir()
    except OSError:
        pass

# ================= 模型全局变量 =================
ASR_MODEL = None
ASR_ERROR = None
SENSEVOICE_MODEL = None
SV_ERROR = None
TTS_CUSTOM_MODEL = None
TTS_BASE_MODEL = None
TTS_CUSTOM_ERROR = None
TTS_BASE_ERROR = None
TTS_LOCK = threading.Lock()
TTS_WARMUP_STATUS: dict[str, Any] = {'enabled': QWEN_TTS_WARMUP, 'done': False, 'error': '', 'elapsed_ms': None}
VOICE_PROFILE_CACHE: dict[str, dict[str, Any]] = {}
VOICE_PROFILE_CACHE_ORDER: list[str] = []
VOICE_PROFILE_CACHE_EVICTIONS = 0
VOICE_PROFILE_CACHE_LOCK = threading.Lock()

# ================= FastAPI 实例 =================
app = FastAPI(title='Speech & Emotion Unified Service')
app.mount('/audio', StaticFiles(directory=str(QWEN_TTS_OUTPUT_DIR)), name='audio')

@app.on_event('startup')
def startup_event() -> None:
    """启动时将两个模型都加载到显存"""
    global ASR_MODEL, ASR_ERROR, SENSEVOICE_MODEL, SV_ERROR

    if torch is None:
        ASR_ERROR = f'torch_not_available: {TORCH_IMPORT_ERROR}'
        SV_ERROR = f'torch_not_available: {TORCH_IMPORT_ERROR}'
        TTS_WARMUP_STATUS.update({'done': False, 'error': ASR_ERROR, 'elapsed_ms': 0})
        logger.error('torch import failed; speech models disabled: %s', TORCH_IMPORT_ERROR)
        return
    
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    # 1. Load ASR
    try:
        from qwen_asr import Qwen3ASRModel
        target = str(QWEN_ASR_MODEL_DIR) if QWEN_ASR_MODEL_DIR.exists() else 'Qwen/Qwen3-ASR-0.6B'
        ASR_MODEL = Qwen3ASRModel.from_pretrained(
            target, 
            dtype=torch.bfloat16 if device == 'cuda:0' else torch.float32, 
            device_map=device
        )
        logger.info(f"ASR Model loaded: {target}")
    except Exception as e:
        ASR_ERROR = str(e)
        logger.error(f"ASR load failed: {e}")

    # 2. Load SenseVoice
    try:
        from funasr import AutoModel
        target = str(SENSEVOICE_MODEL_DIR) if SENSEVOICE_MODEL_DIR.exists() else 'iic/SenseVoiceSmall'
        SENSEVOICE_MODEL = AutoModel(model=target, trust_remote_code=True, device=device)
        logger.info(f"SenseVoice Model loaded: {target}")
    except Exception as e:
        SV_ERROR = str(e)
        logger.error(f"SenseVoice load failed: {e}")

    # 3. Optional TTS preload is deliberately backgrounded. ASR/SenseVoice must
    # become healthy first; TTS warmup can be slow on CPU-only hosts.
    def _preload_tts_in_background() -> None:
        t0 = time.perf_counter()
        try:
            _load_tts_model('custom')
            if QWEN_TTS_WARMUP:
                warm_req = TTSRequest(
                    text=QWEN_TTS_WARMUP_TEXT,
                    speaker=QWEN_TTS_DEFAULT_SPEAKER,
                    emotion='neutral',
                    language=QWEN_TTS_DEFAULT_LANGUAGE,
                )
                _generate_custom_voice(warm_req)
            TTS_WARMUP_STATUS.update({'done': True, 'error': '', 'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2)})
            logger.info('Qwen3-TTS warmup done elapsed_ms=%.2f text_len=%d', TTS_WARMUP_STATUS['elapsed_ms'], len(QWEN_TTS_WARMUP_TEXT))
        except Exception as e:
            TTS_WARMUP_STATUS.update({'done': False, 'error': str(e), 'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2)})
            logger.exception('Qwen3-TTS warmup failed elapsed_ms=%.2f err=%s', TTS_WARMUP_STATUS['elapsed_ms'], e)

    if TTS_ENABLED and QWEN_TTS_PRELOAD:
        threading.Thread(target=_preload_tts_in_background, name='tts-warmup', daemon=True).start()

@app.get('/health')
def health() -> dict[str, Any]:
    return {
        'asr': {'ok': ASR_MODEL is not None, 'error': ASR_ERROR},
        'asr_mode': {
            'transport': 'http_multipart_chunked',
            'streaming': True,
            'vad_verify': ASR_VAD_VERIFY,
            'vad_frame_ms': ASR_VAD_FRAME_MS,
            'vad_rms_threshold': ASR_VAD_RMS_THRESHOLD,
            'vad_min_speech_ms': ASR_VAD_MIN_SPEECH_MS,
            'vad_min_speech_ratio': ASR_VAD_MIN_SPEECH_RATIO,
            'vad_trim_silence': ASR_VAD_TRIM_SILENCE,
            'vad_trim_padding_ms': ASR_VAD_TRIM_PADDING_MS,
            'model_dir': str(QWEN_ASR_MODEL_DIR),
        },
        'sensevoice': {'ok': SENSEVOICE_MODEL is not None, 'error': SV_ERROR},
        'tts': {
            'enabled': TTS_ENABLED,
            'ok': TTS_ENABLED and torch is not None and (QWEN_TTS_CUSTOM_MODEL_DIR.exists() or QWEN_TTS_BASE_MODEL_DIR.exists()),
            'mock': False,
            'lazy_loaded': True,
            'custom_voice_loaded': TTS_CUSTOM_MODEL is not None,
            'base_clone_loaded': TTS_BASE_MODEL is not None,
            'custom_voice_model_dir': str(QWEN_TTS_CUSTOM_MODEL_DIR),
            'base_model_dir': str(QWEN_TTS_BASE_MODEL_DIR),
            'code_dir': str(QWEN_TTS_CODE_DIR),
            'output_dir': str(QWEN_TTS_OUTPUT_DIR),
            'device': QWEN_TTS_DEVICE,
            'custom_error': TTS_CUSTOM_ERROR,
            'base_error': TTS_BASE_ERROR,
            'warmup': dict(TTS_WARMUP_STATUS),
        },
        'torch': {'ok': torch is not None, 'error': TORCH_IMPORT_ERROR},
        'ffmpeg': _ffmpeg_available()
    }

# ================= 路由 1: ASR =================
@app.post('/asr/transcribe')
async def transcribe(
    file: UploadFile = File(...),
    session_id: str = Form(''),
    chunk_id: int = Form(-1),
    is_final: bool = Form(True),
    vad_verify: bool = Form(ASR_VAD_VERIFY),
) -> dict[str, Any]:
    if ASR_MODEL is None:
        return {'ok': False, 'text': '', 'error': ASR_ERROR or 'model_not_loaded'}

    t_total = time.perf_counter()
    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'asr_in_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'text': '', 'error': err}

    try:
        asr_audio_path = audio_path
        vad_info: dict[str, Any] | None = None
        trim_info: dict[str, Any] | None = None
        if vad_verify:
            vad_info = _vad_verify_wav(audio_path)
            logger.info(
                'asr.vad session=%s chunk=%s final=%s path=%s result=%s',
                session_id,
                chunk_id,
                is_final,
                audio_path,
                vad_info,
            )
            if not vad_info.get('has_speech'):
                return {
                    'ok': False,
                    'text': '',
                    'error': 'vad_no_speech',
                    'no_speech': True,
                    'audio_bytes': len(audio_bytes),
                    'vad': vad_info,
                    'streaming': {'session_id': session_id, 'chunk_id': chunk_id, 'is_final': is_final},
                }
            asr_audio_path, trim_info = _trim_wav_to_vad_speech(audio_path, vad_info)
            if trim_info:
                logger.info(
                    'asr.vad_trim session=%s chunk=%s final=%s result=%s',
                    session_id,
                    chunk_id,
                    is_final,
                    trim_info,
                )

        # 使用 asyncio.to_thread 防止阻塞主事件循环
        def _run_asr():
            try:
                return ASR_MODEL.transcribe(audio=str(asr_audio_path), language=None)
            except TypeError:
                return ASR_MODEL.transcribe(audio=str(asr_audio_path))

        logger.info('asr.start path=%s bytes=%d filename=%s content_type=%s', asr_audio_path, asr_audio_path.stat().st_size, file.filename, file.content_type)
        t_asr = time.perf_counter()
        results = await asyncio.to_thread(_run_asr)
        asr_ms = (time.perf_counter() - t_asr) * 1000
        if isinstance(results, list) and results:
            first = results[0]
            text = str(first.get('text', '') if isinstance(first, dict) else getattr(first, 'text', '')).strip()
        elif isinstance(results, dict):
            text = str(results.get('text', '')).strip()
        else:
            text = str(getattr(results, 'text', '')).strip()
        total_ms = (time.perf_counter() - t_total) * 1000
        logger.info(
            'asr.done path=%s asr_ms=%.2f total_ms=%.2f upload_bytes=%d text_len=%d text_preview=%s',
            asr_audio_path,
            asr_ms,
            total_ms,
            len(audio_bytes),
            len(text),
            text[:80],
        )
        
        return {
            'ok': True,
            'text': text,
            'audio_bytes': len(audio_bytes),
            'asr_ms': round(asr_ms, 2),
            'vad': vad_info,
            'vad_trim': trim_info,
            'streaming': {'session_id': session_id, 'chunk_id': chunk_id, 'is_final': is_final},
        }
    except Exception as e:
        logger.exception(f'asr failed: {e}')
        return {'ok': False, 'text': '', 'error': str(e)}
    finally:
        _cleanup_audio_workdir(audio_path)

# ================= 路由 2: SenseVoice Emotion =================
def _extract_emotion_coarse(rich_text: str) -> str:
    s = rich_text.upper()
    if any(k in s for k in ['ANGRY', 'SAD', 'FEAR', 'DISGUSTED', 'CRY']):
        return 'negative'
    if 'HAPPY' in s:
        return 'positive'
    return 'neutral'

@app.post('/emotion/sensevoice')
async def emotion_sensevoice(file: UploadFile = File(...)) -> dict[str, Any]:
    if SENSEVOICE_MODEL is None:
        return {'ok': False, 'emotion_coarse': 'neutral', 'error': SV_ERROR or 'model_not_loaded'}

    t_total = time.perf_counter()
    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'sv_in_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'emotion_coarse': 'neutral', 'error': err}

    try:
        def _run_sv():
            return SENSEVOICE_MODEL.generate(input=str(audio_path), cache={}, language='auto', use_itn=False)
            
        logger.info('sensevoice.start path=%s bytes=%d filename=%s content_type=%s', audio_path, audio_path.stat().st_size, file.filename, file.content_type)
        t_sv = time.perf_counter()
        res = await asyncio.to_thread(_run_sv)
        sv_ms = (time.perf_counter() - t_sv) * 1000
        raw_text = str(res[0].get('text', '')) if (isinstance(res, list) and res and isinstance(res[0], dict)) else ''
        logger.info(
            'sensevoice.done path=%s sv_ms=%.2f total_ms=%.2f raw_preview=%s',
            audio_path,
            sv_ms,
            (time.perf_counter() - t_total) * 1000,
            raw_text[:120],
        )
        
        return {'ok': True, 'emotion_raw': raw_text, 'emotion_coarse': _extract_emotion_coarse(raw_text), 'sensevoice_ms': round(sv_ms, 2)}
    except Exception as e:
        logger.exception(f'sv failed: {e}')
        return {'ok': False, 'emotion_coarse': 'neutral', 'error': str(e)}
    finally:
        _cleanup_audio_workdir(audio_path)

# ================= 路由 3: TTS =================
class TTSRequest(BaseModel):
    text: str
    speaker: str = "default"
    emotion: str = "neutral"
    language: str = QWEN_TTS_DEFAULT_LANGUAGE
    instruct: str = ""


class VoiceProfileSynthesisRequest(BaseModel):
    text: str
    voice_profile_id: str
    language: str = QWEN_TTS_DEFAULT_LANGUAGE


def _tts_disabled_payload() -> dict[str, Any]:
    return {'ok': False, 'error': 'tts_disabled', 'message': 'TTS is disabled by TTS_ENABLED=0'}


def _ensure_qwen_tts_importable() -> None:
    if QWEN_TTS_CODE_DIR.exists() and str(QWEN_TTS_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(QWEN_TTS_CODE_DIR))


def _tts_device() -> str:
    if torch is None:
        raise RuntimeError(f'torch_not_available: {TORCH_IMPORT_ERROR}')
    if QWEN_TTS_DEVICE in ('cpu', 'cuda', 'cuda:0'):
        if QWEN_TTS_DEVICE.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('TTS_DEVICE requests cuda but CUDA is not available')
        return 'cuda:0' if QWEN_TTS_DEVICE == 'cuda' else QWEN_TTS_DEVICE
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def _tts_dtype():
    if torch is None:
        raise RuntimeError(f'torch_not_available: {TORCH_IMPORT_ERROR}')
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def _tts_load_kwargs() -> dict[str, Any]:
    if torch is None:
        raise RuntimeError(f'torch_not_available: {TORCH_IMPORT_ERROR}')
    kwargs: dict[str, Any] = {
        'device_map': _tts_device(),
        'dtype': _tts_dtype(),
    }
    if QWEN_TTS_USE_FLASH_ATTN and torch.cuda.is_available():
        kwargs['attn_implementation'] = 'flash_attention_2'
    return kwargs


def _load_tts_model(kind: str):
    """Lazily load Qwen3-TTS.

    Normal synthesis uses the CustomVoice model. Voice cloning uses the Base
    model because Qwen3-TTS Base is the variant that accepts reference audio.
    Loading happens on first request instead of service startup to avoid
    competing with ASR/SenseVoice GPU memory during boot.
    """
    global TTS_CUSTOM_MODEL, TTS_BASE_MODEL, TTS_CUSTOM_ERROR, TTS_BASE_ERROR
    with TTS_LOCK:
        if kind == 'custom' and TTS_CUSTOM_MODEL is not None:
            return TTS_CUSTOM_MODEL
        if kind == 'base' and TTS_BASE_MODEL is not None:
            return TTS_BASE_MODEL

        try:
            _ensure_qwen_tts_importable()
            from qwen_tts import Qwen3TTSModel

            model_dir = QWEN_TTS_CUSTOM_MODEL_DIR if kind == 'custom' else QWEN_TTS_BASE_MODEL_DIR
            if not model_dir.exists():
                raise FileNotFoundError(f'{kind} model dir not found: {model_dir}')
            logger.info('loading Qwen3-TTS %s model from %s', kind, model_dir)
            model = Qwen3TTSModel.from_pretrained(str(model_dir), **_tts_load_kwargs())
            if kind == 'custom':
                TTS_CUSTOM_MODEL = model
                TTS_CUSTOM_ERROR = None
            else:
                TTS_BASE_MODEL = model
                TTS_BASE_ERROR = None
            logger.info('Qwen3-TTS %s model loaded', kind)
            return model
        except Exception as e:
            if kind == 'custom':
                TTS_CUSTOM_ERROR = str(e)
            else:
                TTS_BASE_ERROR = str(e)
            logger.exception('Qwen3-TTS %s load failed: %s', kind, e)
            raise


def _emotion_instruction(emotion: str) -> str:
    e = (emotion or '').strip().lower()
    if e == 'negative':
        return '用温和、安抚、语速稍慢的语气说。'
    if e == 'positive':
        return '用亲切、轻松、略带笑意的语气说。'
    if e == 'curious':
        return '用清晰、耐心、解释感强的语气说。'
    return '用自然、清楚、亲切的语气说。'


def _speaker_name(speaker: str) -> str:
    s = (speaker or '').strip()
    if not s or s == 'default':
        return QWEN_TTS_DEFAULT_SPEAKER
    return s


def _write_tts_wav(wav, sample_rate: int, prefix: str = 'qwen3_tts') -> tuple[str, Path]:
    stamp = f'{time.time():.6f}'
    digest = hashlib.sha256(stamp.encode('utf-8')).hexdigest()[:16]
    filename = f'{prefix}_{digest}.wav'
    out_path = QWEN_TTS_OUTPUT_DIR / filename
    try:
        import soundfile as sf

        sf.write(str(out_path), wav, sample_rate)
    except Exception:
        import wave

        pcm_bytes, _ = _audio_to_pcm16_bytes(wav)
        with wave.open(str(out_path), 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(int(sample_rate))
            f.writeframes(pcm_bytes)
    _log_audio_info('tts.output_wav', out_path, sample_rate=sample_rate, prefix=prefix)
    return f'/audio/{filename}', out_path


def _audio_to_pcm16_bytes(wav: Any) -> tuple[bytes, int]:
    """Convert Qwen3-TTS output to raw mono pcm_s16le for streaming transport."""
    try:
        import numpy as np

        arr = np.asarray(wav)
        if arr.ndim > 1:
            if arr.shape[-1] <= 8:
                arr = arr.mean(axis=-1)
            else:
                arr = arr.mean(axis=0)
        arr = arr.reshape(-1)
        if arr.dtype == np.int16:
            pcm = arr.astype('<i2', copy=False).tobytes()
        else:
            arr = np.clip(arr.astype(np.float32, copy=False), -1.0, 1.0)
            pcm = (arr * 32767.0).astype('<i2').tobytes()
        return pcm, int(len(pcm) // 2)
    except Exception:
        pass

    try:
        if torch.is_tensor(wav):
            tensor = wav.detach().float().cpu()
            if tensor.ndim > 1:
                if tensor.shape[-1] <= 8:
                    tensor = tensor.mean(dim=-1)
                else:
                    tensor = tensor.mean(dim=0)
            values = tensor.flatten().tolist()
        elif hasattr(wav, 'tolist'):
            values = wav.tolist()
            while values and isinstance(values[0], list):
                values = [sum(row) / max(1, len(row)) for row in values]
        else:
            values = list(wav or [])
        pcm_arr = array('h')
        for value in values:
            sample = max(-1.0, min(1.0, float(value)))
            pcm_arr.append(int(sample * 32767.0))
        if sys.byteorder != 'little':
            pcm_arr.byteswap()
        return pcm_arr.tobytes(), len(pcm_arr)
    except Exception as e:
        logger.exception('tts pcm conversion failed: %s', e)
        raise


def _tts_max_new_tokens_for_text(text: str) -> int:
    # Qwen3-TTS emits many acoustic tokens, but short utterances do not need the
    # global 2048 ceiling. The floor keeps tiny texts from being cut off.
    dynamic = max(256, min(QWEN_TTS_MAX_NEW_TOKENS, len(text) * 12 + 160))
    return int(dynamic)


def _generate_custom_voice(req: TTSRequest, include_pcm: bool = False) -> dict[str, Any]:
    t_total = time.perf_counter()
    text = (req.text or '').strip()
    if not text:
        return {'ok': False, 'error': 'text_empty'}
    model = _load_tts_model('custom')
    instruct = (req.instruct or '').strip() or _emotion_instruction(req.emotion)
    speaker = _speaker_name(req.speaker)
    language = (req.language or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE
    logger.info(
        'tts.custom.start text_len=%d speaker=%s language=%s emotion=%s max_new_tokens=%d',
        len(text),
        speaker,
        language,
        req.emotion,
        _tts_max_new_tokens_for_text(text),
    )

    def _run():
        with TTS_LOCK:
            return model.generate_custom_voice(
                text=text,
                language=language,
                speaker=speaker,
                instruct=instruct,
                max_new_tokens=_tts_max_new_tokens_for_text(text),
            )

    t_generate = time.perf_counter()
    wavs, sr = _run()
    generate_ms = (time.perf_counter() - t_generate) * 1000
    audio_url, out_path = _write_tts_wav(wavs[0], sr, 'qwen3_tts_custom')
    pcm_bytes = b''
    pcm_samples = 0
    if include_pcm:
        pcm_bytes, pcm_samples = _audio_to_pcm16_bytes(wavs[0])
    total_ms = (time.perf_counter() - t_total) * 1000
    logger.info(
        'tts.custom.done path=%s url=%s sample_rate=%s generate_ms=%.2f total_ms=%.2f bytes=%d text_len=%d',
        out_path,
        audio_url,
        sr,
        generate_ms,
        total_ms,
        out_path.stat().st_size if out_path.exists() else 0,
        len(text),
    )
    payload = {
        'ok': True,
        'status': 'success',
        'audio_url': audio_url,
        'sample_rate': sr,
        'speaker': speaker,
        'language': language,
        'emotion': req.emotion,
        'model': str(QWEN_TTS_CUSTOM_MODEL_DIR),
        'path': str(out_path),
        'text': text,
        'generate_ms': round(generate_ms, 2),
        'total_ms': round(total_ms, 2),
    }
    if include_pcm:
        payload.update(
            {
                'channels': 1,
                'format': 'pcm_s16le',
                'pcm_b64': base64.b64encode(pcm_bytes).decode('ascii'),
                'pcm_bytes': len(pcm_bytes),
                'pcm_samples': pcm_samples,
            }
        )
    return payload

@app.post("/tts/synthesize")
async def synthesize_speech(req: TTSRequest):
    """Use Qwen3-TTS CustomVoice to synthesize a real wav file."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    try:
        return await asyncio.to_thread(_generate_custom_voice, req)
    except Exception as e:
        logger.exception('tts synthesize failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts/synthesize_pcm")
async def synthesize_speech_pcm(req: TTSRequest):
    """Synthesize one short TTS segment and return raw PCM for WebSocket chunks."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    try:
        return await asyncio.to_thread(_generate_custom_voice, req, True)
    except Exception as e:
        logger.exception('tts synthesize pcm failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))


def _clone_voice_from_request(
    audio_path: Path,
    target_text: str,
    ref_text: str,
    language: str,
    x_vector_only_mode: bool,
    include_pcm: bool = False,
) -> dict[str, Any]:
    model = _load_tts_model('base')

    def _run():
        with TTS_LOCK:
            return model.generate_voice_clone(
                text=target_text,
                language=(language or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE,
                ref_audio=str(audio_path),
                ref_text=(ref_text or '').strip() or None,
                x_vector_only_mode=bool(x_vector_only_mode),
                max_new_tokens=QWEN_TTS_MAX_NEW_TOKENS,
            )

    logger.info('tts.clone.start ref_path=%s ref_bytes=%d text_len=%d language=%s include_pcm=%s', audio_path, audio_path.stat().st_size, len(target_text), language, include_pcm)
    t_clone = time.perf_counter()
    wavs, sr = _run()
    clone_ms = (time.perf_counter() - t_clone) * 1000
    audio_url, out_path = _write_tts_wav(wavs[0], sr, 'qwen3_tts_clone')
    payload: dict[str, Any] = {
        'ok': True,
        'status': 'success',
        'audio_url': audio_url,
        'sample_rate': sr,
        'language': language,
        'x_vector_only_mode': bool(x_vector_only_mode),
        'model': str(QWEN_TTS_BASE_MODEL_DIR),
        'path': str(out_path),
        'text': target_text,
        'clone_ms': round(clone_ms, 2),
    }
    if include_pcm:
        pcm_bytes, pcm_samples = _audio_to_pcm16_bytes(wavs[0])
        payload.update(
            {
                'channels': 1,
                'format': 'pcm_s16le',
                'pcm_b64': base64.b64encode(pcm_bytes).decode('ascii'),
                'pcm_bytes': len(pcm_bytes),
                'pcm_samples': pcm_samples,
            }
        )
    logger.info('tts.clone.done ref_path=%s out_path=%s url=%s sample_rate=%s clone_ms=%.2f bytes=%d include_pcm=%s', audio_path, out_path, audio_url, sr, clone_ms, out_path.stat().st_size if out_path.exists() else 0, include_pcm)
    return payload


def _voice_profile_get(voice_profile_id: str) -> Optional[dict[str, Any]]:
    if not ENABLE_VOICE_PROFILE_CACHE:
        return None
    key = (voice_profile_id or '').strip()
    if not key:
        return None
    with VOICE_PROFILE_CACHE_LOCK:
        item = VOICE_PROFILE_CACHE.get(key)
        if item is not None:
            item['last_used_at'] = time.time()
            if key in VOICE_PROFILE_CACHE_ORDER:
                VOICE_PROFILE_CACHE_ORDER.remove(key)
            VOICE_PROFILE_CACHE_ORDER.append(key)
        return item


def _voice_profile_put(voice_profile_id: str, item: dict[str, Any]) -> None:
    global VOICE_PROFILE_CACHE_EVICTIONS
    if not ENABLE_VOICE_PROFILE_CACHE:
        return
    key = (voice_profile_id or '').strip()
    if not key:
        return
    with VOICE_PROFILE_CACHE_LOCK:
        if key in VOICE_PROFILE_CACHE_ORDER:
            VOICE_PROFILE_CACHE_ORDER.remove(key)
        VOICE_PROFILE_CACHE[key] = item
        VOICE_PROFILE_CACHE_ORDER.append(key)
        while len(VOICE_PROFILE_CACHE_ORDER) > VOICE_PROFILE_CACHE_MAX_ITEMS:
            old = VOICE_PROFILE_CACHE_ORDER.pop(0)
            if old in VOICE_PROFILE_CACHE:
                VOICE_PROFILE_CACHE.pop(old, None)
                VOICE_PROFILE_CACHE_EVICTIONS += 1


def _prepare_voice_profile(
    audio_path: Path,
    voice_profile_id: str,
    ref_text: str,
    language: str,
    x_vector_only_mode: bool,
) -> dict[str, Any]:
    if not ENABLE_VOICE_PROFILE_CACHE:
        return {'ok': False, 'error': 'voice_profile_cache_disabled'}
    clean_id = (voice_profile_id or '').strip()
    if not clean_id:
        return {'ok': False, 'error': 'voice_profile_id_empty'}
    cached = _voice_profile_get(clean_id)
    if cached is not None:
        return {
            'ok': True,
            'voice_profile_id': clean_id,
            'cache_hit': True,
            'prepare_ms': 0.0,
            'items': len(VOICE_PROFILE_CACHE),
            'evictions': VOICE_PROFILE_CACHE_EVICTIONS,
        }
    if not x_vector_only_mode and not (ref_text or '').strip():
        return {'ok': False, 'error': 'ref_text_required_when_x_vector_only_mode_false'}
    model = _load_tts_model('base')

    def _run():
        with TTS_LOCK:
            return model.create_voice_clone_prompt(
                ref_audio=str(audio_path),
                ref_text=(ref_text or '').strip() or None,
                x_vector_only_mode=bool(x_vector_only_mode),
            )

    logger.info('tts.voice_profile.prepare.start id=%s ref_path=%s bytes=%d language=%s', clean_id, audio_path, audio_path.stat().st_size, language)
    t_prepare = time.perf_counter()
    prompt_items = _run()
    prepare_ms = (time.perf_counter() - t_prepare) * 1000
    _voice_profile_put(
        clean_id,
        {
            'voice_profile_id': clean_id,
            'prompt_items': prompt_items,
            'ref_text': (ref_text or '').strip(),
            'language': (language or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE,
            'x_vector_only_mode': bool(x_vector_only_mode),
            'created_at': time.time(),
            'last_used_at': time.time(),
        },
    )
    logger.info('tts.voice_profile.prepare.done id=%s prepare_ms=%.2f items=%d', clean_id, prepare_ms, len(VOICE_PROFILE_CACHE))
    return {
        'ok': True,
        'voice_profile_id': clean_id,
        'cache_hit': False,
        'prepare_ms': round(prepare_ms, 2),
        'items': len(VOICE_PROFILE_CACHE),
        'evictions': VOICE_PROFILE_CACHE_EVICTIONS,
    }


def _clone_voice_from_profile(
    voice_profile_id: str,
    target_text: str,
    language: str,
    include_pcm: bool = False,
) -> dict[str, Any]:
    clean_id = (voice_profile_id or '').strip()
    text = (target_text or '').strip()
    if not text:
        return {'ok': False, 'error': 'text_empty'}
    item = _voice_profile_get(clean_id)
    if item is None:
        return {'ok': False, 'error': 'voice_profile_not_found', 'voice_profile_id': clean_id}
    model = _load_tts_model('base')
    lang = (language or item.get('language') or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE

    def _run():
        with TTS_LOCK:
            return model.generate_voice_clone(
                text=text,
                language=lang,
                voice_clone_prompt=item.get('prompt_items'),
                max_new_tokens=QWEN_TTS_MAX_NEW_TOKENS,
            )

    logger.info('tts.clone_profile.start id=%s text_len=%d language=%s include_pcm=%s', clean_id, len(text), lang, include_pcm)
    t_clone = time.perf_counter()
    wavs, sr = _run()
    clone_ms = (time.perf_counter() - t_clone) * 1000
    audio_url, out_path = _write_tts_wav(wavs[0], sr, 'qwen3_tts_clone_profile')
    payload: dict[str, Any] = {
        'ok': True,
        'status': 'success',
        'audio_url': audio_url,
        'sample_rate': sr,
        'language': lang,
        'voice_profile_id': clean_id,
        'voice_profile_cache_hit': True,
        'model': str(QWEN_TTS_BASE_MODEL_DIR),
        'path': str(out_path),
        'text': text,
        'clone_ms': round(clone_ms, 2),
    }
    if include_pcm:
        pcm_bytes, pcm_samples = _audio_to_pcm16_bytes(wavs[0])
        payload.update(
            {
                'channels': 1,
                'format': 'pcm_s16le',
                'pcm_b64': base64.b64encode(pcm_bytes).decode('ascii'),
                'pcm_bytes': len(pcm_bytes),
                'pcm_samples': pcm_samples,
            }
        )
    logger.info('tts.clone_profile.done id=%s out_path=%s clone_ms=%.2f bytes=%d include_pcm=%s', clean_id, out_path, clone_ms, out_path.stat().st_size if out_path.exists() else 0, include_pcm)
    return payload


@app.post("/tts/voice_profile/prepare")
async def prepare_voice_profile_endpoint(
    file: UploadFile = File(...),
    voice_profile_id: str = Form(''),
    ref_text: str = Form(''),
    language: str = Form(QWEN_TTS_DEFAULT_LANGUAGE),
    x_vector_only_mode: bool = Form(False),
):
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    clean_id = (voice_profile_id or '').strip()
    if not clean_id:
        clean_id = hashlib.sha256(f'{file.filename or ""}:{time.time():.6f}'.encode('utf-8')).hexdigest()[:16]
    cached = _voice_profile_get(clean_id)
    if cached is not None:
        return {
            'ok': True,
            'voice_profile_id': clean_id,
            'cache_hit': True,
            'prepare_ms': 0.0,
            'items': len(VOICE_PROFILE_CACHE),
            'evictions': VOICE_PROFILE_CACHE_EVICTIONS,
        }
    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'tts_voice_profile_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'error': err or 'invalid_ref_audio'}
    try:
        return await asyncio.to_thread(_prepare_voice_profile, audio_path, clean_id, ref_text, language, x_vector_only_mode)
    except Exception as e:
        logger.exception('tts voice profile prepare failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_audio_workdir(audio_path)


@app.post("/tts/clone_pcm_profile")
async def clone_speech_pcm_profile(req: VoiceProfileSynthesisRequest):
    """Voice-clone one segment from a prepared voice profile and return raw PCM."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    try:
        return await asyncio.to_thread(_clone_voice_from_profile, req.voice_profile_id, req.text, req.language, True)
    except Exception as e:
        logger.exception('tts clone pcm profile failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tts/clone")
async def clone_speech(
    file: UploadFile = File(...),
    text: str = Form(...),
    ref_text: str = Form(''),
    language: str = Form(QWEN_TTS_DEFAULT_LANGUAGE),
    x_vector_only_mode: bool = Form(False),
):
    """Use Qwen3-TTS Base to clone a voice from reference audio and synthesize text."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    target_text = (text or '').strip()
    if not target_text:
        return {'ok': False, 'error': 'text_empty'}
    if not x_vector_only_mode and not (ref_text or '').strip():
        return {'ok': False, 'error': 'ref_text_required_when_x_vector_only_mode_false'}

    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'tts_ref_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'error': err or 'invalid_ref_audio'}

    try:
        return await asyncio.to_thread(_clone_voice_from_request, audio_path, target_text, ref_text, language, x_vector_only_mode, False)
    except Exception as e:
        logger.exception('tts clone failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_audio_workdir(audio_path)


@app.post("/tts/clone_pcm")
async def clone_speech_pcm(
    file: UploadFile = File(...),
    text: str = Form(...),
    ref_text: str = Form(''),
    language: str = Form(QWEN_TTS_DEFAULT_LANGUAGE),
    x_vector_only_mode: bool = Form(False),
):
    """Voice-clone one short segment and return raw PCM for pseudo-streaming."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    target_text = (text or '').strip()
    if not target_text:
        return {'ok': False, 'error': 'text_empty'}
    if not x_vector_only_mode and not (ref_text or '').strip():
        return {'ok': False, 'error': 'ref_text_required_when_x_vector_only_mode_false'}

    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'tts_ref_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'error': err or 'invalid_ref_audio'}

    try:
        return await asyncio.to_thread(_clone_voice_from_request, audio_path, target_text, ref_text, language, x_vector_only_mode, True)
    except Exception as e:
        logger.exception('tts clone pcm failed: %s', e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_audio_workdir(audio_path)
