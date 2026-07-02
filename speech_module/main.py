"""
Speech & Emotion 统一微服务 (ASR + SenseVoice + TTS)
职责：在同一个容器内统一管理语音处理相关的深度学习模型，提供高并发的异步 HTTP 接口。
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import mimetypes
import os
import queue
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
from typing import Any, Iterator, Optional, Tuple

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests

try:
    import dashscope  # type: ignore
    from dashscope.audio.asr import Recognition as DashScopeRecognition  # type: ignore
    from dashscope.audio.qwen_tts_realtime import AudioFormat, QwenTtsRealtime, QwenTtsRealtimeCallback  # type: ignore
except Exception as exc:  # pragma: no cover - optional SDK in local test env
    dashscope = None  # type: ignore
    DashScopeRecognition = None  # type: ignore
    AudioFormat = None  # type: ignore
    QwenTtsRealtime = None  # type: ignore
    QwenTtsRealtimeCallback = object  # type: ignore
    DASHSCOPE_REALTIME_IMPORT_ERROR = str(exc)
else:
    DASHSCOPE_REALTIME_IMPORT_ERROR = None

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


def _bool_env(name: str, default: str = '0') -> bool:
    return os.getenv(name, default).strip().lower() in ('1', 'true', 'yes', 'on', '开')


def _int_env(name: str, default: int, min_value: int | None = None) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    if min_value is not None:
        value = max(min_value, value)
    return value

# 模型路径 (挂载在宿主机的 models 目录下)
QWEN_ASR_MODEL_DIR = Path(os.getenv('QWEN_ASR_MODEL_DIR') or os.getenv('ASR_MODEL_PATH') or '/app/models/Qwen3-ASR-0.6B')
SENSEVOICE_MODEL_DIR = Path(os.getenv('SENSEVOICE_MODEL_DIR') or os.getenv('SENSEVOICE_MODEL_PATH') or '/app/models/SenseVoiceSmall')
QWEN_TTS_OUTPUT_DIR = _runtime_dir(os.getenv('QWEN_TTS_OUTPUT_DIR', '/app/tts_audio'), '/tmp/chatrobot/tts_audio')
QWEN_TTS_DEFAULT_SPEAKER = (
    os.getenv('DASHSCOPE_TTS_DEFAULT_VOICE')
    or os.getenv('QWEN_TTS_DEFAULT_SPEAKER')
    or 'Cherry'
).strip() or 'Cherry'
QWEN_TTS_DEFAULT_LANGUAGE = os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese').strip() or 'Chinese'
TTS_ENABLED = os.getenv('TTS_ENABLED', os.getenv('CHATROBOT_TTS_ENABLED', '1')).strip().lower() in ('1', 'true', 'yes', 'on', '开')
QWEN_TTS_PRELOAD = os.getenv('QWEN_TTS_PRELOAD', '0').strip().lower() in ('1', 'true', 'yes', 'on')
QWEN_TTS_WARMUP = TTS_ENABLED and os.getenv('QWEN_TTS_WARMUP', '1').strip().lower() in ('1', 'true', 'yes', 'on')
QWEN_TTS_WARMUP_TEXT = os.getenv('QWEN_TTS_WARMUP_TEXT', '你好。').strip() or '你好。'
ENABLE_VOICE_PROFILE_CACHE = os.getenv('ENABLE_VOICE_PROFILE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
VOICE_PROFILE_CACHE_MAX_ITEMS = max(1, int(os.getenv('VOICE_PROFILE_CACHE_MAX_ITEMS', '32')))
DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY', '').strip()
DASHSCOPE_ASR_BASE_URL = os.getenv('DASHSCOPE_ASR_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1').strip().rstrip('/')
DASHSCOPE_ASR_MODEL = os.getenv('DASHSCOPE_ASR_MODEL', 'qwen3-asr-flash').strip() or 'qwen3-asr-flash'
DASHSCOPE_ASR_API = os.getenv('DASHSCOPE_ASR_API', 'auto').strip().lower() or 'auto'
DASHSCOPE_ASR_FORMAT = os.getenv('DASHSCOPE_ASR_FORMAT', 'wav').strip().lower() or 'wav'
DASHSCOPE_ASR_SAMPLE_RATE = _int_env('DASHSCOPE_ASR_SAMPLE_RATE', 16000, 1)
DASHSCOPE_ASR_TIMEOUT_SEC = _int_env('DASHSCOPE_ASR_TIMEOUT_SEC', 120, 10)
DASHSCOPE_ASR_ENABLE_ITN = _bool_env('DASHSCOPE_ASR_ENABLE_ITN', '0')
DASHSCOPE_ASR_LANGUAGE = os.getenv('DASHSCOPE_ASR_LANGUAGE', '').strip()
DASHSCOPE_ASR_CONTEXT = os.getenv('DASHSCOPE_ASR_CONTEXT', '').strip()
DASHSCOPE_ASR_MAX_INLINE_BYTES = _int_env('DASHSCOPE_ASR_MAX_INLINE_BYTES', 10 * 1024 * 1024, 1)
DASHSCOPE_ASR_ENDPOINT = f'{DASHSCOPE_ASR_BASE_URL}/chat/completions'
DASHSCOPE_TTS_BASE_URL = os.getenv('DASHSCOPE_TTS_BASE_URL', 'https://dashscope.aliyuncs.com/api/v1').strip().rstrip('/')
DASHSCOPE_TTS_GENERATION_URL = f'{DASHSCOPE_TTS_BASE_URL}/services/aigc/multimodal-generation/generation'
DASHSCOPE_TTS_CUSTOMIZATION_URL = f'{DASHSCOPE_TTS_BASE_URL}/services/audio/tts/customization'
DASHSCOPE_TTS_MODEL = os.getenv('DASHSCOPE_TTS_MODEL', 'qwen3-tts-instruct-flash').strip() or 'qwen3-tts-instruct-flash'
DASHSCOPE_TTS_REALTIME_MODEL = os.getenv('DASHSCOPE_TTS_REALTIME_MODEL', 'qwen3-tts-instruct-flash-realtime').strip() or 'qwen3-tts-instruct-flash-realtime'
DASHSCOPE_TTS_VC_REALTIME_MODEL = os.getenv('DASHSCOPE_TTS_VC_REALTIME_MODEL', 'qwen3-tts-vc-realtime-2026-01-15').strip() or 'qwen3-tts-vc-realtime-2026-01-15'
DASHSCOPE_TTS_REALTIME_URL = os.getenv('DASHSCOPE_TTS_REALTIME_URL', 'wss://dashscope.aliyuncs.com/api-ws/v1/realtime').strip()
DASHSCOPE_TTS_CLONE_MODEL = os.getenv('DASHSCOPE_TTS_CLONE_MODEL', 'qwen3-tts-vc-2026-01-22').strip() or 'qwen3-tts-vc-2026-01-22'
try:
    DASHSCOPE_TTS_TIMEOUT_SEC = max(10, int(os.getenv('DASHSCOPE_TTS_TIMEOUT_SEC', '120')))
except ValueError:
    DASHSCOPE_TTS_TIMEOUT_SEC = 120
try:
    DASHSCOPE_TTS_REALTIME_TIMEOUT_SEC = max(10, int(os.getenv('DASHSCOPE_TTS_REALTIME_TIMEOUT_SEC', '60')))
except ValueError:
    DASHSCOPE_TTS_REALTIME_TIMEOUT_SEC = 60
try:
    DASHSCOPE_TTS_REALTIME_FIRST_AUDIO_TIMEOUT_SEC = max(2, int(os.getenv('DASHSCOPE_TTS_REALTIME_FIRST_AUDIO_TIMEOUT_SEC', '6')))
except ValueError:
    DASHSCOPE_TTS_REALTIME_FIRST_AUDIO_TIMEOUT_SEC = 6
try:
    DASHSCOPE_TTS_DOWNLOAD_TIMEOUT_SEC = max(10, int(os.getenv('DASHSCOPE_TTS_DOWNLOAD_TIMEOUT_SEC', '120')))
except ValueError:
    DASHSCOPE_TTS_DOWNLOAD_TIMEOUT_SEC = 120

ASR_BACKEND = os.getenv('ASR_BACKEND', os.getenv('CHATROBOT_ASR_BACKEND', 'local')).strip().lower() or 'local'
if ASR_BACKEND in {'api', 'remote', 'dashscope_api'}:
    ASR_BACKEND = 'dashscope'
ASR_MAX_UPLOAD_BYTES = _int_env('ASR_MAX_UPLOAD_BYTES', 25 * 1024 * 1024, 1)
ASR_MAX_DURATION_SEC = float(_int_env('ASR_MAX_DURATION_SEC', 120, 1))
ASR_FFMPEG_CONVERT = _bool_env('ASR_FFMPEG_CONVERT', '1')
ASR_VAD_VERIFY = os.getenv('ASR_VAD_VERIFY', '1').strip().lower() in ('1', 'true', 'yes', 'on')
ASR_VAD_FRAME_MS = max(10, min(100, int(os.getenv('ASR_VAD_FRAME_MS', '30'))))
ASR_VAD_RMS_THRESHOLD = max(1, int(os.getenv('ASR_VAD_RMS_THRESHOLD', '350')))
ASR_VAD_MIN_SPEECH_MS = max(0, int(os.getenv('ASR_VAD_MIN_SPEECH_MS', '120')))
ASR_VAD_MIN_SPEECH_RATIO = max(0.0, min(1.0, float(os.getenv('ASR_VAD_MIN_SPEECH_RATIO', '0.08'))))
ASR_VAD_TRIM_SILENCE = os.getenv('ASR_VAD_TRIM_SILENCE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
ASR_VAD_TRIM_PADDING_MS = max(0, min(1000, int(os.getenv('ASR_VAD_TRIM_PADDING_MS', '180'))))
SPEAKER_EMBEDDING_ENABLED = _bool_env('SPEAKER_EMBEDDING_ENABLED', os.getenv('CHATROBOT_SPEAKER_EMBEDDING_ENABLED', '1'))
SPEAKER_EMBEDDING_MODEL_NAME = os.getenv('SPEAKER_EMBEDDING_MODEL', 'iic/speech_eres2netv2_sv_zh-cn_16k-common').strip() or 'iic/speech_eres2netv2_sv_zh-cn_16k-common'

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


def _mime_type_for_audio(path: Path, upload_content_type: str | None = None) -> str:
    content_type = (upload_content_type or '').strip()
    if content_type and content_type != 'application/octet-stream':
        return content_type
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or 'audio/wav'


def _extract_openai_compatible_asr_text(data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    choices = data.get('choices')
    if not isinstance(choices, list) or not choices:
        return '', {}
    message = choices[0].get('message') if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return '', {}
    text = str(message.get('content') or '').strip()
    annotations = message.get('annotations')
    audio_info: dict[str, Any] = {}
    if isinstance(annotations, list):
        for item in annotations:
            if isinstance(item, dict) and item.get('type') == 'audio_info':
                audio_info = dict(item)
                break
    return text, audio_info



def _dashscope_asr_api_mode() -> str:
    raw_api = DASHSCOPE_ASR_API.replace('-', '_')
    if raw_api in {'funasr', 'paraformer', 'recognition', 'funasr_recognition', 'dashscope_recognition'}:
        return 'funasr_recognition'
    if raw_api in {'openai', 'openai_compatible', 'qwen3', 'qwen3_compatible', 'chat_completions'}:
        return 'openai_compatible'
    if raw_api not in {'auto', ''}:
        raise RuntimeError(f'unsupported_dashscope_asr_api:{DASHSCOPE_ASR_API}')

    model = DASHSCOPE_ASR_MODEL.strip().lower()
    if model.startswith('paraformer') or 'funasr' in model:
        return 'funasr_recognition'
    return 'openai_compatible'


def _status_code_value(status_code: Any) -> int:
    value = getattr(status_code, 'value', status_code)
    try:
        return int(value)
    except Exception:
        return -1


def _extract_dashscope_recognition_text(result: Any) -> tuple[str, list[Any]]:
    sentences = result.get_sentence() if hasattr(result, 'get_sentence') else None
    if isinstance(sentences, dict):
        sentence_list: list[Any] = [sentences]
    elif isinstance(sentences, list):
        sentence_list = sentences
    elif sentences:
        sentence_list = [sentences]
    else:
        sentence_list = []

    parts: list[str] = []
    for sentence in sentence_list:
        if isinstance(sentence, dict):
            text = str(sentence.get('text') or '').strip()
        else:
            text = str(sentence or '').strip()
        if text:
            parts.append(text)
    return ''.join(parts).strip(), sentence_list


def _transcribe_dashscope_openai_asr(audio_path: Path, upload_content_type: str | None = None) -> tuple[str, dict[str, Any]]:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError('DASHSCOPE_API_KEY missing')
    audio_bytes = audio_path.read_bytes()
    if len(audio_bytes) > DASHSCOPE_ASR_MAX_INLINE_BYTES:
        raise RuntimeError(f'dashscope_asr_audio_too_large max_inline_bytes={DASHSCOPE_ASR_MAX_INLINE_BYTES}')

    mime_type = _mime_type_for_audio(audio_path, upload_content_type)
    data_url = f'data:{mime_type};base64,{base64.b64encode(audio_bytes).decode("ascii")}'
    messages: list[dict[str, Any]] = []
    if DASHSCOPE_ASR_CONTEXT:
        messages.append({'role': 'system', 'content': [{'text': DASHSCOPE_ASR_CONTEXT}]})
    messages.append(
        {
            'role': 'user',
            'content': [
                {
                    'type': 'input_audio',
                    'input_audio': {'data': data_url},
                }
            ],
        }
    )
    asr_options: dict[str, Any] = {'enable_itn': DASHSCOPE_ASR_ENABLE_ITN}
    if DASHSCOPE_ASR_LANGUAGE:
        asr_options['language'] = DASHSCOPE_ASR_LANGUAGE
    payload = {
        'model': DASHSCOPE_ASR_MODEL,
        'messages': messages,
        'stream': False,
        'asr_options': asr_options,
    }
    logger.info(
        'dashscope_asr.start endpoint=%s model=%s bytes=%d mime=%s language=%s enable_itn=%s',
        DASHSCOPE_ASR_ENDPOINT,
        DASHSCOPE_ASR_MODEL,
        len(audio_bytes),
        mime_type,
        DASHSCOPE_ASR_LANGUAGE or 'auto',
        DASHSCOPE_ASR_ENABLE_ITN,
    )
    resp = requests.post(
        DASHSCOPE_ASR_ENDPOINT,
        headers={
            'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
            'Content-Type': 'application/json',
        },
        json=payload,
        timeout=DASHSCOPE_ASR_TIMEOUT_SEC,
    )
    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError(f'dashscope_asr_invalid_json status={resp.status_code}') from exc
    if resp.status_code != 200:
        raise RuntimeError(f'dashscope_asr_http_{resp.status_code}: {str(data)[:300]}')
    text, audio_info = _extract_openai_compatible_asr_text(data)
    if not text:
        raise RuntimeError(f'dashscope_asr_empty_text: {str(data)[:300]}')
    meta = {
        'provider': 'dashscope',
        'api': 'openai_compatible',
        'model': data.get('model') or DASHSCOPE_ASR_MODEL,
        'request_id': data.get('id') or data.get('request_id'),
        'usage': data.get('usage') if isinstance(data.get('usage'), dict) else {},
        'audio_info': audio_info,
    }
    return text, meta


def _transcribe_dashscope_funasr_asr(audio_path: Path) -> tuple[str, dict[str, Any]]:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError('DASHSCOPE_API_KEY missing')
    if dashscope is None or DashScopeRecognition is None:
        raise RuntimeError(f'dashscope_funasr_sdk_unavailable: {DASHSCOPE_REALTIME_IMPORT_ERROR}')

    dashscope.api_key = DASHSCOPE_API_KEY  # type: ignore[union-attr]
    logger.info(
        'dashscope_asr.start api=funasr_recognition model=%s path=%s format=%s sample_rate=%s',
        DASHSCOPE_ASR_MODEL,
        audio_path,
        DASHSCOPE_ASR_FORMAT,
        DASHSCOPE_ASR_SAMPLE_RATE,
    )
    with DASHSCOPE_ASR_LOCK:
        recognizer = DashScopeRecognition(  # type: ignore[operator]
            model=DASHSCOPE_ASR_MODEL,
            callback=None,
            format=DASHSCOPE_ASR_FORMAT,
            sample_rate=DASHSCOPE_ASR_SAMPLE_RATE,
        )
        result = recognizer.call(str(audio_path))
    status_code = _status_code_value(getattr(result, 'status_code', None))
    if status_code != 200:
        code = str(getattr(result, 'code', '') or '').strip()
        message = str(getattr(result, 'message', '') or '').strip()
        raise RuntimeError(f'dashscope_funasr_http_{status_code}: {code} {message}'.strip())

    text, sentences = _extract_dashscope_recognition_text(result)
    if not text:
        raise RuntimeError('dashscope_funasr_empty_text')
    meta = {
        'provider': 'dashscope',
        'api': 'funasr_recognition',
        'model': DASHSCOPE_ASR_MODEL,
        'request_id': getattr(result, 'request_id', None),
        'usage': getattr(result, 'usage', None) or {},
        'audio_info': {'sentences': sentences},
    }
    return text, meta


def _transcribe_dashscope_asr(audio_path: Path, upload_content_type: str | None = None) -> tuple[str, dict[str, Any]]:
    if _dashscope_asr_api_mode() == 'funasr_recognition':
        return _transcribe_dashscope_funasr_asr(audio_path)
    return _transcribe_dashscope_openai_asr(audio_path, upload_content_type)

# ================= 模型全局变量 =================
ASR_MODEL = None
ASR_ERROR = None
SENSEVOICE_MODEL = None
SV_ERROR = None
DASHSCOPE_ASR_LOCK = threading.Lock()
SPEAKER_EMBEDDING_MODEL = None
SPEAKER_EMBEDDING_ERROR = None
SPEAKER_EMBEDDING_LOCK = threading.Lock()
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
        ASR_ERROR = None if ASR_BACKEND == 'dashscope' else f'torch_not_available: {TORCH_IMPORT_ERROR}'
        SV_ERROR = f'torch_not_available: {TORCH_IMPORT_ERROR}'
        logger.error('torch import failed; speech models disabled: %s', TORCH_IMPORT_ERROR)
    else:
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        # 1. Load ASR
        if ASR_BACKEND == 'dashscope':
            ASR_ERROR = None if DASHSCOPE_API_KEY else 'DASHSCOPE_API_KEY missing'
            logger.info('ASR backend=dashscope; local Qwen3-ASR model loading skipped')
        else:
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

    # 3. Optional TTS warmup is backgrounded so ASR/SenseVoice can become
    # healthy first. TTS now uses DashScope instead of loading a local model.
    def _preload_tts_in_background() -> None:
        t0 = time.perf_counter()
        try:
            if QWEN_TTS_WARMUP:
                warm_req = TTSRequest(
                    text=QWEN_TTS_WARMUP_TEXT,
                    speaker=QWEN_TTS_DEFAULT_SPEAKER,
                    emotion='neutral',
                    language=QWEN_TTS_DEFAULT_LANGUAGE,
                )
                _generate_custom_voice(warm_req)
            TTS_WARMUP_STATUS.update({'done': True, 'error': '', 'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2)})
            logger.info('DashScope TTS warmup done elapsed_ms=%.2f text_len=%d', TTS_WARMUP_STATUS['elapsed_ms'], len(QWEN_TTS_WARMUP_TEXT))
        except Exception as e:
            TTS_WARMUP_STATUS.update({'done': False, 'error': str(e), 'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2)})
            logger.exception('DashScope TTS warmup failed elapsed_ms=%.2f err=%s', TTS_WARMUP_STATUS['elapsed_ms'], e)

    if TTS_ENABLED and QWEN_TTS_PRELOAD:
        threading.Thread(target=_preload_tts_in_background, name='tts-warmup', daemon=True).start()

@app.get('/health')
def health() -> dict[str, Any]:
    asr_ok = bool(DASHSCOPE_API_KEY) if ASR_BACKEND == 'dashscope' else ASR_MODEL is not None
    asr_error = ASR_ERROR if ASR_BACKEND == 'local' else (None if DASHSCOPE_API_KEY else 'DASHSCOPE_API_KEY missing')
    return {
        'asr': {'ok': asr_ok, 'error': asr_error},
        'asr_mode': {
            'backend': ASR_BACKEND,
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
            'dashscope_model': DASHSCOPE_ASR_MODEL,
            'dashscope_api': _dashscope_asr_api_mode(),
            'dashscope_format': DASHSCOPE_ASR_FORMAT,
            'dashscope_sample_rate': DASHSCOPE_ASR_SAMPLE_RATE,
            'dashscope_endpoint': DASHSCOPE_ASR_ENDPOINT,
            'dashscope_api_key_configured': bool(DASHSCOPE_API_KEY),
            'dashscope_language': DASHSCOPE_ASR_LANGUAGE or 'auto',
            'dashscope_enable_itn': DASHSCOPE_ASR_ENABLE_ITN,
            'dashscope_max_inline_bytes': DASHSCOPE_ASR_MAX_INLINE_BYTES,
        },
        'sensevoice': {'ok': SENSEVOICE_MODEL is not None, 'error': SV_ERROR},
        'speaker_verification': {
            'ok': bool(SPEAKER_EMBEDDING_ENABLED),
            'error': SPEAKER_EMBEDDING_ERROR,
            'model': SPEAKER_EMBEDDING_MODEL_NAME,
            'lazy_loaded': SPEAKER_EMBEDDING_MODEL is not None,
        },
        'tts': {
            'enabled': TTS_ENABLED,
            'ok': TTS_ENABLED and bool(DASHSCOPE_API_KEY),
            'provider': 'dashscope',
            'mock': False,
            'lazy_loaded': False,
            'api_key_configured': bool(DASHSCOPE_API_KEY),
            'default_voice': QWEN_TTS_DEFAULT_SPEAKER,
            'default_language': QWEN_TTS_DEFAULT_LANGUAGE,
            'model': DASHSCOPE_TTS_MODEL,
            'realtime_model': DASHSCOPE_TTS_REALTIME_MODEL,
            'realtime_url': DASHSCOPE_TTS_REALTIME_URL,
            'realtime_sdk_ok': DASHSCOPE_REALTIME_IMPORT_ERROR is None,
            'realtime_sdk_error': DASHSCOPE_REALTIME_IMPORT_ERROR,
            'realtime_first_audio_timeout_sec': DASHSCOPE_TTS_REALTIME_FIRST_AUDIO_TIMEOUT_SEC,
            'realtime_idle_timeout_sec': DASHSCOPE_TTS_REALTIME_TIMEOUT_SEC,
            'clone_model': DASHSCOPE_TTS_CLONE_MODEL,
            'generation_url': DASHSCOPE_TTS_GENERATION_URL,
            'customization_url': DASHSCOPE_TTS_CUSTOMIZATION_URL,
            'output_dir': str(QWEN_TTS_OUTPUT_DIR),
            'voice_profile_cache_enabled': ENABLE_VOICE_PROFILE_CACHE,
            'voice_profile_cache_items': len(VOICE_PROFILE_CACHE),
            'voice_profile_cache_evictions': VOICE_PROFILE_CACHE_EVICTIONS,
            'warmup': dict(TTS_WARMUP_STATUS),
        },
        'torch': {'ok': torch is not None, 'error': TORCH_IMPORT_ERROR},
        'ffmpeg': _ffmpeg_available()
    }


def _read_wav_pcm16(audio_path: Path) -> bytes:
    with wave.open(str(audio_path), 'rb') as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if channels != 1 or sample_width != 2 or sample_rate != 16000:
        raise RuntimeError(f'unsupported_wav_for_speaker_embedding channels={channels} sample_width={sample_width} sample_rate={sample_rate}')
    return frames


def _flatten_embedding(value: Any) -> list[float]:
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'numpy'):
        value = value.numpy()
    if hasattr(value, 'tolist'):
        value = value.tolist()

    flat: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        flat.append(float(item))

    visit(value)
    return flat


def _extract_embedding_from_model_result(result: Any) -> list[float]:
    if not result:
        return []
    first = result[0] if isinstance(result, list) and result else result
    if not isinstance(first, dict):
        return []
    for key in ('spk_embedding', 'embedding', 'emb', 'vector'):
        value = first.get(key)
        if value is not None:
            return _flatten_embedding(value)
    return []


def _speaker_embedding_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return 'cuda:0'
    return 'cpu'


def _get_speaker_embedding_model() -> Any:
    global SPEAKER_EMBEDDING_MODEL, SPEAKER_EMBEDDING_ERROR
    if not SPEAKER_EMBEDDING_ENABLED:
        raise RuntimeError('speaker_embedding_disabled')
    if SPEAKER_EMBEDDING_MODEL is not None:
        return SPEAKER_EMBEDDING_MODEL
    with SPEAKER_EMBEDDING_LOCK:
        if SPEAKER_EMBEDDING_MODEL is not None:
            return SPEAKER_EMBEDDING_MODEL
        try:
            from funasr import AutoModel
            device = _speaker_embedding_device()
            try:
                SPEAKER_EMBEDDING_MODEL = AutoModel(model=SPEAKER_EMBEDDING_MODEL_NAME, device=device, disable_update=True)
            except TypeError:
                SPEAKER_EMBEDDING_MODEL = AutoModel(model=SPEAKER_EMBEDDING_MODEL_NAME, device=device)
            SPEAKER_EMBEDDING_ERROR = None
            logger.info('Speaker embedding model loaded: %s device=%s', SPEAKER_EMBEDDING_MODEL_NAME, device)
            return SPEAKER_EMBEDDING_MODEL
        except Exception as exc:
            SPEAKER_EMBEDDING_ERROR = str(exc)
            logger.exception('Speaker embedding model load failed: %s', exc)
            raise


def _extract_speaker_embedding_from_pcm(pcm: bytes) -> list[float]:
    if not pcm:
        raise RuntimeError('empty_pcm_for_speaker_embedding')
    model = _get_speaker_embedding_model()
    result = model.generate(input=pcm)
    embedding = _extract_embedding_from_model_result(result)
    if not embedding:
        raise RuntimeError('speaker_embedding_empty')
    return embedding


@app.post('/speaker/extract')
async def extract_speaker_embedding(
    file: UploadFile = File(...),
    session_id: str = Form(''),
    chunk_id: int = Form(-1),
    vad_verify: bool = Form(ASR_VAD_VERIFY),
) -> dict[str, Any]:
    if not SPEAKER_EMBEDDING_ENABLED:
        return {'ok': False, 'embedding': [], 'error': 'speaker_embedding_disabled'}

    t_total = time.perf_counter()
    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'speaker_in_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'embedding': [], 'error': err}

    try:
        speaker_audio_path = audio_path
        vad_info: dict[str, Any] | None = None
        trim_info: dict[str, Any] | None = None
        if vad_verify:
            vad_info = _vad_verify_wav(audio_path)
            logger.info('speaker.vad session=%s chunk=%s path=%s result=%s', session_id, chunk_id, audio_path, vad_info)
            if not vad_info.get('has_speech'):
                return {
                    'ok': False,
                    'embedding': [],
                    'error': 'vad_no_speech',
                    'no_speech': True,
                    'audio_bytes': len(audio_bytes),
                    'vad': vad_info,
                    'streaming': {'session_id': session_id, 'chunk_id': chunk_id},
                }
            speaker_audio_path, trim_info = _trim_wav_to_vad_speech(audio_path, vad_info)

        pcm = _read_wav_pcm16(speaker_audio_path)
        t_embed = time.perf_counter()
        embedding = await asyncio.to_thread(_extract_speaker_embedding_from_pcm, pcm)
        embed_ms = (time.perf_counter() - t_embed) * 1000
        total_ms = (time.perf_counter() - t_total) * 1000
        return {
            'ok': True,
            'embedding': embedding,
            'embedding_dim': len(embedding),
            'model': SPEAKER_EMBEDDING_MODEL_NAME,
            'embedding_ms': round(embed_ms, 2),
            'total_ms': round(total_ms, 2),
            'audio_bytes': len(audio_bytes),
            'vad': vad_info,
            'vad_trim': trim_info,
            'streaming': {'session_id': session_id, 'chunk_id': chunk_id},
        }
    except Exception as exc:
        logger.exception('speaker embedding failed: %s', exc)
        return {'ok': False, 'embedding': [], 'error': str(exc)}
    finally:
        _cleanup_audio_workdir(audio_path)

# ================= 路由 1: ASR =================
@app.post('/asr/transcribe')
async def transcribe(
    file: UploadFile = File(...),
    session_id: str = Form(''),
    chunk_id: int = Form(-1),
    is_final: bool = Form(True),
    vad_verify: bool = Form(ASR_VAD_VERIFY),
) -> dict[str, Any]:
    if ASR_BACKEND == 'local' and ASR_MODEL is None:
        return {'ok': False, 'text': '', 'error': ASR_ERROR or 'model_not_loaded'}
    if ASR_BACKEND == 'dashscope' and not DASHSCOPE_API_KEY:
        return {'ok': False, 'text': '', 'error': 'DASHSCOPE_API_KEY missing'}
    if ASR_BACKEND not in {'local', 'dashscope'}:
        return {'ok': False, 'text': '', 'error': f'unsupported_asr_backend:{ASR_BACKEND}'}

    t_total = time.perf_counter()
    audio_bytes = await file.read()
    audio_path, err = _prepare_audio_file(audio_bytes, 'asr_in_', file.filename, file.content_type)
    if err or audio_path is None:
        return {'ok': False, 'text': '', 'error': err}

    try:
        asr_audio_path = audio_path
        vad_info: dict[str, Any] | None = None
        trim_info: dict[str, Any] | None = None
        vad_ms: float | None = None
        vad_trim_ms: float | None = None
        if vad_verify:
            t_vad = time.perf_counter()
            vad_info = _vad_verify_wav(audio_path)
            vad_ms = (time.perf_counter() - t_vad) * 1000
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
                    'vad_ms': round(vad_ms or 0.0, 2),
                    'total_ms': round((time.perf_counter() - t_total) * 1000, 2),
                    'streaming': {'session_id': session_id, 'chunk_id': chunk_id, 'is_final': is_final},
                }
            t_trim = time.perf_counter()
            asr_audio_path, trim_info = _trim_wav_to_vad_speech(audio_path, vad_info)
            vad_trim_ms = (time.perf_counter() - t_trim) * 1000
            if trim_info:
                logger.info(
                    'asr.vad_trim session=%s chunk=%s final=%s result=%s',
                    session_id,
                    chunk_id,
                    is_final,
                    trim_info,
                )

        # 使用 asyncio.to_thread 防止阻塞主事件循环
        def _run_local_asr():
            try:
                return ASR_MODEL.transcribe(audio=str(asr_audio_path), language=None)
            except TypeError:
                return ASR_MODEL.transcribe(audio=str(asr_audio_path))

        logger.info(
            'asr.start backend=%s path=%s bytes=%d filename=%s content_type=%s',
            ASR_BACKEND,
            asr_audio_path,
            asr_audio_path.stat().st_size,
            file.filename,
            file.content_type,
        )
        t_asr = time.perf_counter()
        dashscope_meta: dict[str, Any] | None = None
        if ASR_BACKEND == 'dashscope':
            text, dashscope_meta = await asyncio.to_thread(_transcribe_dashscope_asr, asr_audio_path, 'audio/wav')
        else:
            results = await asyncio.to_thread(_run_local_asr)
            if isinstance(results, list) and results:
                first = results[0]
                text = str(first.get('text', '') if isinstance(first, dict) else getattr(first, 'text', '')).strip()
            elif isinstance(results, dict):
                text = str(results.get('text', '')).strip()
            else:
                text = str(getattr(results, 'text', '')).strip()
        asr_ms = (time.perf_counter() - t_asr) * 1000
        total_ms = (time.perf_counter() - t_total) * 1000
        logger.info(
            'asr.done backend=%s path=%s asr_ms=%.2f total_ms=%.2f upload_bytes=%d text_len=%d text_preview=%s',
            ASR_BACKEND,
            asr_audio_path,
            asr_ms,
            total_ms,
            len(audio_bytes),
            len(text),
            text[:80],
        )
        
        result = {
            'ok': True,
            'text': text,
            'audio_bytes': len(audio_bytes),
            'asr_ms': round(asr_ms, 2),
            'total_ms': round(total_ms, 2),
            'backend': ASR_BACKEND,
            'vad': vad_info,
            'vad_trim': trim_info,
            'vad_ms': round(vad_ms, 2) if vad_ms is not None else None,
            'vad_trim_ms': round(vad_trim_ms, 2) if vad_trim_ms is not None else None,
            'streaming': {'session_id': session_id, 'chunk_id': chunk_id, 'is_final': is_final},
        }
        if dashscope_meta is not None:
            result['dashscope'] = dashscope_meta
        return result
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
    voice_id: str = ""
    voice_name: str = ""
    voice_provider: str = "default"
    voice_config: dict[str, Any] = Field(default_factory=dict)
    session_id: str = ""
    turn_id: int = 0
    stream_id: str = ""
    tts_request_id: str = ""


class VoiceProfileSynthesisRequest(BaseModel):
    text: str
    voice_profile_id: str
    language: str = QWEN_TTS_DEFAULT_LANGUAGE
    session_id: str = ""
    turn_id: int = 0
    stream_id: str = ""
    tts_request_id: str = ""


def _tts_trace_fields(req: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    session_id = str(getattr(req, 'session_id', '') or '').strip()
    stream_id = str(getattr(req, 'stream_id', '') or '').strip()
    tts_request_id = str(getattr(req, 'tts_request_id', '') or '').strip()
    if session_id:
        out['session_id'] = session_id
    try:
        turn_id = int(getattr(req, 'turn_id', 0) or 0)
    except Exception:
        turn_id = 0
    if turn_id > 0:
        out['turn_id'] = turn_id
    if stream_id:
        out['stream_id'] = stream_id
    if tts_request_id:
        out['tts_request_id'] = tts_request_id
    return out


def _with_tts_trace(req: Any, payload: dict[str, Any]) -> dict[str, Any]:
    data = dict(payload or {})
    data.update(_tts_trace_fields(req))
    return data


def _tts_disabled_payload() -> dict[str, Any]:
    return {'ok': False, 'error': 'tts_disabled', 'message': 'TTS is disabled by TTS_ENABLED=0'}


def _ensure_tts_api_ready() -> None:
    if not TTS_ENABLED:
        raise RuntimeError('tts_disabled')
    if not DASHSCOPE_API_KEY:
        raise RuntimeError('DASHSCOPE_API_KEY missing')


def _dashscope_headers() -> dict[str, str]:
    _ensure_tts_api_ready()
    return {
        'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
        'Content-Type': 'application/json',
    }


def _dashscope_post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        resp = requests.post(
            url,
            headers=_dashscope_headers(),
            json=payload,
            timeout=DASHSCOPE_TTS_TIMEOUT_SEC,
        )
    except requests.RequestException as e:
        raise RuntimeError(f'dashscope_request_failed: {e}') from e
    try:
        data = resp.json()
    except ValueError:
        data = {}
    if resp.status_code != 200:
        detail = str(data or resp.text[:800])
        raise RuntimeError(f'dashscope_http_{resp.status_code}: {detail}')
    code = str(data.get('code') or '').strip()
    if code:
        message = str(data.get('message') or data.get('msg') or code)
        raise RuntimeError(f'dashscope_error[{code}]: {message}')
    return data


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


def _normalize_voice_config(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    return {}


def _resolve_tts_voice_request(req: TTSRequest) -> dict[str, Any]:
    requested_voice_id = str(getattr(req, 'voice_id', '') or '').strip()
    requested_provider = str(getattr(req, 'voice_provider', 'default') or 'default').strip().lower() or 'default'
    voice_config = _normalize_voice_config(getattr(req, 'voice_config', {}) or {})
    fallback_reason = ''
    effective_provider = requested_provider
    speaker = _speaker_name(req.speaker)
    persona_voice_requested = bool(requested_voice_id)
    persona_voice_used = False
    if requested_voice_id:
        if requested_provider == 'qwen3_tts_vc_realtime':
            speaker = requested_voice_id
            effective_provider = 'qwen3_tts_vc_realtime'
            persona_voice_used = True
        elif requested_provider in {'default', 'qwen3_tts', 'dashscope', ''}:
            speaker = requested_voice_id
            effective_provider = 'qwen3_tts' if requested_provider in {'', 'default'} else requested_provider
            persona_voice_used = True
        else:
            fallback_reason = f'unsupported_voice_provider:{requested_provider}'
            effective_provider = 'default'
            logger.warning(
                'tts.voice.unsupported provider=%s requested_voice_id=%s fallback=default',
                requested_provider,
                requested_voice_id[:64],
            )
    else:
        effective_provider = 'default'
    return {
        'speaker': speaker,
        'voice_id_requested': requested_voice_id,
        'voice_provider_requested': requested_provider or 'default',
        'voice_name_requested': str(getattr(req, 'voice_name', '') or '').strip(),
        'voice_config': voice_config,
        'persona_voice_requested': persona_voice_requested,
        'persona_voice_used': persona_voice_used,
        'voice_provider_used': effective_provider,
        'voice_fallback': bool(fallback_reason),
        'voice_fallback_reason': fallback_reason,
    }


def _tts_output_suffix(source_url: str, content_type: str | None) -> str:
    ext = Path((source_url or '').split('?', 1)[0]).suffix.lower()
    if ext in {'.wav', '.mp3', '.m4a', '.aac', '.ogg', '.oga', '.webm', '.flac', '.opus'}:
        return ext
    return _upload_suffix(None, content_type)


def _write_tts_audio_bytes(
    audio_bytes: bytes,
    *,
    prefix: str = 'qwen3_tts',
    source_url: str = '',
    content_type: str | None = None,
) -> tuple[str, Path]:
    stamp = f'{time.time():.6f}'
    digest = hashlib.sha256(stamp.encode('utf-8')).hexdigest()[:16]
    suffix = _tts_output_suffix(source_url, content_type)
    filename = f'{prefix}_{digest}{suffix}'
    out_path = QWEN_TTS_OUTPUT_DIR / filename
    out_path.write_bytes(audio_bytes)
    _log_audio_info('tts.output_file', out_path, prefix=prefix, source_url=source_url, content_type=content_type)
    return f'/audio/{filename}', out_path


def _write_pcm16_wav(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 24000,
    prefix: str = 'qwen3_tts_realtime',
) -> tuple[str, Path]:
    stamp = f'{time.time():.6f}'
    digest = hashlib.sha256(stamp.encode('utf-8')).hexdigest()[:16]
    filename = f'{prefix}_{digest}.wav'
    out_path = QWEN_TTS_OUTPUT_DIR / filename
    with wave.open(str(out_path), 'wb') as wav_writer:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(sample_rate)
        wav_writer.writeframes(pcm_bytes)
    _log_audio_info('tts.output_wav', out_path, prefix=prefix)
    return f'/audio/{filename}', out_path


def _audio_file_sample_rate(path: Path) -> int:
    info = _probe_audio(path)
    sample_rate = info.get('sample_rate')
    if isinstance(sample_rate, int) and sample_rate > 0:
        return sample_rate
    try:
        with wave.open(str(path), 'rb') as wav_reader:
            return int(wav_reader.getframerate())
    except Exception as e:
        raise RuntimeError(f'tts_sample_rate_unavailable: {e}') from e


def _audio_file_to_pcm16_bytes(path: Path) -> tuple[bytes, int]:
    """Convert an audio file to raw mono pcm_s16le for streaming transport."""
    try:
        import numpy as np
        import soundfile as sf

        arr, _ = sf.read(str(path), dtype='float32', always_2d=False)
        arr = np.asarray(arr)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = np.clip(arr.reshape(-1), -1.0, 1.0)
        pcm = (arr * 32767.0).astype('<i2').tobytes()
        return pcm, int(len(pcm) // 2)
    except Exception as e:
        logger.exception('tts pcm conversion failed path=%s err=%s', path, e)
        raise RuntimeError(f'tts_pcm_conversion_failed: {e}') from e


def _dashscope_language_type(language: str) -> str:
    mapping = {
        'chinese': 'Chinese',
        '中文': 'Chinese',
        'zh': 'Chinese',
        'zh-cn': 'Chinese',
        'english': 'English',
        '英文': 'English',
        'en': 'English',
        'japanese': 'Japanese',
        'ja': 'Japanese',
        'korean': 'Korean',
        'ko': 'Korean',
        'auto': 'Auto',
    }
    return mapping.get((language or '').strip().lower(), 'Chinese')


def _dashscope_voice_name(seed: str) -> str:
    raw = (seed or '').strip() or f'{time.time():.6f}'
    digest = hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]
    return f'cr{digest}'


def _audio_path_to_data_uri(audio_path: Path) -> str:
    ext = audio_path.suffix.lower()
    mime = {
        '.wav': 'audio/wav',
        '.mp3': 'audio/mpeg',
        '.m4a': 'audio/mp4',
        '.aac': 'audio/aac',
        '.ogg': 'audio/ogg',
        '.flac': 'audio/flac',
    }.get(ext, 'application/octet-stream')
    return f'data:{mime};base64,{base64.b64encode(audio_path.read_bytes()).decode("ascii")}'


def _dashscope_fetch_audio_file(remote_url: str, prefix: str) -> tuple[str, Path, int]:
    try:
        resp = requests.get(remote_url, timeout=DASHSCOPE_TTS_DOWNLOAD_TIMEOUT_SEC)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f'dashscope_audio_download_failed: {e}') from e
    audio_url, out_path = _write_tts_audio_bytes(
        resp.content,
        prefix=prefix,
        source_url=remote_url,
        content_type=resp.headers.get('content-type'),
    )
    return audio_url, out_path, _audio_file_sample_rate(out_path)


def _dashscope_synthesize_audio(
    *,
    text: str,
    voice: str,
    model: str,
    prefix: str,
    language_type: str | None = None,
    instructions: str = '',
    include_pcm: bool = False,
) -> dict[str, Any]:
    payload_input: dict[str, Any] = {
        'text': text,
        'voice': voice,
    }
    if language_type:
        payload_input['language_type'] = language_type
    clean_instructions = (instructions or '').strip()
    if clean_instructions:
        payload_input['instructions'] = clean_instructions
        payload_input['optimize_instructions'] = True

    response = _dashscope_post_json(
        DASHSCOPE_TTS_GENERATION_URL,
        {
            'model': model,
            'input': payload_input,
        },
    )
    output = response.get('output') or {}
    audio = output.get('audio') or {}
    remote_url = str(audio.get('url') or '').strip()
    if not remote_url:
        raise RuntimeError(f'dashscope_missing_audio_url: {response}')

    audio_url, out_path, sample_rate = _dashscope_fetch_audio_file(remote_url, prefix)
    result: dict[str, Any] = {
        'ok': True,
        'status': 'success',
        'audio_url': audio_url,
        'sample_rate': sample_rate,
        'model': model,
        'path': str(out_path),
        'dashscope_request_id': response.get('request_id'),
        'dashscope_usage': response.get('usage') or {},
        'dashscope_remote_audio_url': remote_url,
    }
    if include_pcm:
        pcm_bytes, pcm_samples = _audio_file_to_pcm16_bytes(out_path)
        result.update(
            {
                'channels': 1,
                'format': 'pcm_s16le',
                'pcm_b64': base64.b64encode(pcm_bytes).decode('ascii'),
                'pcm_bytes': len(pcm_bytes),
                'pcm_samples': pcm_samples,
            }
        )
    return result


def _dashscope_create_voice(audio_path: Path, preferred_name: str, target_model: str | None = None) -> dict[str, Any]:
    resolved_target_model = (target_model or DASHSCOPE_TTS_CLONE_MODEL).strip() or DASHSCOPE_TTS_CLONE_MODEL
    response = _dashscope_post_json(
        DASHSCOPE_TTS_CUSTOMIZATION_URL,
        {
            'model': 'qwen-voice-enrollment',
            'input': {
                'action': 'create',
                'target_model': resolved_target_model,
                'preferred_name': preferred_name,
                'audio': {
                    'data': _audio_path_to_data_uri(audio_path),
                },
            },
        },
    )
    output = response.get('output') or {}
    voice = str(output.get('voice') or '').strip()
    if not voice:
        raise RuntimeError(f'dashscope_missing_voice_id: {response}')
    return {
        'voice': voice,
        'target_model': resolved_target_model,
        'request_id': response.get('request_id'),
    }


def _generate_custom_voice(req: TTSRequest, include_pcm: bool = False) -> dict[str, Any]:
    t_total = time.perf_counter()
    text = (req.text or '').strip()
    if not text:
        return {'ok': False, 'error': 'text_empty'}
    voice_meta = _resolve_tts_voice_request(req)
    voice_config = dict(voice_meta.get('voice_config') or {})
    instruct = (req.instruct or '').strip() or str(voice_config.get('instruct') or '').strip() or _emotion_instruction(req.emotion)
    speaker = str(voice_meta.get('speaker') or _speaker_name(req.speaker))
    language = str(req.language or voice_config.get('language') or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE
    logger.info(
        'tts.custom.start text_len=%d speaker=%s language=%s emotion=%s model=%s requested_voice_id=%s requested_provider=%s persona_voice_used=%s fallback_reason=%s',
        len(text),
        speaker,
        language,
        req.emotion,
        DASHSCOPE_TTS_MODEL,
        str(voice_meta.get('voice_id_requested') or '')[:64],
        str(voice_meta.get('voice_provider_requested') or '')[:32],
        bool(voice_meta.get('persona_voice_used')),
        str(voice_meta.get('voice_fallback_reason') or ''),
    )
    t_generate = time.perf_counter()
    runtime_voice_fallback = bool(voice_meta.get('voice_fallback'))
    runtime_fallback_reason = str(voice_meta.get('voice_fallback_reason') or '')
    try:
        payload = _dashscope_synthesize_audio(
            text=text,
            voice=speaker,
            model=DASHSCOPE_TTS_MODEL,
            prefix='qwen3_tts_custom',
            language_type=_dashscope_language_type(language),
            instructions=instruct,
            include_pcm=include_pcm,
        )
    except Exception as exc:
        if voice_meta.get('persona_voice_requested'):
            runtime_voice_fallback = True
            runtime_fallback_reason = str(exc)
            logger.warning(
                'tts.custom.voice_fail_closed requested_voice_id=%s requested_provider=%s reason=%s',
                str(voice_meta.get('voice_id_requested') or '')[:64],
                str(voice_meta.get('voice_provider_requested') or '')[:32],
                runtime_fallback_reason[:200],
            )
            return _with_tts_trace(req, {
                'ok': False,
                'error': runtime_fallback_reason,
                'voice_id_requested': str(voice_meta.get('voice_id_requested') or ''),
                'voice_provider_requested': str(voice_meta.get('voice_provider_requested') or 'default'),
                'voice_provider_used': str(voice_meta.get('voice_provider_used') or 'default'),
                'persona_voice_requested': bool(voice_meta.get('persona_voice_requested')),
                'persona_voice_used': False,
                'voice_fallback': False,
                'voice_fallback_reason': runtime_fallback_reason,
            })
        else:
            raise
    generate_ms = (time.perf_counter() - t_generate) * 1000
    total_ms = (time.perf_counter() - t_total) * 1000
    out_path = Path(str(payload.get('path') or ''))
    logger.info(
        'tts.custom.done path=%s url=%s sample_rate=%s generate_ms=%.2f total_ms=%.2f bytes=%d text_len=%d',
        payload.get('path'),
        payload.get('audio_url'),
        payload.get('sample_rate'),
        generate_ms,
        total_ms,
        out_path.stat().st_size if str(payload.get('path') or '') and out_path.exists() else 0,
        len(text),
    )
    payload.update(
        {
            'speaker': speaker,
            'language': language,
            'emotion': req.emotion,
            'text': text,
            'voice_id_requested': str(voice_meta.get('voice_id_requested') or ''),
            'voice_provider_requested': str(voice_meta.get('voice_provider_requested') or 'default'),
            'voice_provider_used': str(voice_meta.get('voice_provider_used') or 'default'),
            'persona_voice_requested': bool(voice_meta.get('persona_voice_requested')),
            'persona_voice_used': bool(voice_meta.get('persona_voice_used')),
            'voice_fallback': runtime_voice_fallback,
            'voice_fallback_reason': runtime_fallback_reason,
            'voice_config': voice_config,
            'generate_ms': round(generate_ms, 2),
            'total_ms': round(total_ms, 2),
        }
    )
    return _with_tts_trace(req, payload)


def _ndjson_event(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n'


def _dashscope_realtime_stream_events(req: TTSRequest) -> Iterator[dict[str, Any]]:
    """Yield realtime PCM chunks from DashScope Qwen-TTS WebSocket SDK."""
    _ensure_tts_api_ready()
    if DASHSCOPE_REALTIME_IMPORT_ERROR:
        raise RuntimeError(f'dashscope_realtime_sdk_unavailable: {DASHSCOPE_REALTIME_IMPORT_ERROR}')
    if dashscope is None or QwenTtsRealtime is None or AudioFormat is None:
        raise RuntimeError('dashscope_realtime_sdk_unavailable')

    text = (req.text or '').strip()
    if not text:
        yield {'type': 'tts_error', 'error': 'text_empty'}
        return

    voice_meta = _resolve_tts_voice_request(req)
    voice_config = dict(voice_meta.get('voice_config') or {})
    vc_realtime = str(voice_meta.get('voice_provider_used') or '').strip().lower() == 'qwen3_tts_vc_realtime'
    realtime_model = DASHSCOPE_TTS_VC_REALTIME_MODEL if vc_realtime else DASHSCOPE_TTS_REALTIME_MODEL
    instruct = '' if vc_realtime else ((req.instruct or '').strip() or str(voice_config.get('instruct') or '').strip() or _emotion_instruction(req.emotion))
    speaker = str(voice_meta.get('speaker') or _speaker_name(req.speaker))
    sample_rate = 24000
    event_queue: "queue.Queue[dict[str, Any] | None]" = queue.Queue()
    pcm_parts: list[bytes] = []
    t_start = time.perf_counter()
    trace_fields = _tts_trace_fields(req)

    class RealtimeCallback(QwenTtsRealtimeCallback):  # type: ignore[misc, valid-type]
        def on_open(self) -> None:
            event_queue.put({'type': 'tts_realtime_open'})

        def on_close(self, close_status_code, close_msg) -> None:
            event_queue.put({'type': 'tts_realtime_close', 'code': close_status_code, 'message': close_msg})

        def on_event(self, response: Any) -> None:
            try:
                event_type = str((response or {}).get('type') or '')
                if event_type == 'session.created':
                    event_queue.put({'type': 'tts_realtime_session', 'session_id': ((response or {}).get('session') or {}).get('id')})
                elif event_type == 'response.audio.delta':
                    pcm_b64 = str((response or {}).get('delta') or '')
                    if not pcm_b64:
                        return
                    try:
                        pcm = base64.b64decode(pcm_b64)
                    except Exception:
                        pcm = b''
                    if pcm:
                        pcm_parts.append(pcm)
                    event_queue.put({
                        'type': 'audio_chunk',
                        'pcm_b64': pcm_b64,
                        'byte_length': len(pcm),
                        'sample_rate': sample_rate,
                        **trace_fields,
                    })
                elif event_type == 'response.done':
                    event_queue.put({'type': 'tts_realtime_response_done'})
                elif event_type == 'session.finished':
                    event_queue.put({'type': 'tts_realtime_finished'})
                    event_queue.put(None)
            except Exception as exc:
                event_queue.put({'type': 'tts_error', 'error': f'realtime_callback_error: {exc}'})
                event_queue.put(None)

    def worker() -> None:
        try:
            dashscope.api_key = DASHSCOPE_API_KEY  # type: ignore[union-attr]
            if DASHSCOPE_TTS_REALTIME_URL:
                # The realtime SDK reads this module-level URL in current DashScope releases.
                try:
                    dashscope.base_websocket_api_url = DASHSCOPE_TTS_REALTIME_URL  # type: ignore[union-attr]
                except Exception:
                    pass
            callback = RealtimeCallback()
            synthesizer = QwenTtsRealtime(
                model=realtime_model,
                callback=callback,
                url=DASHSCOPE_TTS_REALTIME_URL,
            )
            synthesizer.connect()
            update_kwargs = {
                'voice': speaker,
                'response_format': AudioFormat.PCM_24000HZ_MONO_16BIT,
                'mode': 'server_commit',
            }
            if instruct:
                update_kwargs['instructions'] = instruct
                update_kwargs['optimize_instructions'] = True
            synthesizer.update_session(**update_kwargs)
            synthesizer.append_text(text)
            synthesizer.finish()
        except Exception as exc:
            logger.exception('dashscope realtime tts failed: %s', exc)
            event_queue.put({'type': 'tts_error', 'error': f'dashscope_realtime_failed: {exc}'})
            event_queue.put(None)

    logger.info(
        'tts.realtime.start text_len=%d speaker=%s emotion=%s model=%s requested_voice_id=%s requested_provider=%s persona_voice_used=%s fallback_reason=%s',
        len(text),
        speaker,
        req.emotion,
        realtime_model,
        str(voice_meta.get('voice_id_requested') or '')[:64],
        str(voice_meta.get('voice_provider_requested') or '')[:32],
        bool(voice_meta.get('persona_voice_used')),
        str(voice_meta.get('voice_fallback_reason') or ''),
    )
    threading.Thread(target=worker, name='dashscope-tts-realtime', daemon=True).start()
    yield {
        'type': 'tts_segment_start',
        'text': text,
        'voice': speaker,
        'voice_id_requested': str(voice_meta.get('voice_id_requested') or ''),
        'voice_provider_requested': str(voice_meta.get('voice_provider_requested') or 'default'),
        'voice_provider_used': str(voice_meta.get('voice_provider_used') or 'default'),
        'voice_fallback': bool(voice_meta.get('voice_fallback')),
        'voice_fallback_reason': str(voice_meta.get('voice_fallback_reason') or ''),
        'model': realtime_model,
        'streaming': True,
        'true_model_streaming': True,
        **trace_fields,
    }
    yield {
        'type': 'audio_meta',
        'sample_rate': sample_rate,
        'channels': 1,
        'format': 'pcm_s16le',
        'streaming': True,
        **trace_fields,
    }

    saw_audio = False
    first_audio_deadline = time.perf_counter() + DASHSCOPE_TTS_REALTIME_FIRST_AUDIO_TIMEOUT_SEC
    while True:
        try:
            timeout_sec = DASHSCOPE_TTS_REALTIME_TIMEOUT_SEC
            if not saw_audio:
                remaining = first_audio_deadline - time.perf_counter()
                if remaining <= 0:
                    yield {'type': 'tts_error', 'error': 'dashscope_realtime_first_audio_timeout'}
                    break
                timeout_sec = min(timeout_sec, max(0.1, remaining))
            event = event_queue.get(timeout=timeout_sec)
        except queue.Empty:
            yield {
                'type': 'tts_error',
                'error': 'dashscope_realtime_first_audio_timeout' if not saw_audio else 'dashscope_realtime_timeout',
            }
            break
        if event is None:
            break
        event_type = event.get('type')
        if event_type in {'tts_realtime_open', 'tts_realtime_session', 'tts_realtime_response_done'}:
            continue
        if event_type == 'tts_realtime_close':
            continue
        if event_type == 'tts_error':
            yield _with_tts_trace(req, event)
            break
        if event_type == 'audio_chunk':
            saw_audio = True
        yield _with_tts_trace(req, event)

    pcm_all = b''.join(pcm_parts)
    audio_url = ''
    pcm_samples = len(pcm_all) // 2
    if pcm_all:
        audio_url, out_path = _write_pcm16_wav(pcm_all, sample_rate=sample_rate, prefix='qwen3_tts_realtime')
        logger.info(
            'tts.realtime.done path=%s url=%s total_ms=%.2f bytes=%d text_len=%d',
            out_path,
            audio_url,
            (time.perf_counter() - t_start) * 1000,
            len(pcm_all),
            len(text),
        )
    yield {
        'type': 'tts_segment_end',
        'text': text,
        'audio_url': audio_url,
        'pcm_bytes': len(pcm_all),
        'pcm_samples': pcm_samples,
        'sample_rate': sample_rate,
        'voice_id_requested': str(voice_meta.get('voice_id_requested') or ''),
        'voice_provider_requested': str(voice_meta.get('voice_provider_requested') or 'default'),
        'voice_provider_used': str(voice_meta.get('voice_provider_used') or 'default'),
        'voice_fallback': bool(voice_meta.get('voice_fallback')),
        'voice_fallback_reason': str(voice_meta.get('voice_fallback_reason') or ''),
        'model': realtime_model,
        'true_model_streaming': True,
        'generate_ms': round((time.perf_counter() - t_start) * 1000, 2),
        'streaming': True,
        **trace_fields,
    }


@app.post("/tts/synthesize_stream")
async def synthesize_speech_stream(req: TTSRequest):
    """Synthesize one TTS segment with DashScope Qwen-TTS realtime PCM chunks."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()

    def gen() -> Iterator[str]:
        try:
            for event in _dashscope_realtime_stream_events(req):
                yield _ndjson_event(_with_tts_trace(req, event))
        except Exception as exc:
            logger.exception('tts synthesize stream failed: %s', exc)
            yield _ndjson_event(_with_tts_trace(req, {'type': 'tts_error', 'error': str(exc)}))

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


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
    fingerprint = hashlib.sha256()
    fingerprint.update(audio_path.read_bytes())
    fingerprint.update((ref_text or '').strip().encode('utf-8'))
    fingerprint.update((language or '').strip().encode('utf-8'))
    fingerprint.update(str(bool(x_vector_only_mode)).encode('ascii'))
    derived_profile_id = f'adhoc-{fingerprint.hexdigest()[:20]}'
    prepare = _prepare_voice_profile(audio_path, derived_profile_id, ref_text, language, x_vector_only_mode)
    if not prepare.get('ok'):
        return prepare
    payload = _clone_voice_from_profile(derived_profile_id, target_text, language, include_pcm)
    payload.setdefault('voice_profile_id', derived_profile_id)
    payload['voice_profile_cache_hit'] = bool(prepare.get('cache_hit'))
    payload['voice_profile_prepare_ms'] = prepare.get('prepare_ms')
    payload['x_vector_only_mode'] = bool(x_vector_only_mode)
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


def _voice_profile_cache_key(voice_profile_id: str, target_model: str | None = None) -> str:
    clean_id = (voice_profile_id or '').strip()
    model = (target_model or DASHSCOPE_TTS_CLONE_MODEL).strip() or DASHSCOPE_TTS_CLONE_MODEL
    return clean_id if model == DASHSCOPE_TTS_CLONE_MODEL else f'{clean_id}::{model}'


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
    target_model: str | None = None,
) -> dict[str, Any]:
    if not ENABLE_VOICE_PROFILE_CACHE:
        return {'ok': False, 'error': 'voice_profile_cache_disabled'}
    clean_id = (voice_profile_id or '').strip()
    if not clean_id:
        return {'ok': False, 'error': 'voice_profile_id_empty'}
    resolved_target_model = (target_model or DASHSCOPE_TTS_CLONE_MODEL).strip() or DASHSCOPE_TTS_CLONE_MODEL
    cache_key = _voice_profile_cache_key(clean_id, resolved_target_model)
    cached = _voice_profile_get(cache_key)
    if cached is not None:
        return {
            'ok': True,
            'voice_profile_id': clean_id,
            'voice': str(cached.get('voice') or ''),
            'target_model': str(cached.get('target_model') or resolved_target_model),
            'cache_hit': True,
            'prepare_ms': 0.0,
            'items': len(VOICE_PROFILE_CACHE),
            'evictions': VOICE_PROFILE_CACHE_EVICTIONS,
        }
    logger.info('tts.voice_profile.prepare.start id=%s ref_path=%s bytes=%d language=%s target_model=%s', clean_id, audio_path, audio_path.stat().st_size, language, resolved_target_model)
    t_prepare = time.perf_counter()
    created = _dashscope_create_voice(audio_path, _dashscope_voice_name(cache_key), target_model=resolved_target_model)
    prepare_ms = (time.perf_counter() - t_prepare) * 1000
    _voice_profile_put(
        cache_key,
        {
            'voice_profile_id': clean_id,
            'voice': created['voice'],
            'target_model': str(created.get('target_model') or resolved_target_model),
            'dashscope_request_id': created.get('request_id'),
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
        'voice': created['voice'],
        'target_model': str(created.get('target_model') or resolved_target_model),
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
    item = _voice_profile_get(_voice_profile_cache_key(clean_id, DASHSCOPE_TTS_CLONE_MODEL)) or _voice_profile_get(clean_id)
    if item is None:
        return {'ok': False, 'error': 'voice_profile_not_found', 'voice_profile_id': clean_id}
    lang = (language or item.get('language') or QWEN_TTS_DEFAULT_LANGUAGE).strip() or QWEN_TTS_DEFAULT_LANGUAGE
    logger.info('tts.clone_profile.start id=%s text_len=%d language=%s include_pcm=%s', clean_id, len(text), lang, include_pcm)
    t_clone = time.perf_counter()
    payload = _dashscope_synthesize_audio(
        text=text,
        voice=str(item.get('voice') or ''),
        model=str(item.get('target_model') or DASHSCOPE_TTS_CLONE_MODEL),
        prefix='qwen3_tts_clone_profile',
        include_pcm=include_pcm,
    )
    clone_ms = (time.perf_counter() - t_clone) * 1000
    payload.update(
        {
            'language': lang,
            'voice_profile_id': clean_id,
            'voice_profile_cache_hit': True,
            'text': text,
            'clone_ms': round(clone_ms, 2),
        }
    )
    out_path = Path(str(payload.get('path') or ''))
    logger.info(
        'tts.clone_profile.done id=%s out_path=%s clone_ms=%.2f bytes=%d include_pcm=%s',
        clean_id,
        payload.get('path'),
        clone_ms,
        out_path.stat().st_size if str(payload.get('path') or '') and out_path.exists() else 0,
        include_pcm,
    )
    return payload


@app.post("/tts/voice_profile/prepare")
async def prepare_voice_profile_endpoint(
    file: UploadFile = File(...),
    voice_profile_id: str = Form(''),
    ref_text: str = Form(''),
    language: str = Form(QWEN_TTS_DEFAULT_LANGUAGE),
    x_vector_only_mode: bool = Form(False),
    target_model: str = Form(''),
):
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    clean_id = (voice_profile_id or '').strip()
    if not clean_id:
        clean_id = hashlib.sha256(f'{file.filename or ""}:{time.time():.6f}'.encode('utf-8')).hexdigest()[:16]
    resolved_target_model = (target_model or DASHSCOPE_TTS_CLONE_MODEL).strip() or DASHSCOPE_TTS_CLONE_MODEL
    cached = _voice_profile_get(_voice_profile_cache_key(clean_id, resolved_target_model))
    if cached is not None:
        return {
            'ok': True,
            'voice_profile_id': clean_id,
            'voice': str(cached.get('voice') or ''),
            'target_model': str(cached.get('target_model') or resolved_target_model),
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
        return await asyncio.to_thread(_prepare_voice_profile, audio_path, clean_id, ref_text, language, x_vector_only_mode, resolved_target_model)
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
        payload = await asyncio.to_thread(_clone_voice_from_profile, req.voice_profile_id, req.text, req.language, True)
        return _with_tts_trace(req, payload)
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
    """Create or reuse a DashScope voice profile from reference audio and synthesize text."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    target_text = (text or '').strip()
    if not target_text:
        return {'ok': False, 'error': 'text_empty'}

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
    """Voice-clone one short segment through DashScope and return raw PCM."""
    if not TTS_ENABLED:
        return _tts_disabled_payload()
    target_text = (text or '').strip()
    if not target_text:
        return {'ok': False, 'error': 'text_empty'}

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
