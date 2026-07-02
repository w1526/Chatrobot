"""Vision & Digital Human Service.

This service exposes model-specific digital-human entrypoints while keeping the
feature disabled by default. The chatbot can call it safely in the main chain;
real inference only runs after DIGITAL_HUMAN_ENABLED=1 and the required model
code/checkpoints are mounted.
"""
from __future__ import annotations

import logging
import os
import asyncio
import queue
import base64
import hashlib
import json
import shlex
import audioop
import math
import subprocess
import sys
import threading
import time
import uuid
import wave
import importlib.util
import traceback
import struct
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


LOG_PATH = Path(os.getenv('VISION_LOG_PATH', '/app/chatrobot_system/logs/vision_stdout.log'))
try:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
except OSError:
    LOG_PATH = Path(os.getenv('VISION_LOG_FALLBACK_PATH', '/tmp/chatrobot/vision_stdout.log'))
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def _env_bool(name: str, default: str = '0') -> bool:
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


def _json_env(name: str, default: Any) -> Any:
    raw = os.getenv(name, '').strip()
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        logger.warning('invalid json env ignored name=%s', name)
        return default


def _normalize_digital_human_2d(value: str | None, fallback: str = 'flashhead_2d') -> str:
    raw = str(value or '').strip()
    key = raw.lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'flashhead': 'flashhead_2d',
        'flashhead_2d': 'flashhead_2d',
        'soulx_flashhead': 'flashhead_2d',
        'soulx_flashhead_2d': 'flashhead_2d',
        '2d_clone': 'flashhead_2d',
        'musetalk': 'musetalk',
        'musetalk_v15': 'musetalk',
        'realtime_2d': 'musetalk',
        'mock': 'mock',
        'none': 'none',
        'off': 'none',
        'disabled': 'none',
    }
    return aliases.get(key) or str(fallback or 'flashhead_2d').strip() or 'flashhead_2d'


DIGITAL_HUMAN_ENABLED = _env_bool('DIGITAL_HUMAN_ENABLED', '0')
DIGITAL_HUMAN_DEFAULT_MODE = _normalize_digital_human_2d(
    os.getenv('DIGITAL_HUMAN_2D'),
    os.getenv('DIGITAL_HUMAN_DEFAULT_MODE', os.getenv('DIGITAL_HUMAN_BACKEND', 'flashhead_2d')),
)
DIGITAL_HUMAN_BACKEND = _normalize_digital_human_2d(
    os.getenv('DIGITAL_HUMAN_2D'),
    os.getenv('DIGITAL_HUMAN_BACKEND', DIGITAL_HUMAN_DEFAULT_MODE),
)
DIGITAL_HUMAN_STREAM_MODE = os.getenv('DIGITAL_HUMAN_STREAM_MODE', 'flashhead_frames').strip().lower() or 'flashhead_frames'
DIGITAL_HUMAN_TIMEOUT = int(os.getenv('DIGITAL_HUMAN_TIMEOUT', '1800'))
DIGITAL_HUMAN_ASYNC_ENABLED = _env_bool('DIGITAL_HUMAN_ASYNC_ENABLED', '1')
DIGITAL_HUMAN_MAX_WORKERS = max(1, int(os.getenv('DIGITAL_HUMAN_MAX_WORKERS', '1')))
DIGITAL_HUMAN_QUEUE_LIMIT = max(1, int(os.getenv('DIGITAL_HUMAN_QUEUE_LIMIT', '4')))
DIGITAL_HUMAN_REALTIME_TARGET_MS = max(100, int(os.getenv('DIGITAL_HUMAN_REALTIME_TARGET_MS', '1200')))
FLASHHEAD_INPROCESS_ENABLED = _env_bool('FLASHHEAD_INPROCESS_ENABLED', '1')
DIGITAL_HUMAN_FRAME_POLL_MS = max(20, int(os.getenv('DIGITAL_HUMAN_FRAME_POLL_MS', '40')))
DIGITAL_HUMAN_STREAM_IDLE_TIMEOUT = max(5, int(os.getenv('DIGITAL_HUMAN_STREAM_IDLE_TIMEOUT', '180')))
WEBRTC_ICE_SERVERS = _json_env('WEBRTC_ICE_SERVERS', _json_env('DIGITAL_HUMAN_WEBRTC_ICE_SERVERS', []))
WEBRTC_AUDIO_SAMPLE_RATE = max(8000, min(48000, int(os.getenv('WEBRTC_AUDIO_SAMPLE_RATE', '24000'))))
DIGITAL_HUMAN_BUILTIN_2D_FALLBACK = _env_bool('DIGITAL_HUMAN_BUILTIN_2D_FALLBACK', '1')
DIGITAL_HUMAN_BUILTIN_2D_FPS = max(8, min(30, int(os.getenv('DIGITAL_HUMAN_BUILTIN_2D_FPS', '20'))))

OUTPUT_DIR = Path(os.getenv('DIGITAL_HUMAN_OUTPUT_DIR', '/app/digital_human_outputs'))
TTS_AUDIO_DIR = Path(os.getenv('TTS_AUDIO_DIR') or os.getenv('QWEN_TTS_OUTPUT_DIR') or '/app/tts_audio')
try:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    OUTPUT_DIR = Path(os.getenv('DIGITAL_HUMAN_OUTPUT_FALLBACK_DIR', '/tmp/chatrobot/digital_human_outputs'))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_AUDIO_DIR = OUTPUT_DIR / 'uploaded_audio'
UPLOAD_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

FLASHHEAD_ROOT = Path(os.getenv('FLASHHEAD_ROOT', '/app/repos/FlashHead'))
FLASHHEAD_CKPT_DIR = Path(os.getenv('FLASHHEAD_CKPT_DIR', '/app/models/SoulX-FlashHead-1_3B'))
FLASHHEAD_WAV2VEC_DIR = Path(os.getenv('FLASHHEAD_WAV2VEC_DIR', '/app/models/wav2vec2-base-960h'))
FLASHHEAD_DEFAULT_IMAGE = Path(os.getenv('FLASHHEAD_DEFAULT_IMAGE', FLASHHEAD_ROOT / 'examples' / 'girl.png'))
FLASHHEAD_MODEL_TYPE = os.getenv('FLASHHEAD_MODEL_TYPE', 'lite')
FLASHHEAD_AUDIO_ENCODE_MODE = os.getenv('FLASHHEAD_AUDIO_ENCODE_MODE', 'stream')
FLASHHEAD_LITE_STREAMING_ENABLED = _env_bool('FLASHHEAD_LITE_STREAMING_ENABLED', '0')
FLASHHEAD_LITE_FALLBACK_TO_CURRENT = _env_bool('FLASHHEAD_LITE_FALLBACK_TO_CURRENT', '1')
FLASHHEAD_MSE_MP4_MIME = 'video/mp4; codecs="avc1.64001e, mp4a.40.2"'
try:
    FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS = max(100, min(30000, int(os.getenv('FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS', '2500'))))
except ValueError:
    FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS = 2500
try:
    FLASHHEAD_EMIT_FRAME_COUNT = max(1, min(24, int(os.getenv('FLASHHEAD_EMIT_FRAME_COUNT', '1'))))
except ValueError:
    FLASHHEAD_EMIT_FRAME_COUNT = 1

IDOL_ROOT = Path(os.getenv('IDOL_ROOT', '/app/repos/IDOL'))
IDOL_DEFAULT_RESUME = os.getenv('IDOL_DEFAULT_RESUME_PATH', '')
IDOL_DEFAULT_RENDER_MODE = os.getenv('IDOL_DEFAULT_RENDER_MODE', 'novel_pose')

EMOTALK_ROOT = Path(os.getenv('EMOTALK_ROOT', '/app/repos/Emotalk'))
EMOTALK_ENTRY = os.getenv('EMOTALK_ENTRY', 'demo.py')
EMOTALK_CKPT_PATH = Path(os.getenv('EMOTALK_CKPT_PATH', '/app/models/EmoTalk/pretrain_model/EmoTalk.pth'))

MUSETALK_ROOT = Path(os.getenv('MUSETALK_ROOT', '/models/digital_human/MuseTalk'))
MUSETALK_MODEL_DIR = Path(os.getenv('MUSETALK_MODEL_DIR', '/models/digital_human/musetalk'))
MUSETALK_V15_MODEL_DIR = Path(os.getenv('MUSETALK_V15_MODEL_DIR', '/models/digital_human/musetalkV15'))
MUSETALK_VAE_DIR = Path(os.getenv('MUSETALK_VAE_DIR', '/models/digital_human/sd-vae'))
MUSETALK_WHISPER_DIR = Path(os.getenv('MUSETALK_WHISPER_DIR', '/models/digital_human/whisper'))
MUSETALK_DWPOSE_DIR = Path(os.getenv('MUSETALK_DWPOSE_DIR', '/models/digital_human/dwpose'))
MUSETALK_FACE_PARSE_DIR = Path(os.getenv('MUSETALK_FACE_PARSE_DIR', '/models/digital_human/face-parse-bisent'))
AVATAR_ASSET_DIR = Path(os.getenv('AVATAR_ASSET_DIR', '/models/digital_human/avatars'))
MUSETALK_DEFAULT_IMAGE = Path(os.getenv('MUSETALK_DEFAULT_IMAGE', str(FLASHHEAD_DEFAULT_IMAGE)))
MUSETALK_DEFAULT_VIDEO_RAW = os.getenv('MUSETALK_DEFAULT_VIDEO', '').strip()
MUSETALK_DEFAULT_VIDEO = Path(MUSETALK_DEFAULT_VIDEO_RAW) if MUSETALK_DEFAULT_VIDEO_RAW else None
MUSETALK_DEFAULT_AVATAR_ID = os.getenv('MUSETALK_DEFAULT_AVATAR_ID', 'musetalk_avatar1').strip() or 'musetalk_avatar1'
MUSETALK_FPS = max(1, int(os.getenv('MUSETALK_FPS', '25')))
MUSETALK_BATCH_SIZE = max(1, int(os.getenv('MUSETALK_BATCH_SIZE', '4')))
MUSETALK_EXTRA_MARGIN = max(0, int(os.getenv('MUSETALK_EXTRA_MARGIN', '10')))
MUSETALK_PARSING_MODE = os.getenv('MUSETALK_PARSING_MODE', 'jaw').strip() or 'jaw'
MUSETALK_LEFT_CHEEK_WIDTH = max(20, min(180, int(os.getenv('MUSETALK_LEFT_CHEEK_WIDTH', '90'))))
MUSETALK_RIGHT_CHEEK_WIDTH = max(20, min(180, int(os.getenv('MUSETALK_RIGHT_CHEEK_WIDTH', '90'))))
MUSETALK_USE_FLOAT16 = _env_bool('MUSETALK_USE_FLOAT16', '0')
MUSETALK_USE_SAVED_COORD = _env_bool('MUSETALK_USE_SAVED_COORD', '1')
MUSETALK_SAVE_COORD = _env_bool('MUSETALK_SAVE_COORD', '1')
MUSETALK_CUDA_VISIBLE_DEVICES = os.getenv('MUSETALK_CUDA_VISIBLE_DEVICES', '').strip()
MUSETALK_COMMAND_TEMPLATE = os.getenv('MUSETALK_COMMAND_TEMPLATE', '').strip()
MUSETALK_FRAME_GLOB = os.getenv('MUSETALK_FRAME_GLOB', '*.jpg,*.jpeg,*.png').strip()
MUSETALK_PREPROCESS_SOURCE = _env_bool('MUSETALK_PREPROCESS_SOURCE', '1')
MUSETALK_SOURCE_SIZE = max(256, min(1280, int(os.getenv('MUSETALK_SOURCE_SIZE', '768'))))
MUSETALK_FACE_CROP_SCALE = max(1.8, min(5.0, float(os.getenv('MUSETALK_FACE_CROP_SCALE', '3.2'))))
MUSETALK_FACE_CROP_Y_OFFSET = max(-1.0, min(1.0, float(os.getenv('MUSETALK_FACE_CROP_Y_OFFSET', '0.22'))))
MUSETALK_QUALITY_CHECK = _env_bool('MUSETALK_QUALITY_CHECK', '1')
MUSETALK_MOUTH_MOTION_MIN_DIFF = max(0.0, float(os.getenv('MUSETALK_MOUTH_MOTION_MIN_DIFF', '0.03')))


app = FastAPI(title='Vision & Digital Human Service')
app.mount('/outputs', StaticFiles(directory=str(OUTPUT_DIR)), name='digital_human_outputs')

_TASK_LOCK = threading.Lock()
_TASKS: Dict[str, Dict[str, Any]] = {}
TASKS_SNAPSHOT_PATH = OUTPUT_DIR / 'task_records.json'
_EXECUTOR = ThreadPoolExecutor(max_workers=DIGITAL_HUMAN_MAX_WORKERS)
_FLASHHEAD_RUN_LOCK = threading.Lock()
_FLASHHEAD_API: Dict[str, Any] | None = None
_FLASHHEAD_LITE_INFERENCER: Any | None = None
_FLASHHEAD_LITE_INFERENCER_KEY = ''
_FLASHHEAD_LITE_IMPORT_ERROR = ''
_FLASHHEAD_PIPELINES: Dict[str, Dict[str, Any]] = {}
_FLASHHEAD_SESSION_LOCK = threading.Lock()
_FLASHHEAD_SESSIONS: Dict[str, Dict[str, Any]] = {}
_AVATAR_LOCK = threading.Lock()
_AVATAR_SESSIONS: Dict[str, Dict[str, Any]] = {}
_AVATAR_FRAME_QUEUES: Dict[str, "queue.Queue[Dict[str, Any]]"] = {}
_WEBRTC_SESSIONS: Dict[str, Dict[str, Any]] = {}
_WEBRTC_SYNC_SESSIONS: Dict[str, Dict[str, Any]] = {}
_AV_WS_SESSIONS: Dict[str, Dict[str, Any]] = {}

_AV_WS_HEADER_VERSION = 1
_AV_WS_KIND_AUDIO = 1
_AV_WS_KIND_VIDEO = 2
_AV_WS_HEADER_STRUCT = struct.Struct("!BBHIIIII")


@dataclass
class FrameAudioItem:
    video_frame: Any
    audio_segment: bytes
    sample_rate: int
    fps: int
    frame_index: int
    speech_id: str = ''
    end_of_speech: bool = False


def _persist_tasks() -> None:
    try:
        TASKS_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        TASKS_SNAPSHOT_PATH.write_text(json.dumps(_TASKS, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as exc:
        logger.warning('persist task records failed: %s', exc)


def _load_tasks() -> None:
    if not TASKS_SNAPSHOT_PATH.exists():
        return
    try:
        data = json.loads(TASKS_SNAPSHOT_PATH.read_text(encoding='utf-8'))
        if isinstance(data, dict):
            _TASKS.clear()
            for key, value in data.items():
                if isinstance(value, dict):
                    _TASKS[str(key)] = value
    except Exception as exc:
        logger.warning('load task records failed: %s', exc)


_load_tasks()


def _has_file(path: Path, *names: str) -> bool:
    return path.exists() and any((path / name).exists() for name in names)


def _has_large_file(path: Path, min_bytes: int, *names: str) -> bool:
    if not path.exists():
        return False
    for name in names:
        candidate = path / name
        if candidate.exists() and candidate.stat().st_size >= min_bytes:
            return True
    return False


def _flashhead_ckpt_ready() -> bool:
    return _has_file(FLASHHEAD_CKPT_DIR, 'model_index.json') and (
        (FLASHHEAD_CKPT_DIR / 'Model_Lite' / 'diffusion_pytorch_model.safetensors').exists()
        or (FLASHHEAD_CKPT_DIR / 'Model_Pro' / 'diffusion_pytorch_model.safetensors').exists()
    )


def _wav2vec_ready() -> bool:
    return _has_file(FLASHHEAD_WAV2VEC_DIR, 'config.json') and (
        _has_large_file(FLASHHEAD_WAV2VEC_DIR, 300 * 1024 * 1024, 'pytorch_model.bin', 'model.safetensors')
    )


def _musetalk_v15_ready() -> bool:
    return (
        _has_file(MUSETALK_V15_MODEL_DIR, 'musetalk.json')
        and _has_large_file(MUSETALK_V15_MODEL_DIR, 10 * 1024 * 1024, 'unet.pth')
    )


def _musetalk_repo_ready() -> bool:
    return (MUSETALK_ROOT / 'scripts' / 'inference.py').exists()


def _musetalk_aux_status() -> Dict[str, Any]:
    status = {
        'vae_dir': str(MUSETALK_VAE_DIR),
        'vae_found': _has_file(MUSETALK_VAE_DIR, 'config.json') and _has_large_file(MUSETALK_VAE_DIR, 1024 * 1024, 'diffusion_pytorch_model.bin', 'diffusion_pytorch_model.safetensors'),
        'whisper_dir': str(MUSETALK_WHISPER_DIR),
        'whisper_found': (
            _has_file(MUSETALK_WHISPER_DIR, 'config.json', 'preprocessor_config.json')
            and _has_large_file(MUSETALK_WHISPER_DIR, 10 * 1024 * 1024, 'pytorch_model.bin', 'model.safetensors')
        ),
        'dwpose_dir': str(MUSETALK_DWPOSE_DIR),
        'dwpose_found': _has_large_file(MUSETALK_DWPOSE_DIR, 1024 * 1024, 'dw-ll_ucoco_384.pth'),
        'face_parse_dir': str(MUSETALK_FACE_PARSE_DIR),
        'face_parse_found': (
            _has_large_file(MUSETALK_FACE_PARSE_DIR, 1024 * 1024, '79999_iter.pth')
            and _has_large_file(MUSETALK_FACE_PARSE_DIR, 1024 * 1024, 'resnet18-5c106cde.pth')
        ),
    }
    missing = []
    for key, label in [
        ('vae_found', 'sd-vae'),
        ('whisper_found', 'whisper-tiny'),
        ('dwpose_found', 'DWPose'),
        ('face_parse_found', 'face-parse-bisent'),
    ]:
        if not status[key]:
            missing.append(label)
    status['ready'] = not missing
    status['missing'] = missing
    return status


def _musetalk_official_ready() -> bool:
    return _musetalk_repo_ready() and _musetalk_v15_ready() and bool(_musetalk_aux_status().get('ready'))


def _is_realtime_2d_mode(mode: str = '') -> bool:
    raw = (mode or DIGITAL_HUMAN_BACKEND or '').strip().lower()
    return raw in {'musetalk', 'musetalk_v15', 'realtime_2d'}


def _flashhead_frame_stream_ready() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'flashhead_frames'


def _torch_gpu_status(load_torch: bool | None = None) -> Dict[str, Any]:
    status: Dict[str, Any] = {
        'nvidia_visible_devices': os.getenv('NVIDIA_VISIBLE_DEVICES', ''),
        'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES', ''),
        'torch_found': importlib.util.find_spec('torch') is not None,
        'torch_checked': False,
        'cuda_available': False,
        'device_count': 0,
        'devices': [],
    }
    if not status['torch_found']:
        return status
    if load_torch is None:
        load_torch = _env_bool('DIGITAL_HUMAN_HEALTH_CHECK_TORCH', '0')
    if not load_torch:
        status['note'] = 'Set DIGITAL_HUMAN_HEALTH_CHECK_TORCH=1 to import torch during health checks.'
        return status
    try:
        import torch

        status['torch_checked'] = True
        status['torch_version'] = getattr(torch, '__version__', '')
        status['torch_cuda_version'] = getattr(torch.version, 'cuda', '')
        status['cuda_available'] = bool(torch.cuda.is_available())
        status['device_count'] = int(torch.cuda.device_count()) if status['cuda_available'] else 0
        status['devices'] = [
            {
                'index': index,
                'name': torch.cuda.get_device_name(index),
                'capability': '.'.join(str(part) for part in torch.cuda.get_device_capability(index)),
            }
            for index in range(status['device_count'])
        ]
    except Exception as exc:
        status['error'] = str(exc)
    return status


def _gpu_ready() -> bool:
    status = _torch_gpu_status(load_torch=True)
    return bool(status.get('cuda_available') and status.get('device_count'))


def _flashhead_api() -> Dict[str, Any]:
    global _FLASHHEAD_API
    if _FLASHHEAD_API is not None:
        return _FLASHHEAD_API

    original_cwd = os.getcwd()
    if str(FLASHHEAD_ROOT) not in sys.path:
        sys.path.insert(0, str(FLASHHEAD_ROOT))
    try:
        os.chdir(str(FLASHHEAD_ROOT))
        from flash_head.inference import get_audio_embedding, get_base_data, get_infer_params, get_pipeline, run_pipeline
        from generate_video import save_video
    finally:
        os.chdir(original_cwd)

    _FLASHHEAD_API = {
        'get_audio_embedding': get_audio_embedding,
        'get_base_data': get_base_data,
        'get_infer_params': get_infer_params,
        'get_pipeline': get_pipeline,
        'run_pipeline': run_pipeline,
        'save_video': save_video,
    }
    return _FLASHHEAD_API


def _flashhead_lite_api_ready() -> bool:
    if not FLASHHEAD_LITE_STREAMING_ENABLED:
        return False
    if not (FLASHHEAD_ROOT / 'flashhead_lite_streaming_inferencer.py').exists():
        return False
    if not _flashhead_ckpt_ready() or not _wav2vec_ready():
        return False
    return True


def _get_flashhead_lite_inferencer(image_path: Path, *, base_seed: int = 42, use_face_crop: bool = False) -> Any:
    global _FLASHHEAD_LITE_INFERENCER, _FLASHHEAD_LITE_INFERENCER_KEY, _FLASHHEAD_LITE_IMPORT_ERROR
    if str(FLASHHEAD_ROOT) not in sys.path:
        sys.path.insert(0, str(FLASHHEAD_ROOT))
    key = '|'.join([str(FLASHHEAD_CKPT_DIR), str(FLASHHEAD_WAV2VEC_DIR)])
    try:
        original_cwd = os.getcwd()
        try:
            os.chdir(str(FLASHHEAD_ROOT))
            from flashhead_lite_streaming_inferencer import FlashHeadLiteStreamingInferencer
            if _FLASHHEAD_LITE_INFERENCER is None or _FLASHHEAD_LITE_INFERENCER_KEY != key:
                _FLASHHEAD_LITE_INFERENCER = FlashHeadLiteStreamingInferencer(
                    ckpt_dir=str(FLASHHEAD_CKPT_DIR),
                    wav2vec_dir=str(FLASHHEAD_WAV2VEC_DIR),
                    person_png=str(image_path),
                    emit_frame_count=FLASHHEAD_EMIT_FRAME_COUNT,
                    base_seed=int(base_seed or 42),
                    use_face_crop=bool(use_face_crop),
                )
                _FLASHHEAD_LITE_INFERENCER_KEY = key
            elif str(getattr(_FLASHHEAD_LITE_INFERENCER, 'person_png', '')) != str(image_path):
                _FLASHHEAD_LITE_INFERENCER.replace_person_image(
                    str(image_path),
                    base_seed=int(base_seed or 42),
                    use_face_crop=bool(use_face_crop),
                )
        finally:
            os.chdir(original_cwd)
        _FLASHHEAD_LITE_IMPORT_ERROR = ''
        return _FLASHHEAD_LITE_INFERENCER
    except Exception as exc:
        _FLASHHEAD_LITE_IMPORT_ERROR = str(exc)
        raise


def _flashhead_pipeline_key(model_type: str, image_path: Path) -> str:
    return '|'.join([
        str(FLASHHEAD_CKPT_DIR),
        str(FLASHHEAD_WAV2VEC_DIR),
        model_type,
        str(image_path),
        str(image_path.stat().st_mtime_ns if image_path.exists() else 0),
    ])


def _get_flashhead_pipeline(model_type: str, image_path: Path) -> Dict[str, Any]:
    key = _flashhead_pipeline_key(model_type, image_path)
    cached = _FLASHHEAD_PIPELINES.get(key)
    if cached:
        cached['cache_hit'] = True
        return cached

    api = _flashhead_api()
    original_cwd = os.getcwd()
    started_at = time.time()
    try:
        os.chdir(str(FLASHHEAD_ROOT))
        pipeline = api['get_pipeline'](
            world_size=1,
            ckpt_dir=str(FLASHHEAD_CKPT_DIR),
            wav2vec_dir=str(FLASHHEAD_WAV2VEC_DIR),
            model_type=model_type,
        )
        api['get_base_data'](
            pipeline,
            cond_image_path_or_dir=str(image_path),
            base_seed=42,
            use_face_crop=False,
        )
        infer_params = api['get_infer_params']()
    finally:
        os.chdir(original_cwd)

    cached = {
        'pipeline': pipeline,
        'infer_params': infer_params,
        'cache_hit': False,
        'loaded_at': time.time(),
        'load_elapsed_sec': round(time.time() - started_at, 3),
    }
    _FLASHHEAD_PIPELINES[key] = cached
    return cached


class VisionRequest(BaseModel):
    text: str = ''
    emotion: str = 'neutral'
    user_id: str = 'wca'
    mode: str = ''
    avatar_id: str = ''
    avatar_provider: str = ''
    avatar_config: Dict[str, Any] = {}
    audio_url: str = ''
    audio_urls: List[str] = []
    audio_path: str = ''
    image_path: str = ''
    model_type: str = ''
    session_id: str = ''
    turn_id: int = 0
    segment_index: int = -1
    timeout_sec: Optional[int] = None


class AvatarInitRequest(BaseModel):
    avatar_id: str = ''
    session_id: str = ''
    image_path: str = ''
    video_path: str = ''
    force: bool = False
    backend: str = ''
    stream_mode: str = ''


class AvatarSpeakRequest(BaseModel):
    avatar_id: str = ''
    avatar_provider: str = ''
    avatar_config: Dict[str, Any] = {}
    session_id: str = ''
    audio_path: str = ''
    audio_url: str = ''
    image_path: str = ''
    video_path: str = ''
    emotion: str = 'neutral'
    expression: str = ''
    text: str = ''
    turn_id: int = 0
    segment_index: int = -1
    timeout_sec: Optional[int] = None
    stream_mode: str = ''
    fallback_video: bool = True


class FlashHeadSessionStartRequest(BaseModel):
    session_id: str = ''
    stream_session_id: str = ''
    stream_mode: str = ''
    avatar_id: str = ''
    image_path: str = ''
    model_type: str = ''
    turn_id: int = 0
    base_seed: int = 42
    use_face_crop: bool = False


class FlashHeadAudioChunkRequest(BaseModel):
    session_id: str
    stream_session_id: str = ''
    stream_mode: str = ''
    chunk_index: int
    audio_chunk_path: str = ''
    audio_path: str = ''
    audio_url: str = ''
    audio_b64: str = ''
    filename: str = ''
    text: str = ''
    turn_id: int = 0
    sample_rate: int = 0
    cleanup_audio: bool = False


class FlashHeadFinishRequest(BaseModel):
    session_id: str
    merge: bool = False
    cleanup: bool = True


class IdolRequest(BaseModel):
    input_path: str = ''
    resume_path: str = ''
    output_path: str = ''
    render_mode: str = ''
    timeout_sec: Optional[int] = None


class EmotalkRequest(BaseModel):
    audio_path: str = ''
    mesh_path: str = ''
    output_path: str = ''
    timeout_sec: Optional[int] = None


class VisionResponse(BaseModel):
    status: str
    message: str
    mode: str = ''
    enabled: bool = False
    task_id: str | None = None
    poll_url: str | None = None
    queued: bool = False
    real_time_fallback: bool = False
    available: Dict[str, Any] | None = None
    image_url: str | None = None
    video_url: str | None = None
    stream_url: str | None = None
    stream_mode: str | None = None
    output_path: str | None = None
    animation_data: Dict[str, Any] | None = None
    details: Dict[str, Any] | None = None


def _component_status() -> Dict[str, Any]:
    flashhead_entry = FLASHHEAD_ROOT / 'generate_video.py'
    idol_entry = IDOL_ROOT / 'run_demo.py'
    emotalk_entry = EMOTALK_ROOT / EMOTALK_ENTRY
    dependency_modules = ['torch', 'torchvision', 'xformers', 'xfuser', 'diffusers', 'transformers', 'cv2', 'librosa', 'mediapipe', 'decord', 'omegaconf', 'ffmpeg', 'moviepy', 'aiortc', 'av']
    gpu = _torch_gpu_status()
    musetalk_aux = _musetalk_aux_status()
    frame_stream_ready = _flashhead_frame_stream_ready()
    webrtc_ready = _flashhead_webrtc_ready()
    webrtc_sync_ready = _flashhead_webrtc_sync_ready()
    status = {
        'enabled': DIGITAL_HUMAN_ENABLED,
        'async_enabled': DIGITAL_HUMAN_ASYNC_ENABLED,
        'max_workers': DIGITAL_HUMAN_MAX_WORKERS,
        'queue_limit': DIGITAL_HUMAN_QUEUE_LIMIT,
        'real_time_target_ms': DIGITAL_HUMAN_REALTIME_TARGET_MS,
        'flashhead_inprocess_enabled': FLASHHEAD_INPROCESS_ENABLED,
        'flashhead_pipeline_cache_size': len(_FLASHHEAD_PIPELINES),
        'flashhead_session_count': len(_FLASHHEAD_SESSIONS),
        'flashhead_session_cache': {
            'audio_context': 'audio_dq',
            'motion_context': 'latent_motion_frames',
            'source': 'SoulX-FlashHead gradio_app_streaming.py',
        },
        'backend': DIGITAL_HUMAN_BACKEND,
        'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
        'legacy_compat_enabled': True,
        'ws_av_clocked_ready': True,
        'default_mode': DIGITAL_HUMAN_DEFAULT_MODE,
        'frame_stream_ready': frame_stream_ready,
        'output_dir': str(OUTPUT_DIR),
        'tts_audio_dir': str(TTS_AUDIO_DIR),
        'dependencies': {name: importlib.util.find_spec(name) is not None for name in dependency_modules},
        'gpu': gpu,
        'models': {
            'musetalk': {
                'name': 'MuseTalk 1.5',
                'musetalk_root': str(MUSETALK_ROOT),
                'musetalk_repo_found': _musetalk_repo_ready(),
                'musetalk_model_dir': str(MUSETALK_MODEL_DIR),
                'musetalk_v15_model_dir': str(MUSETALK_V15_MODEL_DIR),
                'musetalk_v15_found': _musetalk_v15_ready(),
                'musetalk_aux': musetalk_aux,
                'musetalk_official_ready': _musetalk_official_ready(),
                'avatar_asset_dir': str(AVATAR_ASSET_DIR),
                'default_image': str(MUSETALK_DEFAULT_IMAGE),
                'default_image_found': MUSETALK_DEFAULT_IMAGE.exists(),
                'default_video': str(MUSETALK_DEFAULT_VIDEO) if MUSETALK_DEFAULT_VIDEO else '',
                'default_video_found': MUSETALK_DEFAULT_VIDEO.exists() if MUSETALK_DEFAULT_VIDEO else False,
                'default_avatar_id': MUSETALK_DEFAULT_AVATAR_ID,
                'fps': MUSETALK_FPS,
                'batch_size': MUSETALK_BATCH_SIZE,
                'cuda_visible_devices': MUSETALK_CUDA_VISIBLE_DEVICES,
                'gpu_found': bool(gpu.get('cuda_available') and gpu.get('device_count')),
                'command_template_configured': bool(MUSETALK_COMMAND_TEMPLATE),
                'builtin_2d_fallback_enabled': DIGITAL_HUMAN_BUILTIN_2D_FALLBACK,
                'builtin_2d_fps': DIGITAL_HUMAN_BUILTIN_2D_FPS,
            },
            'soulx_flashhead_2d': {
                'name': 'SoulX-FlashHead',
                'repo_root': str(FLASHHEAD_ROOT),
                'entry': str(flashhead_entry),
                'repo_found': FLASHHEAD_ROOT.exists(),
                'entry_found': flashhead_entry.exists(),
                'ckpt_dir': str(FLASHHEAD_CKPT_DIR),
                'ckpt_found': _flashhead_ckpt_ready(),
                'wav2vec_dir': str(FLASHHEAD_WAV2VEC_DIR),
                'wav2vec_found': _wav2vec_ready(),
                'default_image': str(FLASHHEAD_DEFAULT_IMAGE),
                'default_image_found': FLASHHEAD_DEFAULT_IMAGE.exists(),
                'gpu_found': bool(gpu.get('cuda_available') and gpu.get('device_count')),
                'frame_stream_ready': frame_stream_ready,
                'lite_streaming_enabled': FLASHHEAD_LITE_STREAMING_ENABLED,
                'lite_streaming_ready': _flashhead_lite_api_ready(),
                'fallback_to_current': FLASHHEAD_LITE_FALLBACK_TO_CURRENT,
                'emit_frame_count': FLASHHEAD_EMIT_FRAME_COUNT,
                'first_frame_timeout_ms': FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS,
                'lite_import_error': _FLASHHEAD_LITE_IMPORT_ERROR,
                'ws_av_clocked_ready': True,
                'legacy_compat_enabled': True,
            },
            'idol_3d_clone': {
                'name': 'IDOL',
                'repo_root': str(IDOL_ROOT),
                'entry': str(idol_entry),
                'repo_found': IDOL_ROOT.exists(),
                'entry_found': idol_entry.exists(),
                'default_resume_path': IDOL_DEFAULT_RESUME,
                'default_resume_found': bool(IDOL_DEFAULT_RESUME and Path(IDOL_DEFAULT_RESUME).exists()),
            },
            'emotalk_3d_drive': {
                'name': 'Emotalk',
                'repo_root': str(EMOTALK_ROOT),
                'entry': str(emotalk_entry),
                'repo_found': EMOTALK_ROOT.exists(),
                'entry_found': emotalk_entry.exists(),
                'ckpt_path': str(EMOTALK_CKPT_PATH),
                'ckpt_found': EMOTALK_CKPT_PATH.exists(),
            },
        },
    }
    status.update(
        {
            'lite_streaming_enabled': FLASHHEAD_LITE_STREAMING_ENABLED,
            'lite_streaming_ready': _flashhead_lite_api_ready(),
            'fallback_to_current': FLASHHEAD_LITE_FALLBACK_TO_CURRENT,
            'emit_frame_count': FLASHHEAD_EMIT_FRAME_COUNT,
            'first_frame_timeout_ms': FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS,
        }
    )
    if webrtc_ready:
        status.update(
            {
                'fallback_stream_mode': 'flashhead_frames',
                'webrtc_ready': True,
                'webrtc_clock_mode': 'audio_master',
                'ice_servers': _webrtc_ice_servers(),
            }
        )
        status['models']['soulx_flashhead_2d'].update(
            {
                'webrtc_ready': True,
                'fallback_stream_mode': 'flashhead_frames',
                'webrtc_clock_mode': 'audio_master',
            }
        )
    if webrtc_sync_ready:
        status.update(
            {
                'fallback_stream_mode': 'flashhead_frames',
                'webrtc_ready': True,
                'webrtc_sync_ready': True,
                'webrtc_clock_mode': 'frame_audio_sync',
                'ice_servers': _webrtc_ice_servers(),
            }
        )
        status['models']['soulx_flashhead_2d'].update(
            {
                'webrtc_ready': True,
                'webrtc_sync_ready': True,
                'fallback_stream_mode': 'flashhead_frames',
                'webrtc_clock_mode': 'frame_audio_sync',
            }
        )
    return status


def _task_snapshot(task_id: str) -> Dict[str, Any]:
    with _TASK_LOCK:
        return dict(_TASKS.get(task_id) or {})


def _count_active_tasks() -> int:
    with _TASK_LOCK:
        return sum(1 for item in _TASKS.values() if item.get('status') in {'queued', 'running'})


def _put_task(task_id: str, item: Dict[str, Any]) -> None:
    with _TASK_LOCK:
        _TASKS[task_id] = dict(item)
        _persist_tasks()


def _patch_task(task_id: str, **updates: Any) -> None:
    with _TASK_LOCK:
        item = dict(_TASKS.get(task_id) or {})
        item.update(updates)
        _TASKS[task_id] = item
        _persist_tasks()


def _queue_response(mode: str, task_id: str, req: VisionRequest) -> VisionResponse:
    return VisionResponse(
        status='queued',
        message='FlashHead 真实视频推理已进入后台任务；前端保持真人照片预览，视频完成后自动切换播放。',
        mode=mode,
        enabled=True,
        task_id=task_id,
        poll_url=f'/vision/tasks/{task_id}',
        queued=True,
        real_time_fallback=True,
        available=_component_status(),
        animation_data={
            'talking': bool(req.audio_url or req.audio_urls or req.audio_path),
            'source': 'photo_video_pending',
            'target_ms': DIGITAL_HUMAN_REALTIME_TARGET_MS,
        },
    )


def _run_flashhead_task(task_id: str, req: VisionRequest) -> None:
    _patch_task(task_id, status='running', started_at=time.time())
    try:
        result = _clone_2d_sync(req)
        payload = result.dict() if hasattr(result, 'dict') else dict(result)
        _patch_task(
            task_id,
            status='success' if payload.get('status') == 'success' else 'failed',
            finished_at=time.time(),
            result=payload,
            video_url=payload.get('video_url') or '',
            message=payload.get('message') or '',
        )
    except Exception as exc:
        logger.exception('FlashHead task failed task_id=%s: %s', task_id, exc)
        _patch_task(task_id, status='failed', finished_at=time.time(), message=str(exc), result={'status': 'error', 'message': str(exc)})


def _submit_flashhead_task(req: VisionRequest, mode: str) -> VisionResponse:
    entry = FLASHHEAD_ROOT / 'generate_video.py'
    image_path = _flashhead_avatar_image_path(req.image_path or _avatar_config_image_path(req.avatar_config), req.avatar_id)
    if not entry.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 代码入口不存在。')
    if not _flashhead_ckpt_ready() or not _wav2vec_ready():
        return _unavailable_response(mode, 'SoulX-FlashHead 权重或 wav2vec2 目录未挂载。')
    if not _gpu_ready():
        return _unavailable_response(mode, 'SoulX-FlashHead 需要可用 NVIDIA GPU/CUDA，当前容器内 torch.cuda 不可用。')
    if not image_path.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 需要可访问的参考图片。', {'image_path': str(image_path)})
    if not _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls):
        return _unavailable_response(mode, 'SoulX-FlashHead 需要 TTS/语音音频文件，当前请求未提供可解析音频。')
    if _count_active_tasks() >= DIGITAL_HUMAN_QUEUE_LIMIT:
        return VisionResponse(
            status='busy',
            message='FlashHead 推理队列已满，请稍后重试真人照片视频生成。',
            mode=mode,
            enabled=True,
            real_time_fallback=True,
            available=_component_status(),
            animation_data={'talking': bool(req.audio_url or req.audio_urls or req.audio_path), 'source': 'photo_video_pending'},
        )
    task_id = uuid.uuid4().hex
    _put_task(
        task_id,
        {
            'task_id': task_id,
            'status': 'queued',
            'mode': mode,
            'created_at': time.time(),
            'message': 'queued',
            'video_url': '',
        },
    )
    _EXECUTOR.submit(_run_flashhead_task, task_id, req.copy(deep=True))
    return _queue_response(mode, task_id, req)


def _disabled_response(mode: str) -> VisionResponse:
    return VisionResponse(
        status='disabled',
        message='数字人模块已接入但当前默认关闭；设置 DIGITAL_HUMAN_ENABLED=1 后才会执行模型推理。',
        mode=mode,
        enabled=False,
        available=_component_status(),
        animation_data={'talking': False},
    )


def _unavailable_response(mode: str, message: str, details: Dict[str, Any] | None = None) -> VisionResponse:
    return VisionResponse(
        status='unavailable',
        message=message,
        mode=mode,
        enabled=DIGITAL_HUMAN_ENABLED,
        available=_component_status(),
        details=details or {},
        animation_data={'talking': False},
    )


def _timeout(req_timeout: Optional[int]) -> int:
    if req_timeout is None:
        return DIGITAL_HUMAN_TIMEOUT
    return max(30, min(int(req_timeout), 7200))


def _audio_url_to_path(audio_url: str = '') -> Path | None:
    if not audio_url:
        return None
    name = audio_url.rsplit('/', 1)[-1].split('?', 1)[0]
    if not name:
        return None
    candidate = TTS_AUDIO_DIR / name
    return candidate if candidate.exists() else None


def _concat_wavs(paths: List[Path]) -> Path | None:
    if not paths:
        return None
    if len(paths) == 1:
        return paths[0]
    output_path = _output_file('.wav')
    params = None
    try:
        with wave.open(str(output_path), 'wb') as out:
            for path in paths:
                with wave.open(str(path), 'rb') as src:
                    src_params = src.getparams()
                    if params is None:
                        params = src_params
                        out.setparams(src_params)
                    elif (
                        src_params.nchannels != params.nchannels
                        or src_params.sampwidth != params.sampwidth
                        or src_params.framerate != params.framerate
                    ):
                        logger.warning('Skip wav with incompatible params: %s', path)
                        continue
                    out.writeframes(src.readframes(src.getnframes()))
        return output_path if output_path.exists() else None
    except Exception as exc:
        logger.warning('concat wav failed: %s', exc)
        try:
            output_path.unlink(missing_ok=True)
        except Exception:
            pass
        return paths[0]


def _resolve_audio_path(audio_path: str = '', audio_url: str = '', audio_urls: Optional[List[str]] = None) -> Path | None:
    if audio_path:
        path = Path(audio_path)
        return path if path.exists() else None
    resolved = [path for path in (_audio_url_to_path(url) for url in (audio_urls or [])) if path is not None]
    if resolved:
        wavs = [path for path in resolved if path.suffix.lower() == '.wav']
        return _concat_wavs(wavs) if wavs else resolved[0]
    if not audio_url:
        return None
    return _audio_url_to_path(audio_url)


def _run_command(cmd: List[str], cwd: Path, timeout_sec: int, env_overrides: Dict[str, str] | None = None) -> Dict[str, Any]:
    started_at = time.time()
    logger.info('Running digital human command cwd=%s cmd=%s', cwd, ' '.join(cmd))
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        env=env,
    )
    elapsed = round(time.time() - started_at, 3)
    result = {
        'returncode': proc.returncode,
        'elapsed_sec': elapsed,
        'stdout_tail': proc.stdout[-2000:],
        'stderr_tail': proc.stderr[-2000:],
        'cmd': ' '.join(cmd),
    }
    if proc.returncode != 0:
        logger.error('Digital human command failed: %s', result)
    return result


def _sanitize_output_token(raw: str, fallback: str = 'default') -> str:
    clean = ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '_' for ch in str(raw or '').strip())
    clean = clean.strip('._')
    return clean[:80] or fallback


def _output_file(suffix: str, *, req: VisionRequest | None = None) -> Path:
    if req is not None and int(getattr(req, 'segment_index', -1) or -1) >= 0:
        session_id = _sanitize_output_token(str(getattr(req, 'session_id', '') or getattr(req, 'user_id', '') or 'default'))
        turn_id = max(0, int(getattr(req, 'turn_id', 0) or 0))
        segment_index = max(0, int(getattr(req, 'segment_index', 0) or 0))
        filename = f'{session_id}_turn{turn_id:04d}_seg{segment_index:04d}{suffix}'
        return OUTPUT_DIR / filename
    return OUTPUT_DIR / f'{uuid.uuid4().hex}{suffix}'


def _flashhead_session_dir(session_id: str) -> Path:
    path = OUTPUT_DIR / 'flashhead_sessions' / _sanitize_output_token(session_id or uuid.uuid4().hex)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _flashhead_public_url(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(OUTPUT_DIR.resolve())
        return f'/outputs/{rel.as_posix()}'
    except Exception:
        return f'/outputs/{path.name}'


def _flashhead_mse_chunk_path(path: Path) -> Path:
    suffix = path.suffix or '.mp4'
    return path.with_name(f'{path.stem}.mse{suffix}')


def _flashhead_probe_mse_mime(path: Path) -> str:
    cmd = [
        'ffprobe',
        '-v',
        'error',
        '-show_entries',
        'stream=codec_type,codec_name,profile,level',
        '-of',
        'json',
        str(path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(path.parent if path.parent.exists() else OUTPUT_DIR),
            text=True,
            capture_output=True,
            timeout=max(1, min(30, DIGITAL_HUMAN_TIMEOUT)),
        )
        if proc.returncode != 0:
            return FLASHHEAD_MSE_MP4_MIME
        payload = json.loads(proc.stdout or '{}')
        codecs: List[str] = []
        for stream in payload.get('streams') or []:
            codec_type = str(stream.get('codec_type') or '')
            codec_name = str(stream.get('codec_name') or '').lower()
            if codec_type == 'video' and codec_name == 'h264':
                profile = str(stream.get('profile') or '').lower()
                profile_hex = '64' if 'high' in profile else ('4d' if 'main' in profile else '42')
                try:
                    level_hex = f"{max(0, min(255, int(stream.get('level') or 30))):02x}"
                except Exception:
                    level_hex = '1e'
                codecs.append(f'avc1.{profile_hex}00{level_hex}')
            elif codec_type == 'audio' and codec_name == 'aac':
                codecs.append('mp4a.40.2')
        if codecs:
            return f'video/mp4; codecs="{", ".join(codecs)}"'
    except Exception:
        logger.debug('FlashHead ffprobe mime detection skipped for %s', path, exc_info=True)
    return FLASHHEAD_MSE_MP4_MIME


def _remux_mp4_for_mse(path: Path) -> Dict[str, Any]:
    output_path = _flashhead_mse_chunk_path(path)
    if not path.exists():
        return {
            'ok': False,
            'status': 'error',
            'output_path': str(output_path),
            'error': f'mp4 chunk not found: {path}',
        }
    cmd = [
        'ffmpeg',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        str(path),
        '-c',
        'copy',
        '-movflags',
        'frag_keyframe+empty_moov+default_base_moof',
        '-f',
        'mp4',
        str(output_path),
    ]
    result = _run_command(cmd, path.parent if path.parent.exists() else OUTPUT_DIR, max(1, min(300, DIGITAL_HUMAN_TIMEOUT)))
    ok = int(result.get('returncode', 1)) == 0 and output_path.exists()
    mime = _flashhead_probe_mse_mime(output_path if ok else path)
    return {
        'ok': ok,
        'status': 'done' if ok else 'error',
        'path': str(output_path) if ok else '',
        'url': _flashhead_public_url(output_path) if ok else '',
        'mime': mime,
        'output_path': str(output_path),
        'source_path': str(path),
        'result': result,
        'error': '' if ok else str(result.get('stderr_tail') or result.get('stdout_tail') or 'mse_remux_failed'),
    }


def _mark_flashhead_mp4_save_result(session_id: str, chunk_index: int, output_path: Path, result: Dict[str, Any]) -> None:
    sid = _sanitize_output_token(session_id or '')
    idx = max(0, int(chunk_index or 0))
    ok = bool((result or {}).get('ok'))
    should_remux = False
    if ok and output_path.exists():
        with _FLASHHEAD_SESSION_LOCK:
            session = _FLASHHEAD_SESSIONS.get(sid)
            chunk = (session or {}).get('chunks', {}).get(idx) if session else None
            should_remux = not bool((chunk or {}).get('mse_chunk_url'))
    mse_result: Dict[str, Any] = {}
    if should_remux:
        mse_result = _remux_mp4_for_mse(output_path)
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        if not session:
            return
        chunk = session.setdefault('chunks', {}).setdefault(idx, {'chunk_index': idx})
        chunk['mp4_save_status'] = 'done' if ok else 'error'
        chunk['mp4_save_result'] = dict(result or {})
        chunk['mp4_save_error'] = '' if ok else str((result or {}).get('error') or (result or {}).get('message') or 'mp4_save_failed')
        if ok:
            public_url = _flashhead_public_url(output_path)
            chunk['video_chunk_path'] = str(output_path)
            chunk['video_chunk_url'] = public_url
            chunk['video_url'] = public_url
            paths = session.setdefault('video_paths', [])
            if str(output_path) not in paths:
                paths.append(str(output_path))
            if mse_result:
                chunk['mse_save_result'] = dict(mse_result)
                if bool(mse_result.get('ok')):
                    chunk['mse_chunk_path'] = str(mse_result.get('path') or '')
                    chunk['mse_chunk_url'] = str(mse_result.get('url') or '')
                    chunk['mse_mime'] = str(mse_result.get('mime') or FLASHHEAD_MSE_MP4_MIME)
        session['updated_at'] = time.time()


def _submit_flashhead_mp4_save(
    session_id: str,
    chunk_index: int,
    generated_list: List[Any],
    output_path: Path,
    audio_path: Path,
    fps: int,
) -> Any:
    sid = _sanitize_output_token(session_id or '')
    idx = max(0, int(chunk_index or 0))

    def save_job() -> Dict[str, Any]:
        started_at = time.time()
        try:
            api = _flashhead_api()
            api['save_video'](generated_list, str(output_path), str(audio_path), fps=int(fps or 0))
            result: Dict[str, Any] = {
                'ok': True,
                'status': 'done',
                'output_path': str(output_path),
                'elapsed_sec': round(time.time() - started_at, 3),
            }
        except Exception as exc:
            logger.exception('FlashHead mp4 fallback save failed session=%s chunk=%s: %s', sid, idx, exc)
            result = {
                'ok': False,
                'status': 'error',
                'output_path': str(output_path),
                'error': str(exc),
                'elapsed_sec': round(time.time() - started_at, 3),
            }
        _mark_flashhead_mp4_save_result(sid, idx, output_path, result)
        return result

    future = _EXECUTOR.submit(save_job)
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        if session is not None:
            session.setdefault('save_futures', {})[idx] = future
            session['updated_at'] = time.time()
    return future


def _wait_flashhead_mp4_saves(session_id: str) -> Dict[int, Dict[str, Any]]:
    sid = _sanitize_output_token(session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        futures = dict((session or {}).get('save_futures') or {})
    results: Dict[int, Dict[str, Any]] = {}
    for raw_idx, future in sorted(futures.items()):
        idx = max(0, int(raw_idx or 0))
        with _FLASHHEAD_SESSION_LOCK:
            current = _FLASHHEAD_SESSIONS.get(sid)
            chunk = (current or {}).get('chunks', {}).get(idx) if current else None
            output_path = Path(str((chunk or {}).get('video_chunk_path') or ''))
        try:
            result = future.result(timeout=max(1, min(300, DIGITAL_HUMAN_TIMEOUT)))
            results[idx] = dict(result or {})
            if str(output_path):
                _mark_flashhead_mp4_save_result(sid, idx, output_path, dict(result or {'ok': True, 'status': 'done'}))
        except Exception as exc:
            result = {'ok': False, 'status': 'error', 'error': str(exc)}
            results[idx] = result
            if str(output_path):
                _mark_flashhead_mp4_save_result(sid, idx, output_path, result)
    return results


def _flashhead_avatar_image_path(image_path: str = '', avatar_id: str = '') -> Path:
    if image_path:
        return Path(image_path)
    avatar = _sanitize_output_token(avatar_id or '', '')
    if avatar:
        candidate = AVATAR_ASSET_DIR / avatar
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            preferred = [
                candidate / name
                for name in ('avatar.png', 'avatar.jpg', 'avatar.jpeg', 'image.png', 'image.jpg', 'source.png', 'source.jpg')
            ]
            for path in preferred:
                if path.exists():
                    return path
            for suffix in ('*.png', '*.jpg', '*.jpeg', '*.webp'):
                found = sorted(candidate.glob(suffix))
                if found:
                    return found[0]
    return FLASHHEAD_DEFAULT_IMAGE


def _flashhead_cuda_sync(torch_mod: Any) -> None:
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
    except Exception:
        pass


def _flashhead_restore_session_state(pipeline: Any, session: Dict[str, Any]) -> None:
    if session.get('original_color_reference') is not None:
        pipeline.original_color_reference = session['original_color_reference'].clone()
    if session.get('ref_img_latent') is not None:
        pipeline.ref_img_latent = session['ref_img_latent'].clone()
    if session.get('latent_motion_frames') is not None:
        pipeline.latent_motion_frames = session['latent_motion_frames'].clone()
    if session.get('generator_state') is not None and getattr(pipeline, 'generator', None) is not None:
        try:
            pipeline.generator.set_state(session['generator_state'].clone())
        except Exception:
            logger.debug('FlashHead generator state restore skipped', exc_info=True)


def _flashhead_capture_session_state(pipeline: Any, session: Dict[str, Any]) -> None:
    for attr in ('original_color_reference', 'ref_img_latent', 'latent_motion_frames'):
        value = getattr(pipeline, attr, None)
        if value is not None:
            try:
                session[attr] = value.detach().clone()
            except Exception:
                session[attr] = value.clone()
    if getattr(pipeline, 'generator', None) is not None:
        try:
            session['generator_state'] = pipeline.generator.get_state().clone()
        except Exception:
            logger.debug('FlashHead generator state capture skipped', exc_info=True)


def _write_flashhead_uploaded_audio(req: FlashHeadAudioChunkRequest) -> Path | None:
    if not req.audio_b64:
        return None
    suffix = Path(req.filename or 'chunk.wav').suffix or '.wav'
    session_dir = _flashhead_session_dir(req.session_id)
    path = session_dir / f'audio_chunk_{max(0, int(req.chunk_index)):04d}{suffix}'
    path.write_bytes(base64.b64decode(req.audio_b64))
    return path


def _concat_mp4_chunks(paths: List[Path], output_path: Path) -> Dict[str, Any]:
    list_path = output_path.with_suffix('.concat.txt')
    list_path.write_text(
        ''.join(f"file {shlex.quote(str(path))}\n" for path in paths),
        encoding='utf-8',
    )
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(list_path), '-c', 'copy', str(output_path), '-y']
    try:
        return _run_command(cmd, OUTPUT_DIR, DIGITAL_HUMAN_TIMEOUT)
    finally:
        try:
            list_path.unlink(missing_ok=True)
        except Exception:
            pass


def _avatar_id(raw: str = '') -> str:
    return _sanitize_output_token(raw or MUSETALK_DEFAULT_AVATAR_ID, MUSETALK_DEFAULT_AVATAR_ID)


def _avatar_mode(provider: str = '', mode: str = '') -> str:
    raw_mode = _normalize_digital_human_2d(mode or '', '')
    if raw_mode:
        return raw_mode
    mapping = {
        'flashhead': 'flashhead_2d',
        'flashhead_2d': 'flashhead_2d',
        'soulx_flashhead': 'flashhead_2d',
        '2d_clone': 'flashhead_2d',
        'musetalk': 'musetalk',
        'musetalk_v15': 'musetalk',
        'realtime_2d': 'musetalk',
    }
    return mapping.get(str(provider or '').strip().lower(), DIGITAL_HUMAN_DEFAULT_MODE)


def _avatar_config_image_path(value: Any) -> str:
    if not isinstance(value, dict):
        return ''
    raw = str(value.get('source_image_path') or '').strip()
    if not raw:
        return ''
    path = Path(raw)
    return str(path) if path.exists() else ''


def _stream_queue(session_id: str) -> "queue.Queue[Dict[str, Any]]":
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        q = _AVATAR_FRAME_QUEUES.get(sid)
        if q is None:
            q = queue.Queue(maxsize=300)
            _AVATAR_FRAME_QUEUES[sid] = q
        return q


def _push_stream_event(session_id: str, event: Dict[str, Any]) -> None:
    q = _stream_queue(session_id)
    payload = dict(event)
    payload.setdefault('session_id', session_id)
    try:
        q.put_nowait(payload)
    except queue.Full:
        try:
            q.get_nowait()
        except Exception:
            pass
        try:
            q.put_nowait(payload)
        except Exception:
            logger.warning('avatar stream queue full session=%s event=%s', session_id, payload.get('type'))


def _av_ws_config_message(session_id: str) -> Dict[str, Any]:
    return {
        'type': 'hello',
        'session_id': _sanitize_output_token(session_id or 'default'),
        'stream_mode': 'ws_av_clocked',
        'clock_mode': 'audio_master',
        'media_format': 'binary',
        'audio_codec': 'pcm_s16le',
        'video_codec': 'jpeg',
        'sample_rate': WEBRTC_AUDIO_SAMPLE_RATE,
        'channels': 1,
        'fps': 25,
    }


def _av_ws_session(session_id: str) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        session = _AV_WS_SESSIONS.get(sid)
        if session is None:
            session = {
                'session_id': sid,
                'queue': queue.Queue(maxsize=600),
                'sequence': 0,
                'audio_start_sample': 0,
                'next_video_frame_index': 0,
                'sample_rate': WEBRTC_AUDIO_SAMPLE_RATE,
                'channels': 1,
                'fps': 25,
                'last_flashhead_session_id': '',
                'last_turn_id': 0,
                'created_at': time.time(),
                'updated_at': time.time(),
            }
            _AV_WS_SESSIONS[sid] = session
        return session


def _drain_av_ws_queue(q: "queue.Queue[Any]") -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return
        except Exception:
            return


def _reset_av_ws_clock(session_id: str, *, flashhead_session_id: str = '', turn_id: int = 0) -> Dict[str, Any]:
    session = _av_ws_session(session_id)
    with _AVATAR_LOCK:
        q = session.get('queue')
        if isinstance(q, queue.Queue):
            _drain_av_ws_queue(q)
        session['sequence'] = 0
        session['audio_start_sample'] = 0
        session['next_video_frame_index'] = 0
        session['sample_rate'] = WEBRTC_AUDIO_SAMPLE_RATE
        session['channels'] = 1
        session['fps'] = 25
        session['last_flashhead_session_id'] = _sanitize_output_token(flashhead_session_id or '')
        session['last_turn_id'] = int(turn_id or 0)
        session['updated_at'] = time.time()
        return session


def _encode_av_ws_media_header(
    *,
    kind: str,
    sequence: int,
    pts_ms: int,
    sample_rate: int,
    channels: int,
    frame_index: int,
    payload_size: int,
) -> bytes:
    kind_code = _AV_WS_KIND_AUDIO if str(kind).strip().lower() == 'audio' else _AV_WS_KIND_VIDEO
    return _AV_WS_HEADER_STRUCT.pack(
        _AV_WS_HEADER_VERSION,
        kind_code,
        max(0, int(channels or 0)),
        max(0, int(sequence or 0)),
        max(0, int(pts_ms or 0)),
        max(0, int(sample_rate or 0)),
        max(0, int(frame_index or 0)),
        max(0, int(payload_size or 0)),
    )


def _decode_av_ws_media_header(data: bytes) -> Dict[str, int | str]:
    version, kind_code, channels, sequence, pts_ms, sample_rate, frame_index, payload_size = _AV_WS_HEADER_STRUCT.unpack(data)
    return {
        'version': int(version),
        'kind': 'audio' if int(kind_code) == _AV_WS_KIND_AUDIO else 'video',
        'channels': int(channels),
        'sequence': int(sequence),
        'pts_ms': int(pts_ms),
        'sample_rate': int(sample_rate),
        'frame_index': int(frame_index),
        'payload_size': int(payload_size),
    }


def _push_av_ws_control(session_id: str, event: Dict[str, Any]) -> None:
    session = _av_ws_session(session_id)
    _queue_put_drop_oldest(session['queue'], {'kind': 'control', 'data': dict(event)})
    session['updated_at'] = time.time()


def _push_av_ws_audio_chunk(session_id: str, pcm: bytes, sample_rate: int, channels: int = 1) -> None:
    if not pcm:
        return
    session = _av_ws_session(session_id)
    sequence = int(session.get('sequence') or 0)
    audio_start_sample = int(session.get('audio_start_sample') or 0)
    header = _encode_av_ws_media_header(
        kind='audio',
        sequence=sequence,
        pts_ms=round(audio_start_sample * 1000 / max(1, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))),
        sample_rate=int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
        channels=int(channels or 1),
        frame_index=0,
        payload_size=len(pcm),
    )
    _queue_put_drop_oldest(session['queue'], {'kind': 'media', 'data': header + pcm})
    session['sequence'] = sequence + 1
    session['audio_start_sample'] = audio_start_sample + (len(pcm) // 2 // max(1, int(channels or 1)))
    session['sample_rate'] = int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE)
    session['channels'] = int(channels or 1)
    session['updated_at'] = time.time()


def _push_av_ws_video_frame(session_id: str, frame_index: int, fps: int, jpeg: bytes) -> None:
    if not jpeg:
        return
    session = _av_ws_session(session_id)
    sequence = int(session.get('sequence') or 0)
    normalized_frame_index = max(0, int(frame_index or 0))
    header = _encode_av_ws_media_header(
        kind='video',
        sequence=sequence,
        pts_ms=round(normalized_frame_index * 1000 / max(1, int(fps or 25))),
        sample_rate=0,
        channels=0,
        frame_index=normalized_frame_index,
        payload_size=len(jpeg),
    )
    _queue_put_drop_oldest(session['queue'], {'kind': 'media', 'data': header + jpeg})
    session['sequence'] = sequence + 1
    session['next_video_frame_index'] = max(int(session.get('next_video_frame_index') or 0), normalized_frame_index + 1)
    session['fps'] = max(1, int(fps or 25))
    session['updated_at'] = time.time()


def _reserve_av_ws_video_frame_index(session_id: str, fallback_index: int) -> int:
    session = _av_ws_session(session_id)
    with _AVATAR_LOCK:
        next_index = int(session.get('next_video_frame_index') or 0)
        frame_index = max(next_index, max(0, int(fallback_index or 0)))
        session['next_video_frame_index'] = frame_index + 1
        session['updated_at'] = time.time()
        return frame_index


@app.post('/flashhead/av/audio_chunk')
async def flashhead_av_audio_chunk(req: FlashHeadAudioChunkRequest) -> Dict[str, Any]:
    if str(req.stream_mode or '').strip().lower() != 'ws_av_clocked':
        return {'ok': False, 'status': 'invalid_mode', 'message': 'stream_mode must be ws_av_clocked'}
    if not req.audio_b64:
        return {'ok': False, 'status': 'unavailable', 'message': 'audio_b64_required'}
    try:
        pcm = base64.b64decode(req.audio_b64)
    except Exception as exc:
        return {'ok': False, 'status': 'error', 'message': f'invalid_audio_b64: {exc}'}
    target_session = _sanitize_output_token(req.stream_session_id or req.session_id or 'default')
    _push_av_ws_audio_chunk(target_session, pcm, int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE), 1)
    return {
        'ok': True,
        'status': 'streaming',
        'session_id': _sanitize_output_token(req.session_id or ''),
        'stream_session_id': target_session,
        'stream_mode': 'ws_av_clocked',
        'clock_mode': 'audio_master',
        'sample_rate': int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
        'byte_length': len(pcm),
    }


def _queue_put_drop_oldest(q: "queue.Queue[Any]", item: Any) -> None:
    try:
        q.put_nowait(item)
        return
    except queue.Full:
        pass
    try:
        q.get_nowait()
    except Exception:
        pass
    try:
        q.put_nowait(item)
    except Exception:
        pass


def _flashhead_webrtc_ready() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'webrtc'


def _flashhead_webrtc_sync_ready() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'webrtc_sync'


def _webrtc_ice_servers() -> List[Dict[str, Any]]:
    servers = WEBRTC_ICE_SERVERS
    if not isinstance(servers, list):
        return []
    return [dict(item) for item in servers if isinstance(item, dict)]


def _audio_sample_range_for_frame(frame_index: int, sample_rate: int, fps: int) -> tuple[int, int]:
    safe_sr = max(1, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
    safe_fps = max(1, int(fps or 25))
    start = round(max(0, int(frame_index or 0)) * safe_sr / safe_fps)
    end = round((max(0, int(frame_index or 0)) + 1) * safe_sr / safe_fps)
    return start, max(start + 1, end)


def _webrtc_sync_session(session_id: str) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        session = _WEBRTC_SYNC_SESSIONS.get(sid)
        if session is None:
            session = {
                'session_id': sid,
                'pc': None,
                'media_queue': queue.Queue(maxsize=240),
                'media_lock': threading.Lock(),
                'current_item': None,
                'current_audio_used': False,
                'current_video_used': False,
                'last_video_frame': None,
                'next_frame_index': 0,
                'audio_sample_rate': WEBRTC_AUDIO_SAMPLE_RATE,
                'audio_samples_per_frame': round(WEBRTC_AUDIO_SAMPLE_RATE / 25),
                'video_clock_fps': 25,
                'connection_state': 'new',
                'created_at': time.time(),
                'updated_at': time.time(),
            }
            _WEBRTC_SYNC_SESSIONS[sid] = session
        return session


def _drain_queue(q: "queue.Queue[Any]") -> None:
    while True:
        try:
            q.get_nowait()
        except Exception:
            return


def _reset_webrtc_sync_media_clock(session: Dict[str, Any], fps: int = 25) -> None:
    lock = session.get('media_lock')
    if not hasattr(lock, 'acquire'):
        lock = threading.Lock()
        session['media_lock'] = lock
    with lock:
        q = session.get('media_queue')
        if isinstance(q, queue.Queue):
            _drain_queue(q)
        session['current_item'] = None
        session['current_audio_used'] = False
        session['current_video_used'] = False
        session['last_video_frame'] = None
        session['next_frame_index'] = 0
        session['audio_sample_rate'] = WEBRTC_AUDIO_SAMPLE_RATE
        session['audio_samples_per_frame'] = round(WEBRTC_AUDIO_SAMPLE_RATE / max(1, int(fps or 25)))
        session['video_clock_fps'] = max(1, int(fps or 25))
        session['updated_at'] = time.time()


def _webrtc_sync_idle_item(session: Dict[str, Any]) -> FrameAudioItem:
    import numpy as np

    fps = max(1, int(session.get('video_clock_fps') or 25))
    sample_rate = max(8000, int(session.get('audio_sample_rate') or WEBRTC_AUDIO_SAMPLE_RATE))
    start, end = _audio_sample_range_for_frame(0, sample_rate, fps)
    sample_count = max(1, end - start)
    frame = session.get('last_video_frame')
    if frame is None:
        frame = np.zeros((512, 512, 3), dtype=np.uint8)
    return FrameAudioItem(
        video_frame=frame,
        audio_segment=b'\x00' * sample_count * 2,
        sample_rate=sample_rate,
        fps=fps,
        frame_index=max(0, int(session.get('next_frame_index') or 0)),
    )


async def _webrtc_sync_acquire_item(session: Dict[str, Any], kind: str) -> FrameAudioItem:
    for _ in range(40):
        lock = session.get('media_lock')
        if not hasattr(lock, 'acquire'):
            lock = threading.Lock()
            session['media_lock'] = lock
        with lock:
            current = session.get('current_item')
            current_done = bool(session.get('current_audio_used') and session.get('current_video_used'))
            kind_used = bool(session.get('current_audio_used') if kind == 'audio' else session.get('current_video_used'))
            if current is None or current_done:
                try:
                    current = session['media_queue'].get_nowait()
                except Exception:
                    current = _webrtc_sync_idle_item(session)
                session['current_item'] = current
                session['current_audio_used'] = False
                session['current_video_used'] = False
                kind_used = False
            if not kind_used:
                if kind == 'audio':
                    session['current_audio_used'] = True
                else:
                    session['current_video_used'] = True
                    session['last_video_frame'] = current.video_frame
                session['audio_sample_rate'] = current.sample_rate
                session['audio_samples_per_frame'] = max(1, len(current.audio_segment) // 2)
                session['video_clock_fps'] = max(1, int(current.fps or 25))
                session['updated_at'] = time.time()
                return current
        await asyncio.sleep(0.002)
    return _webrtc_sync_idle_item(session)


def _push_webrtc_sync_frame_audio_items(
    session_id: str,
    req: FlashHeadAudioChunkRequest,
    video: Any,
    pcm: bytes,
    sample_rate: int,
    fps: int,
    start_frame_index: int,
) -> int:
    session = _webrtc_sync_session(session_id)
    emitted = 0
    safe_sr = max(1, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
    safe_fps = max(1, int(fps or 25))
    lock = session.get('media_lock')
    if not hasattr(lock, 'acquire'):
        lock = threading.Lock()
        session['media_lock'] = lock
    with lock:
        next_index = max(int(session.get('next_frame_index') or 0), int(start_frame_index or 0))
        session['audio_sample_rate'] = safe_sr
        session['audio_samples_per_frame'] = round(safe_sr / safe_fps)
        session['video_clock_fps'] = safe_fps
    for frame in _iter_flashhead_frame_arrays(video):
        local_frame_index = max(0, int(start_frame_index or 0)) + emitted
        audio_start, audio_end = _audio_sample_range_for_frame(local_frame_index, safe_sr, safe_fps)
        byte_start = audio_start * 2
        byte_end = audio_end * 2
        segment = bytes(pcm[byte_start:byte_end])
        expected_bytes = max(2, (audio_end - audio_start) * 2)
        if len(segment) < expected_bytes:
            segment += b'\x00' * (expected_bytes - len(segment))
        try:
            item = FrameAudioItem(
                video_frame=_raw_frame_array(frame),
                audio_segment=segment,
                sample_rate=safe_sr,
                fps=safe_fps,
                frame_index=next_index + emitted,
                speech_id=_sanitize_output_token(req.session_id or ''),
            )
            _queue_put_drop_oldest(session['media_queue'], item)
            with lock:
                session['next_frame_index'] = item.frame_index + 1
            emitted += 1
        except Exception as exc:
            _push_stream_event(
                session_id,
                {
                    'type': 'warning',
                    'mode': 'soulx_flashhead_2d',
                    'stream_mode': 'webrtc_sync',
                    'session_id': session_id,
                    'flashhead_session_id': _sanitize_output_token(req.session_id or ''),
                    'turn_id': int(req.turn_id or 0),
                    'chunk_index': int(req.chunk_index or 0),
                    'frame_index': next_index + emitted,
                    'message': f'FlashHead WebRTC sync frame/audio queue failed: {exc}',
                    'timestamp': time.time(),
                },
            )
    session['updated_at'] = time.time()
    return emitted


def _webrtc_session(session_id: str) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        session = _WEBRTC_SESSIONS.get(sid)
        if session is None:
            session = {
                'session_id': sid,
                'pc': None,
                'video_queue': queue.Queue(maxsize=180),
                'audio_queue': queue.Queue(maxsize=900),
                'media_lock': threading.Lock(),
                'video_frames': {},
                'last_video_frame': None,
                'last_video_frame_index': -1,
                'next_video_frame_index': 0,
                'audio_samples_sent': 0,
                'audio_sample_rate': WEBRTC_AUDIO_SAMPLE_RATE,
                'video_clock_fps': 25,
                'connection_state': 'new',
                'created_at': time.time(),
                'updated_at': time.time(),
            }
            _WEBRTC_SESSIONS[sid] = session
        return session


def _reset_webrtc_media_clock(session: Dict[str, Any], fps: int = 25) -> None:
    lock = session.get('media_lock')
    if not hasattr(lock, 'acquire'):
        lock = threading.Lock()
        session['media_lock'] = lock
    with lock:
        session['video_frames'] = {}
        session['last_video_frame'] = None
        session['last_video_frame_index'] = -1
        session['next_video_frame_index'] = 0
        session['audio_samples_sent'] = 0
        session['audio_sample_rate'] = WEBRTC_AUDIO_SAMPLE_RATE
        session['video_clock_fps'] = max(1, int(fps or 25))
    while True:
        try:
            session['audio_queue'].get_nowait()
        except Exception:
            break


def _webrtc_target_frame_index(session: Dict[str, Any], fps: int) -> int:
    sample_rate = max(1, int(session.get('audio_sample_rate') or WEBRTC_AUDIO_SAMPLE_RATE))
    samples_sent = max(0, int(session.get('audio_samples_sent') or 0))
    return max(0, int(round(samples_sent * max(1, int(fps or 25)) / sample_rate)))


def _select_webrtc_video_frame(session: Dict[str, Any], target_frame_index: int) -> Any:
    frames = session.setdefault('video_frames', {})
    if not frames:
        return session.get('last_video_frame')
    indexed_frames = {int(index): frame for index, frame in frames.items()}
    ready_indexes = [index for index in indexed_frames if index <= target_frame_index]
    if not ready_indexes:
        last_frame = session.get('last_video_frame')
        return last_frame if last_frame is not None else indexed_frames[min(indexed_frames)]
    selected_index = max(ready_indexes)
    frame = indexed_frames[selected_index]
    for index in list(frames.keys()):
        if int(index) <= selected_index:
            frames.pop(index, None)
    session['last_video_frame'] = frame
    session['last_video_frame_index'] = selected_index
    return frame


def _raw_frame_array(frame: Any) -> Any:
    import numpy as np

    array = frame.detach().cpu().numpy() if hasattr(frame, 'detach') else frame
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[0]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim != 3:
        raise ValueError(f'unsupported WebRTC frame shape: {array.shape}')
    if array.shape[-1] == 4:
        array = array[:, :, :3]
    if array.shape[-1] != 3:
        raise ValueError(f'unsupported WebRTC frame channels: {array.shape}')
    return array


def _create_webrtc_tracks(session: Dict[str, Any], fps: int = 25) -> tuple[Any, Any]:
    from aiortc import AudioStreamTrack, VideoStreamTrack  # type: ignore
    import av  # type: ignore
    import numpy as np

    class QueueVideoTrack(VideoStreamTrack):
        def __init__(self, media_session: Dict[str, Any], target_fps: int) -> None:
            super().__init__()
            self.media_session = media_session
            self.target_fps = max(1, int(target_fps or 25))
            self.pts_index = 0
            self.last_frame: Any = None

        async def recv(self) -> Any:
            await asyncio.sleep(1 / self.target_fps)
            lock = self.media_session.get('media_lock')
            if not hasattr(lock, 'acquire'):
                lock = threading.Lock()
                self.media_session['media_lock'] = lock
            with lock:
                target_index = _webrtc_target_frame_index(self.media_session, self.target_fps)
                selected = _select_webrtc_video_frame(self.media_session, target_index)
            if selected is not None:
                self.last_frame = selected
            if self.last_frame is None:
                self.last_frame = np.zeros((512, 512, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(_raw_frame_array(self.last_frame), format='rgb24')
            frame.pts = self.pts_index
            frame.time_base = Fraction(1, self.target_fps)
            self.pts_index += 1
            return frame

    class QueueAudioTrack(AudioStreamTrack):
        def __init__(self, media_session: Dict[str, Any], sample_rate: int) -> None:
            super().__init__()
            self.media_session = media_session
            self.audio_queue = media_session['audio_queue']
            self.sample_rate = max(8000, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
            self.pts_index = 0

        async def recv(self) -> Any:
            samples = max(160, int(self.sample_rate * 0.02))
            pcm = b'\x00' * samples * 2
            speech_samples = 0
            try:
                item = await asyncio.to_thread(self.audio_queue.get, True, 0.001)
                if isinstance(item, dict):
                    self.sample_rate = max(8000, int(item.get('sample_rate') or self.sample_rate))
                    pcm = bytes(item.get('pcm') or pcm)
                    samples = max(1, len(pcm) // 2)
                    speech_samples = samples
            except queue.Empty:
                pass
            frame = av.AudioFrame(format='s16', layout='mono', samples=samples)
            frame.planes[0].update(pcm)
            frame.sample_rate = self.sample_rate
            frame.pts = self.pts_index
            frame.time_base = Fraction(1, self.sample_rate)
            self.pts_index += samples
            lock = self.media_session.get('media_lock')
            if not hasattr(lock, 'acquire'):
                lock = threading.Lock()
                self.media_session['media_lock'] = lock
            with lock:
                self.media_session['audio_sample_rate'] = self.sample_rate
                if speech_samples > 0:
                    self.media_session['audio_samples_sent'] = int(self.media_session.get('audio_samples_sent') or 0) + speech_samples
            return frame

    session['video_clock_fps'] = max(1, int(fps or 25))
    return QueueVideoTrack(session, fps), QueueAudioTrack(session, WEBRTC_AUDIO_SAMPLE_RATE)


def _create_webrtc_sync_tracks(session: Dict[str, Any], fps: int = 25) -> tuple[Any, Any]:
    from aiortc import AudioStreamTrack, VideoStreamTrack  # type: ignore
    import av  # type: ignore

    class SyncVideoTrack(VideoStreamTrack):
        def __init__(self, media_session: Dict[str, Any], target_fps: int) -> None:
            super().__init__()
            self.media_session = media_session
            self.target_fps = max(1, int(target_fps or 25))
            self.pts_index = 0

        async def recv(self) -> Any:
            await asyncio.sleep(1 / self.target_fps)
            item = await _webrtc_sync_acquire_item(self.media_session, 'video')
            frame = av.VideoFrame.from_ndarray(_raw_frame_array(item.video_frame), format='rgb24')
            frame.pts = self.pts_index
            frame.time_base = Fraction(1, max(1, int(item.fps or self.target_fps)))
            self.pts_index += 1
            return frame

    class SyncAudioTrack(AudioStreamTrack):
        def __init__(self, media_session: Dict[str, Any], sample_rate: int) -> None:
            super().__init__()
            self.media_session = media_session
            self.sample_rate = max(8000, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
            self.pts_index = 0

        async def recv(self) -> Any:
            item = await _webrtc_sync_acquire_item(self.media_session, 'audio')
            self.sample_rate = max(8000, int(item.sample_rate or self.sample_rate))
            samples = max(1, len(item.audio_segment) // 2)
            frame = av.AudioFrame(format='s16', layout='mono', samples=samples)
            frame.planes[0].update(item.audio_segment)
            frame.sample_rate = self.sample_rate
            frame.pts = self.pts_index
            frame.time_base = Fraction(1, self.sample_rate)
            self.pts_index += samples
            await asyncio.sleep(samples / self.sample_rate)
            return frame

    session['video_clock_fps'] = max(1, int(fps or 25))
    return SyncVideoTrack(session, fps), SyncAudioTrack(session, WEBRTC_AUDIO_SAMPLE_RATE)


def _push_webrtc_video_frames(session_id: str, req: FlashHeadAudioChunkRequest, video: Any, fps: int, start_frame_index: int) -> int:
    session = _webrtc_session(session_id)
    emitted = 0
    lock = session.get('media_lock')
    if not hasattr(lock, 'acquire'):
        lock = threading.Lock()
        session['media_lock'] = lock
    with lock:
        next_index = max(int(session.get('next_video_frame_index') or 0), int(start_frame_index or 0))
        session['video_clock_fps'] = max(1, int(fps or 25))
    for frame in _iter_flashhead_frame_arrays(video):
        try:
            frame_array = _raw_frame_array(frame)
            with lock:
                frame_index = next_index + emitted
                session.setdefault('video_frames', {})[frame_index] = frame_array
                session['next_video_frame_index'] = frame_index + 1
                max_frames = max(30, int(fps or 25) * 6)
                frames = session.setdefault('video_frames', {})
                while len(frames) > max_frames:
                    frames.pop(min(frames), None)
            emitted += 1
        except Exception as exc:
            _push_stream_event(
                session_id,
                {
                    'type': 'warning',
                    'mode': 'soulx_flashhead_2d',
                    'stream_mode': 'webrtc',
                    'session_id': session_id,
                    'flashhead_session_id': _sanitize_output_token(req.session_id or ''),
                    'turn_id': int(req.turn_id or 0),
                    'chunk_index': int(req.chunk_index or 0),
                    'frame_index': next_index + emitted,
                    'message': f'FlashHead WebRTC frame queue failed: {exc}',
                    'timestamp': time.time(),
                },
            )
    session['updated_at'] = time.time()
    return emitted


def _iter_pcm_chunks(pcm: bytes, sample_rate: int, chunk_ms: int = 20) -> List[bytes]:
    chunk_size = max(2, int(sample_rate * 2 * chunk_ms / 1000))
    chunk_size -= chunk_size % 2
    return [pcm[idx:idx + chunk_size] for idx in range(0, len(pcm), chunk_size) if pcm[idx:idx + chunk_size]]


def _load_audio_pcm16(path: Path, target_sample_rate: int) -> tuple[bytes, int]:
    try:
        with wave.open(str(path), 'rb') as wav:
            sample_rate = int(wav.getframerate() or target_sample_rate)
            sample_width = int(wav.getsampwidth() or 2)
            channels = int(wav.getnchannels() or 1)
            pcm = wav.readframes(wav.getnframes())
        if channels > 1:
            pcm = audioop.tomono(pcm, sample_width, 1.0 / channels, 1.0 / channels)
        if sample_width != 2:
            pcm = audioop.lin2lin(pcm, sample_width, 2)
        if sample_rate != target_sample_rate:
            pcm, _ = audioop.ratecv(pcm, 2, 1, sample_rate, target_sample_rate, None)
            sample_rate = target_sample_rate
        return pcm, sample_rate
    except Exception:
        import librosa  # type: ignore
        import numpy as np

        speech, sample_rate = librosa.load(str(path), sr=target_sample_rate, mono=True)
        pcm = (np.clip(speech, -1.0, 1.0) * 32767).astype('<i2').tobytes()
        return pcm, int(sample_rate or target_sample_rate)


def _push_webrtc_audio_file(session_id: str, path: Path, sample_rate: int = WEBRTC_AUDIO_SAMPLE_RATE) -> int:
    sid = _sanitize_output_token(session_id or 'default')
    session = _webrtc_session(sid)
    pcm, sr = _load_audio_pcm16(path, max(8000, int(sample_rate or WEBRTC_AUDIO_SAMPLE_RATE)))
    emitted = 0
    for chunk in _iter_pcm_chunks(pcm, sr):
        _queue_put_drop_oldest(session['audio_queue'], {'pcm': chunk, 'sample_rate': sr})
        emitted += 1
    session['updated_at'] = time.time()
    return emitted


async def _close_webrtc_session(session_id: str) -> None:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        session = _WEBRTC_SESSIONS.get(sid)
        sync_session = _WEBRTC_SYNC_SESSIONS.get(sid)
    pc = (session or {}).get('pc') if session else None
    if pc is not None:
        try:
            await pc.close()
        except Exception:
            pass
    sync_pc = (sync_session or {}).get('pc') if sync_session else None
    if sync_pc is not None:
        try:
            await sync_pc.close()
        except Exception:
            pass


async def _handle_webrtc_offer_message(session_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    try:
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription  # type: ignore
    except Exception as exc:
        return {'type': 'webrtc_error', 'session_id': sid, 'message': f'aiortc unavailable: {exc}'}

    offer = payload.get('offer') if isinstance(payload.get('offer'), dict) else payload
    sdp = str(offer.get('sdp') or '')
    sdp_type = str(offer.get('sdp_type') or offer.get('offer_type') or offer.get('type') or 'offer')
    if not sdp:
        return {'type': 'webrtc_error', 'session_id': sid, 'message': 'missing offer sdp'}

    ice_servers = []
    for item in _webrtc_ice_servers():
        urls = item.get('urls')
        if not urls:
            continue
        ice_servers.append(
            RTCIceServer(
                urls=urls,
                username=item.get('username'),
                credential=item.get('credential'),
            )
        )
    sync_mode = _flashhead_webrtc_sync_ready() or str(payload.get('stream_mode') or '').strip().lower() == 'webrtc_sync'
    session = _webrtc_sync_session(sid) if sync_mode else _webrtc_session(sid)
    old_pc = session.get('pc')
    if old_pc is not None:
        try:
            await old_pc.close()
        except Exception:
            pass
    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))
    if sync_mode:
        _reset_webrtc_sync_media_clock(session)
        video_track, audio_track = _create_webrtc_sync_tracks(session)
        stream_mode = 'webrtc_sync'
        clock_mode = 'frame_audio_sync'
    else:
        _reset_webrtc_media_clock(session)
        video_track, audio_track = _create_webrtc_tracks(session)
        stream_mode = 'webrtc'
        clock_mode = 'audio_master'
    pc.addTrack(video_track)
    pc.addTrack(audio_track)
    session['pc'] = pc
    session['connection_state'] = 'connecting'
    session['updated_at'] = time.time()

    @pc.on('connectionstatechange')
    async def on_connectionstatechange() -> None:
        session['connection_state'] = pc.connectionState
        session['updated_at'] = time.time()
        if pc.connectionState == 'connected':
            _push_stream_event(sid, {'type': 'webrtc_ready', 'session_id': sid, 'stream_mode': stream_mode, 'clock_mode': clock_mode, 'timestamp': time.time()})
        if pc.connectionState in {'failed', 'closed', 'disconnected'}:
            _push_stream_event(
                sid,
                {
                    'type': 'webrtc_error',
                    'session_id': sid,
                    'stream_mode': stream_mode,
                    'clock_mode': clock_mode,
                    'fallback_stream_mode': 'flashhead_frames',
                    'message': f'WebRTC connection state: {pc.connectionState}',
                    'timestamp': time.time(),
                },
            )

    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return {
        'type': 'webrtc_answer',
        'session_id': sid,
        'stream_mode': stream_mode,
        'clock_mode': clock_mode,
        'fallback_stream_mode': 'flashhead_frames',
        'sdp': pc.localDescription.sdp,
        'sdp_type': pc.localDescription.type,
    }


async def _handle_webrtc_ice_message(session_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        session = _WEBRTC_SYNC_SESSIONS.get(sid) if _flashhead_webrtc_sync_ready() else _WEBRTC_SESSIONS.get(sid)
        if session is None:
            session = _WEBRTC_SESSIONS.get(sid) or _WEBRTC_SYNC_SESSIONS.get(sid)
    pc = (session or {}).get('pc') if session else None
    if pc is None:
        return {'type': 'webrtc_error', 'session_id': sid, 'message': 'peer connection not ready'}
    candidate = payload.get('candidate')
    try:
        if candidate is None:
            await pc.addIceCandidate(None)
        else:
            from aiortc.sdp import candidate_from_sdp  # type: ignore

            if isinstance(candidate, dict):
                candidate_sdp = str(candidate.get('candidate') or '')
                if candidate_sdp.startswith('candidate:'):
                    candidate_sdp = candidate_sdp[len('candidate:'):]
                ice = candidate_from_sdp(candidate_sdp)
                ice.sdpMid = candidate.get('sdpMid')
                ice.sdpMLineIndex = candidate.get('sdpMLineIndex')
                await pc.addIceCandidate(ice)
            else:
                candidate_sdp = str(candidate or '')
                if candidate_sdp.startswith('candidate:'):
                    candidate_sdp = candidate_sdp[len('candidate:'):]
                await pc.addIceCandidate(candidate_from_sdp(candidate_sdp))
    except Exception as exc:
        return {'type': 'webrtc_error', 'session_id': sid, 'message': f'ICE candidate failed: {exc}'}
    return {'type': 'webrtc_ice', 'session_id': sid, 'status': 'ok'}


async def _handle_webrtc_signal(session_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    msg_type = str(payload.get('type') or '')
    if msg_type == 'webrtc_offer':
        return await _handle_webrtc_offer_message(session_id, payload)
    if msg_type == 'webrtc_ice':
        return await _handle_webrtc_ice_message(session_id, payload)
    return {'type': 'webrtc_error', 'session_id': _sanitize_output_token(session_id or 'default'), 'message': f'unsupported signal: {msg_type}'}


def _encode_flashhead_frame_jpeg(frame: Any) -> bytes:
    import cv2  # type: ignore
    import numpy as np

    array = frame.detach().cpu().numpy() if hasattr(frame, 'detach') else frame
    array = np.asarray(array)
    if array.ndim == 4:
        array = array[0]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim != 3 or array.shape[-1] not in {3, 4}:
        raise ValueError(f'unsupported FlashHead frame shape: {array.shape}')
    bgr = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR if array.shape[-1] == 4 else cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError('cv2.imencode returned false')
    return encoded.tobytes()


def _iter_flashhead_frame_arrays(video: Any) -> List[Any]:
    array = video.detach().cpu().numpy() if hasattr(video, 'detach') else video.cpu().numpy() if hasattr(video, 'cpu') else video
    return [frame for frame in array]


def _split_flashhead_frames(frames: Any, emit_frame_count: int) -> List[Any]:
    count = max(1, min(24, int(emit_frame_count or 1)))
    total = int(getattr(frames, 'shape', [0])[0] or 0)
    if total <= 0:
        return [frames]
    return [frames[start : start + count] for start in range(0, total, count)]


def _flashhead_stream_item_frames(item: Any) -> Any:
    if item is None:
        return None
    if isinstance(item, dict):
        for key in ('frames', 'video', 'frame_block'):
            if key in item:
                value = item.get(key)
                if value is not None:
                    return value
        return None
    frames = getattr(item, 'frames', None)
    if frames is not None:
        return frames
    video = getattr(item, 'video', None)
    if video is not None:
        return video
    return item


def _flashhead_frames_count(frames: Any) -> int:
    if frames is None:
        return 0
    shape = getattr(frames, 'shape', None)
    if shape:
        return int(shape[0] or 0)
    try:
        return len(frames)
    except Exception:
        return 0


def _flashhead_frames_for_save(frames: Any) -> Any:
    return frames.cpu() if hasattr(frames, 'cpu') else frames


def _flashhead_stream_items(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, dict) or hasattr(value, 'frames') or hasattr(value, 'video') or hasattr(value, 'shape'):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _push_flashhead_frames(
    session_id: str,
    req: FlashHeadAudioChunkRequest,
    video: Any,
    fps: int,
    start_frame_index: int,
    stream_session_id: str = '',
) -> int:
    flashhead_session_id = _sanitize_output_token(session_id or '')
    target_session_id = _sanitize_output_token(stream_session_id or req.stream_session_id or session_id or '')
    emitted = 0
    for offset, frame in enumerate(_iter_flashhead_frame_arrays(video)):
        fallback_frame_index = start_frame_index + offset
        if str(req.stream_mode or '').strip().lower() == 'ws_av_clocked':
            frame_index = _reserve_av_ws_video_frame_index(target_session_id, fallback_frame_index)
        else:
            frame_index = fallback_frame_index
        try:
            jpeg = _encode_flashhead_frame_jpeg(frame)
        except Exception as exc:
            _push_stream_event(
                target_session_id,
                {
                    'type': 'warning',
                    'mode': 'soulx_flashhead_2d',
                    'stream_mode': 'flashhead_frames',
                    'session_id': target_session_id,
                    'flashhead_session_id': flashhead_session_id,
                    'turn_id': int(req.turn_id or 0),
                    'chunk_index': int(req.chunk_index or 0),
                    'frame_index': frame_index,
                    'message': f'FlashHead frame encode failed: {exc}',
                    'timestamp': time.time(),
                },
            )
            continue
        _push_stream_event(
            target_session_id,
            {
                'type': 'frame',
                'mode': 'soulx_flashhead_2d',
                'stream_mode': 'flashhead_frames',
                'session_id': target_session_id,
                'flashhead_session_id': flashhead_session_id,
                'turn_id': int(req.turn_id or 0),
                'segment_index': int(req.chunk_index or 0),
                'chunk_index': int(req.chunk_index or 0),
                'frame_index': frame_index,
                'fps': int(fps or 0),
                'mime': 'image/jpeg',
                'data': base64.b64encode(jpeg).decode('ascii'),
                'timestamp': time.time(),
            },
        )
        if str(req.stream_mode or '').strip().lower() == 'ws_av_clocked':
            _push_av_ws_video_frame(target_session_id, frame_index, int(fps or 0), jpeg)
        emitted += 1
    return emitted


def _avatar_record(session_id: str, avatar_id: str = '') -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    aid = _avatar_id(avatar_id)
    with _AVATAR_LOCK:
        record = dict(_AVATAR_SESSIONS.get(sid) or {})
        if not record:
            record = {
                'session_id': sid,
                'avatar_id': aid,
                'backend': DIGITAL_HUMAN_BACKEND,
                'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
                'created_at': time.time(),
                'prepared': False,
            }
        record['avatar_id'] = aid or record.get('avatar_id') or MUSETALK_DEFAULT_AVATAR_ID
        _AVATAR_SESSIONS[sid] = record
        return dict(record)


def _set_avatar_record(session_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or 'default')
    with _AVATAR_LOCK:
        record = dict(_AVATAR_SESSIONS.get(sid) or {'session_id': sid})
        record.update(updates)
        record['updated_at'] = time.time()
        _AVATAR_SESSIONS[sid] = record
        return dict(record)


def _avatar_stream_url(session_id: str) -> str:
    return f'/ws/avatar/{_sanitize_output_token(session_id or "default")}'


def _avatar_output_dir(session_id: str, task_id: str) -> Path:
    path = OUTPUT_DIR / 'musetalk_streams' / _sanitize_output_token(session_id or 'default') / task_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _frame_patterns() -> List[str]:
    return [item.strip() for item in MUSETALK_FRAME_GLOB.split(',') if item.strip()] or ['*.jpg', '*.png']


def _read_frame_payload(path: Path, frame_index: int, session_id: str, task_id: str) -> Dict[str, Any]:
    mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return {
        'type': 'frame',
        'session_id': session_id,
        'task_id': task_id,
        'frame_index': frame_index,
        'mime': mime,
        'data': data,
        'timestamp': time.time(),
    }


def _stream_frames_from_dir(session_id: str, task_id: str, frame_dir: Path, stop_event: threading.Event) -> None:
    seen: set[Path] = set()
    frame_index = 0
    idle_started = time.time()
    while not stop_event.is_set():
        files: List[Path] = []
        for pattern in _frame_patterns():
            files.extend(frame_dir.rglob(pattern))
        files = sorted(set(files), key=lambda p: (p.stat().st_mtime_ns if p.exists() else 0, str(p)))
        emitted = False
        for path in files:
            if path in seen or not path.is_file():
                continue
            try:
                payload = _read_frame_payload(path, frame_index, session_id, task_id)
            except Exception as exc:
                logger.warning('failed to read musetalk frame %s: %s', path, exc)
                seen.add(path)
                continue
            _push_stream_event(session_id, payload)
            seen.add(path)
            frame_index += 1
            emitted = True
        if emitted:
            idle_started = time.time()
        elif time.time() - idle_started > DIGITAL_HUMAN_STREAM_IDLE_TIMEOUT:
            _push_stream_event(session_id, {'type': 'warning', 'task_id': task_id, 'message': 'MuseTalk frame directory has no new frames.'})
            idle_started = time.time()
        time.sleep(DIGITAL_HUMAN_FRAME_POLL_MS / 1000.0)


def _format_musetalk_command(template: str, *, audio_path: Path, avatar_id: str, session_id: str, result_dir: Path) -> List[str]:
    replacements = {
        'audio_path': str(audio_path),
        'avatar_id': avatar_id,
        'session_id': session_id,
        'result_dir': str(result_dir),
        'musetalk_root': str(MUSETALK_ROOT),
        'musetalk_model_dir': str(MUSETALK_MODEL_DIR),
        'musetalk_v15_model_dir': str(MUSETALK_V15_MODEL_DIR),
        'avatar_asset_dir': str(AVATAR_ASSET_DIR),
        'fps': str(MUSETALK_FPS),
    }
    return shlex.split(template.format(**replacements))


def _musetalk_source_path(req: AvatarSpeakRequest) -> Path:
    for raw in (req.video_path, req.image_path, str(MUSETALK_DEFAULT_VIDEO) if MUSETALK_DEFAULT_VIDEO else '', str(MUSETALK_DEFAULT_IMAGE)):
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.exists():
            return candidate
    return MUSETALK_DEFAULT_IMAGE


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def _clamp_int(value: float, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(round(value))))


def _largest_face_bbox(image: Any) -> Optional[tuple[int, int, int, int]]:
    try:
        import cv2  # type: ignore
    except Exception as exc:
        logger.warning('MuseTalk source crop skipped: cv2 unavailable: %s', exc)
        return None
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        cascade_path = str(Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml')
        detector = cv2.CascadeClassifier(cascade_path)
        if detector.empty():
            logger.warning('MuseTalk source crop: OpenCV face cascade missing: %s', cascade_path)
            return None
        h, w = gray.shape[:2]
        scale = min(1.0, 960.0 / max(w, h))
        detect_gray = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
        faces = detector.detectMultiScale(
            detect_gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(max(24, int(80 * scale)), max(24, int(80 * scale))),
        )
        if len(faces) == 0:
            return None
        x, y, fw, fh = max(faces, key=lambda item: int(item[2]) * int(item[3]))
        if scale < 1.0:
            inv = 1.0 / scale
            return (
                _clamp_int(x * inv, 0, w - 1),
                _clamp_int(y * inv, 0, h - 1),
                _clamp_int(fw * inv, 1, w),
                _clamp_int(fh * inv, 1, h),
            )
        return int(x), int(y), int(fw), int(fh)
    except Exception as exc:
        logger.warning('MuseTalk source crop face detection failed: %s', exc)
        return None


def _musetalk_crop_bounds(width: int, height: int, face: Optional[tuple[int, int, int, int]]) -> tuple[int, int, int]:
    if face:
        x, y, fw, fh = face
        face_size = max(fw, fh)
        side = min(width, height, max(int(face_size * MUSETALK_FACE_CROP_SCALE), int(face_size + 80)))
        cx = x + fw / 2.0
        cy = y + fh / 2.0 + fh * MUSETALK_FACE_CROP_Y_OFFSET
    else:
        side = min(width, height)
        cx = width / 2.0
        cy = side / 2.0 if height > width else height / 2.0
    left = _clamp_int(cx - side / 2.0, 0, max(0, width - side))
    top = _clamp_int(cy - side / 2.0, 0, max(0, height - side))
    return left, top, side


def _prepare_musetalk_source_path(source_path: Path, result_dir: Path) -> tuple[Path, Dict[str, Any]]:
    if not MUSETALK_PREPROCESS_SOURCE or not _is_image_path(source_path):
        return source_path, {'preprocessed': False, 'reason': 'disabled_or_not_image'}
    try:
        import cv2  # type: ignore
    except Exception as exc:
        logger.warning('MuseTalk source preprocessing skipped: cv2 unavailable: %s', exc)
        return source_path, {'preprocessed': False, 'reason': f'cv2_unavailable: {exc}'}
    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image is None:
        return source_path, {'preprocessed': False, 'reason': 'source_read_failed'}
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return source_path, {'preprocessed': False, 'reason': 'invalid_source_size'}

    face = _largest_face_bbox(image)
    left, top, side = _musetalk_crop_bounds(width, height, face)
    crop = image[top : top + side, left : left + side]
    if crop.size == 0:
        return source_path, {'preprocessed': False, 'reason': 'empty_crop'}
    target_size = min(MUSETALK_SOURCE_SIZE, side)
    if crop.shape[0] != target_size or crop.shape[1] != target_size:
        crop = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)

    stat = source_path.stat()
    digest_src = f'{source_path}:{stat.st_mtime_ns}:{stat.st_size}:{left}:{top}:{side}:{target_size}'
    digest = hashlib.sha1(digest_src.encode('utf-8')).hexdigest()[:12]
    crop_dir = OUTPUT_DIR / 'musetalk_sources'
    crop_dir.mkdir(parents=True, exist_ok=True)
    output_path = crop_dir / f'{_sanitize_output_token(source_path.stem, "source")}_crop{target_size}_{digest}.jpg'
    ok = cv2.imwrite(str(output_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return source_path, {'preprocessed': False, 'reason': 'crop_write_failed'}
    meta = {
        'preprocessed': True,
        'source_path': str(source_path),
        'crop_path': str(output_path),
        'source_width': width,
        'source_height': height,
        'crop_left': left,
        'crop_top': top,
        'crop_size': side,
        'output_size': target_size,
        'face_bbox': list(face) if face else [],
    }
    logger.info('MuseTalk source preprocessed: %s', meta)
    return output_path, meta


def _write_musetalk_config(req: AvatarSpeakRequest, audio_path: Path, result_dir: Path, source_path: Path) -> tuple[Path, str]:
    task_name = _sanitize_output_token(f'{req.session_id or "default"}_{uuid.uuid4().hex[:8]}', 'task')
    output_name = f'{task_name}.mp4'
    config_path = result_dir / f'{task_name}.yaml'
    # MuseTalk's config is tiny and predictable; write it directly to avoid a
    # runtime dependency on PyYAML in the service process.
    config_path.write_text(
        '\n'.join(
            [
                'task_0:',
                f'  video_path: "{source_path}"',
                f'  audio_path: "{audio_path}"',
                f'  result_name: "{output_name}"',
                '',
            ]
        ),
        encoding='utf-8',
    )
    return config_path, output_name


def _musetalk_public_video_url(path: Path) -> str:
    try:
        relative = path.relative_to(OUTPUT_DIR)
    except ValueError:
        public_video = OUTPUT_DIR / path.name
        try:
            public_video.write_bytes(path.read_bytes())
            relative = public_video.relative_to(OUTPUT_DIR)
        except Exception:
            return ''
    return f'/outputs/{relative.as_posix()}'


def _measure_musetalk_video_motion(video_path: Path) -> Dict[str, Any]:
    if not MUSETALK_QUALITY_CHECK:
        return {'checked': False, 'reason': 'disabled'}
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:
        return {'checked': False, 'reason': f'cv2_or_numpy_unavailable: {exc}'}
    cap = cv2.VideoCapture(str(video_path))
    ok, prev = cap.read()
    if not ok or prev is None:
        cap.release()
        return {'checked': True, 'ok': False, 'reason': 'video_open_failed'}
    height, width = prev.shape[:2]
    x1, x2 = int(width * 0.30), int(width * 0.70)
    y1, y2 = int(height * 0.56), int(height * 0.86)
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    mouth_diffs: List[float] = []
    full_diffs: List[float] = []
    frames = 1
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mouth_diffs.append(float(np.mean(cv2.absdiff(prev_gray[y1:y2, x1:x2], gray[y1:y2, x1:x2]))))
        full_diffs.append(float(np.mean(cv2.absdiff(prev_gray, gray))))
        prev_gray = gray
        frames += 1
    cap.release()
    mouth_mean = float(np.mean(mouth_diffs)) if mouth_diffs else 0.0
    full_mean = float(np.mean(full_diffs)) if full_diffs else 0.0
    motion_ratio = mouth_mean / max(full_mean, 1e-6)
    ok_motion = bool(mouth_mean >= MUSETALK_MOUTH_MOTION_MIN_DIFF and motion_ratio >= 0.8)
    return {
        'checked': True,
        'ok': ok_motion,
        'width': width,
        'height': height,
        'frames': frames,
        'roi': {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2},
        'mouth_mean_absdiff': round(mouth_mean, 4),
        'mouth_p95_absdiff': round(float(np.percentile(mouth_diffs, 95)) if mouth_diffs else 0.0, 4),
        'full_mean_absdiff': round(full_mean, 4),
        'motion_ratio': round(motion_ratio, 4),
        'min_mouth_mean_absdiff': MUSETALK_MOUTH_MOTION_MIN_DIFF,
    }


def _run_musetalk_official_inference(task_id: str, req: AvatarSpeakRequest, audio_path: Path, result_dir: Path) -> Dict[str, Any]:
    source_path = _musetalk_source_path(req)
    if not source_path.exists():
        raise RuntimeError(f'MuseTalk source image/video not found: {source_path}')
    if not _musetalk_official_ready():
        aux = _musetalk_aux_status()
        raise RuntimeError(
            'MuseTalk official inference is not ready. '
            f'repo={_musetalk_repo_ready()} v15={_musetalk_v15_ready()} missing_aux={aux.get("missing")}'
        )

    prepared_source_path, source_meta = _prepare_musetalk_source_path(source_path, result_dir)
    config_path, output_name = _write_musetalk_config(req, audio_path, result_dir, prepared_source_path)
    cmd = [
        sys.executable,
        '-m',
        'scripts.inference',
        '--inference_config',
        str(config_path),
        '--result_dir',
        str(result_dir),
        '--unet_model_path',
        str(MUSETALK_V15_MODEL_DIR / 'unet.pth'),
        '--unet_config',
        str(MUSETALK_V15_MODEL_DIR / 'musetalk.json'),
        '--whisper_dir',
        str(MUSETALK_WHISPER_DIR),
        '--vae_type',
        str(MUSETALK_VAE_DIR),
        '--version',
        'v15',
        '--fps',
        str(MUSETALK_FPS),
        '--batch_size',
        str(MUSETALK_BATCH_SIZE),
        '--extra_margin',
        str(MUSETALK_EXTRA_MARGIN),
        '--parsing_mode',
        MUSETALK_PARSING_MODE,
        '--left_cheek_width',
        str(MUSETALK_LEFT_CHEEK_WIDTH),
        '--right_cheek_width',
        str(MUSETALK_RIGHT_CHEEK_WIDTH),
        '--output_vid_name',
        output_name,
    ]
    if MUSETALK_USE_FLOAT16 and _gpu_ready():
        cmd.append('--use_float16')
    if MUSETALK_USE_SAVED_COORD:
        cmd.append('--use_saved_coord')
    if MUSETALK_SAVE_COORD:
        cmd.append('--saved_coord')

    env_overrides = {'CUDA_VISIBLE_DEVICES': MUSETALK_CUDA_VISIBLE_DEVICES} if MUSETALK_CUDA_VISIBLE_DEVICES else None
    result = _run_command(cmd, MUSETALK_ROOT, _timeout(req.timeout_sec), env_overrides=env_overrides)
    expected = result_dir / 'v15' / output_name
    videos = [expected] if expected.exists() else []
    videos.extend(path for path in sorted(result_dir.rglob('*.mp4'), key=lambda p: p.stat().st_mtime_ns if p.exists() else 0) if path not in videos)
    if result['returncode'] != 0 or not videos:
        result['expected_output'] = str(expected)
        raise RuntimeError(f'MuseTalk official inference failed or produced no video: {result}')
    output_path = videos[-1]
    mouth_motion_quality = _measure_musetalk_video_motion(output_path)
    result.update(
        {
            'engine': 'official_musetalk_v15_inference',
            'source_path': str(source_path),
            'prepared_source_path': str(prepared_source_path),
            'source_preprocess': source_meta,
            'audio_path': str(audio_path),
            'output_path': str(output_path),
            'video_url': _musetalk_public_video_url(output_path),
            'mouth_motion_quality': mouth_motion_quality,
        }
    )
    return result


def _iter_builtin_2d_levels(audio_path: Path, fps: int) -> tuple[float, List[float]]:
    """Return duration and normalized mouth levels for a local wav file.

    The fallback is intentionally lightweight: it does not replace MuseTalk, but
    it gives the frontend a real-time 2D avatar signal whenever model assets are
    not mounted yet.
    """
    fps = max(8, min(30, int(fps or DIGITAL_HUMAN_BUILTIN_2D_FPS)))
    try:
        with wave.open(str(audio_path), 'rb') as src:
            framerate = max(1, int(src.getframerate()))
            sampwidth = max(1, int(src.getsampwidth()))
            total_frames = max(1, int(src.getnframes()))
            duration = min(max(total_frames / framerate, 0.8), float(os.getenv('DIGITAL_HUMAN_BUILTIN_2D_MAX_SEC', '30')))
            frames_per_step = max(1, int(framerate / fps))
            levels: List[float] = []
            max_rms = float((1 << (8 * sampwidth - 1)) - 1) if sampwidth <= 4 else 32767.0
            steps = max(1, int(duration * fps))
            for _ in range(steps):
                frames = src.readframes(frames_per_step)
                if not frames:
                    levels.append(0.0)
                    continue
                rms = audioop.rms(frames, sampwidth)
                level = min(1.0, max(0.0, rms / max(1.0, max_rms) * 8.0))
                levels.append(level)
            return duration, levels
    except Exception as exc:
        logger.warning('builtin 2D audio envelope fallback session audio=%s err=%s', audio_path, exc)
        duration = 2.0
        levels = [
            max(0.0, min(1.0, 0.35 + 0.28 * math.sin(i * 0.85) + 0.18 * math.sin(i * 1.7)))
            for i in range(int(duration * fps))
        ]
        return duration, levels


def _run_builtin_2d_stream_task(task_id: str, req: AvatarSpeakRequest, audio_path: Path) -> None:
    session_id = _sanitize_output_token(req.session_id or 'default')
    avatar_id = _avatar_id(req.avatar_id)
    turn_id = max(0, int(req.turn_id or 0))
    segment_index = int(req.segment_index if req.segment_index is not None else -1)
    fps = DIGITAL_HUMAN_BUILTIN_2D_FPS
    duration, levels = _iter_builtin_2d_levels(audio_path, fps)
    _push_stream_event(
        session_id,
        {
            'type': 'start',
            'task_id': task_id,
            'avatar_id': avatar_id,
            'turn_id': turn_id,
            'segment_index': segment_index,
            'mode': 'builtin_2d',
            'stream_mode': 'websocket',
            'message': '内置 2D 数字人实时驱动已启动。',
            'duration_sec': round(duration, 3),
            'fps': fps,
        },
    )
    started = time.time()
    for frame_index, level in enumerate(levels):
        target_time = started + frame_index / fps
        delay = target_time - time.time()
        if delay > 0:
            time.sleep(delay)
        blink = frame_index % (fps * 4) in {0, 1}
        bob = math.sin(frame_index / max(1, fps) * math.pi * 2.0)
        _push_stream_event(
            session_id,
            {
                'type': 'avatar_state',
                'task_id': task_id,
                'avatar_id': avatar_id,
                'turn_id': turn_id,
                'segment_index': segment_index,
                'mode': 'builtin_2d',
                'frame_index': frame_index,
                'mouth_level': round(float(level), 4),
                'head_y': round(-0.8 - float(level) * 2.1 + bob * 0.45, 3),
                'head_rotate': round(math.sin(frame_index / max(1, fps) * math.pi) * float(level) * 2.0, 3),
                'eye_blink': bool(blink),
                'speaking': bool(level > 0.025),
                'timestamp': time.time(),
            },
        )
    _push_stream_event(
        session_id,
        {
            'type': 'done',
            'task_id': task_id,
            'avatar_id': avatar_id,
            'turn_id': turn_id,
            'segment_index': segment_index,
            'mode': 'builtin_2d',
            'message': '内置 2D 数字人片段播放完成。',
            'duration_sec': round(duration, 3),
            'frames': len(levels),
        },
    )


def _run_musetalk_stream_task(task_id: str, req: AvatarSpeakRequest, audio_path: Path) -> None:
    session_id = _sanitize_output_token(req.session_id or 'default')
    avatar_id = _avatar_id(req.avatar_id)
    turn_id = max(0, int(req.turn_id or 0))
    segment_index = int(req.segment_index if req.segment_index is not None else -1)
    result_dir = _avatar_output_dir(session_id, task_id)
    stop_event = threading.Event()
    frame_thread: threading.Thread | None = None
    _patch_task(task_id, status='running', started_at=time.time(), message='MuseTalk 任务运行中。')
    _push_stream_event(
        session_id,
        {
            'type': 'start',
            'task_id': task_id,
            'avatar_id': avatar_id,
            'turn_id': turn_id,
            'segment_index': segment_index,
            'mode': 'musetalk',
            'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
        },
    )
    try:
        if not _musetalk_repo_ready():
            raise RuntimeError(f'MuseTalk repo not found: {MUSETALK_ROOT}')
        if not _musetalk_v15_ready():
            raise RuntimeError(f'MuseTalk 1.5 weights not found: {MUSETALK_V15_MODEL_DIR}')

        frame_thread = threading.Thread(
            target=_stream_frames_from_dir,
            args=(session_id, task_id, result_dir, stop_event),
            name=f'musetalk-frame-stream-{session_id}-{task_id}',
            daemon=True,
        )
        frame_thread.start()
        if MUSETALK_COMMAND_TEMPLATE:
            cmd = _format_musetalk_command(
                MUSETALK_COMMAND_TEMPLATE,
                audio_path=audio_path,
                avatar_id=avatar_id,
                session_id=session_id,
                result_dir=result_dir,
            )
            result = _run_command(cmd, MUSETALK_ROOT, _timeout(req.timeout_sec))
            if result['returncode'] != 0:
                raise RuntimeError(f'MuseTalk realtime command failed: {result}')
            videos = sorted(result_dir.rglob('*.mp4'), key=lambda p: p.stat().st_mtime_ns if p.exists() else 0)
            video_url = _musetalk_public_video_url(videos[-1]) if videos else ''
        else:
            aux = _musetalk_aux_status()
            if not aux.get('ready'):
                if DIGITAL_HUMAN_BUILTIN_2D_FALLBACK:
                    _push_stream_event(
                        session_id,
                        {
                            'type': 'backend_fallback',
                            'task_id': task_id,
                            'turn_id': turn_id,
                            'segment_index': segment_index,
                            'mode': 'builtin_2d',
                            'message': 'MuseTalk 辅助权重未齐，已切换到内置实时 2D 数字人。',
                            'missing': aux.get('missing', []),
                        },
                    )
                    _run_builtin_2d_stream_task(task_id, req, audio_path)
                    return
                raise RuntimeError(f'MuseTalk auxiliary weights are missing: {aux.get("missing")}')
            result = _run_musetalk_official_inference(task_id, req, audio_path, result_dir)
            video_url = str(result.get('video_url') or '')
        _patch_task(
            task_id,
            status='success',
            finished_at=time.time(),
            message='MuseTalk 1.5 task completed.',
            video_url=video_url,
            result={
                'status': 'success',
                'mode': 'musetalk_v15',
                'video_url': video_url,
                'task_id': task_id,
                'turn_id': turn_id,
                'segment_index': segment_index,
                'details': result,
            },
        )
        _push_stream_event(
            session_id,
            {
                'type': 'done',
                'task_id': task_id,
                'turn_id': turn_id,
                'segment_index': segment_index,
                'message': 'MuseTalk 1.5 task completed.',
                'mode': 'musetalk_v15',
                'video_url': video_url,
                'details': result,
            },
        )
    except Exception as exc:
        logger.exception('MuseTalk realtime task failed task_id=%s session=%s: %s', task_id, session_id, exc)
        _patch_task(
            task_id,
            status='failed',
            finished_at=time.time(),
            message=str(exc),
            result={'status': 'error', 'message': str(exc), 'mode': 'musetalk'},
        )
        _push_stream_event(session_id, {'type': 'error', 'task_id': task_id, 'turn_id': turn_id, 'segment_index': segment_index, 'message': str(exc)})
    finally:
        stop_event.set()
        if frame_thread is not None:
            frame_thread.join(timeout=1.0)


def _run_flashhead_inprocess(audio_path: Path, image_path: Path, output_path: Path, model_type: str) -> Dict[str, Any]:
    import librosa
    import numpy as np
    import torch

    started_at = time.time()
    api = _flashhead_api()

    with _FLASHHEAD_RUN_LOCK:
        pipeline_record = _get_flashhead_pipeline(model_type, image_path)
        pipeline = pipeline_record['pipeline']
        infer_params = dict(pipeline_record['infer_params'])

        sample_rate = int(infer_params['sample_rate'])
        tgt_fps = int(infer_params['tgt_fps'])
        cached_audio_duration = int(infer_params['cached_audio_duration'])
        frame_num = int(infer_params['frame_num'])
        motion_frames_num = int(infer_params['motion_frames_num'])
        slice_len = frame_num - motion_frames_num

        speech, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        speech_slice_len = slice_len * sample_rate // tgt_fps
        generated_list = []
        chunk_timings: List[Dict[str, Any]] = []

        if FLASHHEAD_AUDIO_ENCODE_MODE == 'once':
            speech_frame_num = frame_num * sample_rate // tgt_fps
            remainder = (len(speech) - speech_frame_num) % speech_slice_len
            if remainder > 0:
                speech = np.concatenate([speech, np.zeros(speech_slice_len - remainder, dtype=speech.dtype)])
            audio_embedding_all = api['get_audio_embedding'](pipeline, speech)
            chunk_count = max(0, (audio_embedding_all.shape[1] - frame_num) // slice_len)
            audio_chunks = [
                audio_embedding_all[:, i * slice_len: i * slice_len + frame_num].contiguous()
                for i in range(chunk_count)
            ]
            for chunk_idx, audio_embedding in enumerate(audio_chunks):
                torch.cuda.synchronize()
                chunk_started_at = time.time()
                video = api['run_pipeline'](pipeline, audio_embedding)
                if chunk_idx != 0:
                    video = video[motion_frames_num:]
                torch.cuda.synchronize()
                generated_list.append(video.cpu())
                chunk_timings.append({'chunk': chunk_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
        else:
            cached_audio_length_sum = sample_rate * cached_audio_duration
            audio_end_idx = cached_audio_duration * tgt_fps
            audio_start_idx = audio_end_idx - frame_num
            audio_dq = deque([0.0] * cached_audio_length_sum, maxlen=cached_audio_length_sum)

            remainder = len(speech) % speech_slice_len
            if remainder > 0:
                speech = np.concatenate([speech, np.zeros(speech_slice_len - remainder, dtype=speech.dtype)])
            speech_chunks = speech.reshape(-1, speech_slice_len)

            for chunk_idx, speech_chunk in enumerate(speech_chunks):
                torch.cuda.synchronize()
                chunk_started_at = time.time()
                audio_dq.extend(speech_chunk.tolist())
                audio_array = np.array(audio_dq)
                audio_embedding = api['get_audio_embedding'](pipeline, audio_array, audio_start_idx, audio_end_idx)
                video = api['run_pipeline'](pipeline, audio_embedding)
                video = video[motion_frames_num:]
                torch.cuda.synchronize()
                generated_list.append(video.cpu())
                chunk_timings.append({'chunk': chunk_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})

        if not generated_list:
            raise RuntimeError('FlashHead did not generate any video chunks.')

        api['save_video'](generated_list, str(output_path), str(audio_path), fps=tgt_fps)

    return {
        'returncode': 0,
        'elapsed_sec': round(time.time() - started_at, 3),
        'engine': 'inprocess_cached_pipeline',
        'pipeline_cache_hit': bool(pipeline_record.get('cache_hit')),
        'pipeline_load_elapsed_sec': pipeline_record.get('load_elapsed_sec', 0),
        'audio_duration_sec': round(len(speech) / sample_rate, 3),
        'chunk_timings': chunk_timings,
        'output_path': str(output_path),
    }


def _flashhead_session_snapshot(session_id: str) -> Dict[str, Any] | None:
    sid = _sanitize_output_token(session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        if not session:
            return None
        chunks = [dict(item) for _, item in sorted((session.get('chunks') or {}).items())]
        return {
            'session_id': sid,
            'avatar_id': session.get('avatar_id') or '',
            'image_path': session.get('image_path') or '',
            'model_type': session.get('model_type') or '',
            'status': session.get('status') or 'active',
            'created_at': session.get('created_at'),
            'updated_at': session.get('updated_at'),
            'chunk_count': len(chunks),
            'chunks': chunks,
            'final_video_url': session.get('final_video_url') or '',
            'cache': {
                'audio_dq': True,
                'latent_motion_frames': session.get('latent_motion_frames') is not None,
                'generator_state': session.get('generator_state') is not None,
                'source': 'SoulX-FlashHead gradio_app_streaming.py',
            },
        }


def _start_flashhead_current_session(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
    mode = 'soulx_flashhead_2d'
    if not DIGITAL_HUMAN_ENABLED:
        return {'ok': False, 'status': 'disabled', 'message': _disabled_response(mode).message}
    entry = FLASHHEAD_ROOT / 'generate_video.py'
    if not entry.exists():
        return {'ok': False, 'status': 'unavailable', 'message': 'SoulX-FlashHead 代码入口不存在。'}
    if not _flashhead_ckpt_ready() or not _wav2vec_ready():
        return {'ok': False, 'status': 'unavailable', 'message': 'SoulX-FlashHead 权重或 wav2vec2 目录未挂载。'}
    if not _gpu_ready():
        return {'ok': False, 'status': 'unavailable', 'message': 'SoulX-FlashHead 需要可用 NVIDIA GPU/CUDA，当前容器内 torch.cuda 不可用。'}

    session_id = _sanitize_output_token(req.session_id or uuid.uuid4().hex)
    image_path = _flashhead_avatar_image_path(req.image_path, req.avatar_id)
    if not image_path.exists():
        return {'ok': False, 'status': 'unavailable', 'message': 'SoulX-FlashHead 需要可访问的参考图片。', 'image_path': str(image_path)}

    model_type = req.model_type or FLASHHEAD_MODEL_TYPE
    import numpy as np

    started_at = time.time()
    with _FLASHHEAD_RUN_LOCK:
        api = _flashhead_api()
        pipeline_record = _get_flashhead_pipeline(model_type, image_path)
        pipeline = pipeline_record['pipeline']
        original_cwd = os.getcwd()
        try:
            os.chdir(str(FLASHHEAD_ROOT))
            api['get_base_data'](
                pipeline,
                cond_image_path_or_dir=str(image_path),
                base_seed=int(req.base_seed or 42),
                use_face_crop=bool(req.use_face_crop),
            )
            infer_params = api['get_infer_params']()
        finally:
            os.chdir(original_cwd)

        sample_rate = int(infer_params['sample_rate'])
        tgt_fps = int(infer_params['tgt_fps'])
        cached_audio_duration = int(infer_params['cached_audio_duration'])
        frame_num = int(infer_params['frame_num'])
        motion_frames_num = int(infer_params['motion_frames_num'])
        slice_len = frame_num - motion_frames_num
        cached_audio_length_sum = sample_rate * cached_audio_duration
        session: Dict[str, Any] = {
            'session_id': session_id,
            'avatar_id': _sanitize_output_token(req.avatar_id or '', ''),
            'image_path': str(image_path),
            'model_type': model_type,
            'pipeline_key': _flashhead_pipeline_key(model_type, image_path),
            'pipeline': pipeline,
            'infer_params': infer_params,
            'sample_rate': sample_rate,
            'tgt_fps': tgt_fps,
            'frame_num': frame_num,
            'motion_frames_num': motion_frames_num,
            'slice_len': slice_len,
            'speech_slice_len': slice_len * sample_rate // tgt_fps,
            'cached_audio_length_sum': cached_audio_length_sum,
            'audio_start_idx': cached_audio_duration * tgt_fps - frame_num,
            'audio_end_idx': cached_audio_duration * tgt_fps,
            'audio_dq': deque([0.0] * cached_audio_length_sum, maxlen=cached_audio_length_sum),
            'chunks': {},
            'audio_paths': [],
            'video_paths': [],
            'created_at': time.time(),
            'updated_at': time.time(),
            'status': 'active',
            'engine': 'current',
            'pipeline_cache_hit': bool(pipeline_record.get('cache_hit')),
            'pipeline_load_elapsed_sec': pipeline_record.get('load_elapsed_sec', 0),
        }
        _flashhead_capture_session_state(pipeline, session)

    _flashhead_session_dir(session_id)
    with _FLASHHEAD_SESSION_LOCK:
        _FLASHHEAD_SESSIONS[session_id] = session
    return {
        'ok': True,
        'status': 'success',
        'message': 'FlashHead session initialized with streaming audio and motion cache.',
        'mode': mode,
        'engine': 'current',
        'session_id': session_id,
        'image_path': str(image_path),
        'model_type': model_type,
        'sample_rate': int(session['sample_rate']),
        'tgt_fps': int(session['tgt_fps']),
        'elapsed_sec': round(time.time() - started_at, 3),
        'pipeline_cache_hit': bool(session.get('pipeline_cache_hit')),
        'pipeline_load_elapsed_sec': session.get('pipeline_load_elapsed_sec', 0),
        'cache': {'audio_dq': True, 'latent_motion_frames': True, 'generator_state': session.get('generator_state') is not None},
        'numpy_version': getattr(np, '__version__', ''),
    }


def _start_flashhead_lite_session(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
    mode = 'soulx_flashhead_2d'
    if not DIGITAL_HUMAN_ENABLED:
        return {'ok': False, 'status': 'disabled', 'message': _disabled_response(mode).message}
    if not _flashhead_lite_api_ready():
        raise RuntimeError('lite_streaming_unready')
    if not _gpu_ready():
        raise RuntimeError('SoulX-FlashHead Lite needs CUDA GPU.')
    session_id = _sanitize_output_token(req.session_id or uuid.uuid4().hex)
    image_path = _flashhead_avatar_image_path(req.image_path, req.avatar_id)
    if not image_path.exists():
        raise RuntimeError(f'SoulX-FlashHead Lite reference image not found: {image_path}')

    import numpy as np

    started_at = time.time()
    with _FLASHHEAD_RUN_LOCK:
        inferencer = _get_flashhead_lite_inferencer(image_path, base_seed=req.base_seed, use_face_crop=req.use_face_crop)
        sample_rate = int(inferencer.sample_rate)
        tgt_fps = int(inferencer.tgt_fps)
        frame_num = int(inferencer.frame_num)
        motion_frames_num = int(inferencer.motion_frames_num)
        native_frame_count = int(getattr(inferencer, 'native_frame_count', frame_num - motion_frames_num))
        cached_audio_duration = int(inferencer.cached_audio_duration)
        cached_audio_length_sum = sample_rate * cached_audio_duration
        streaming_session = None
        if hasattr(inferencer, 'create_session'):
            try:
                streaming_session = inferencer.create_session(emit_frame_count=FLASHHEAD_EMIT_FRAME_COUNT)
            except Exception:
                logger.debug('FlashHead Lite continuous streaming session init skipped', exc_info=True)
        session: Dict[str, Any] = {
            'session_id': session_id,
            'avatar_id': _sanitize_output_token(req.avatar_id or '', ''),
            'image_path': str(image_path),
            'model_type': 'lite',
            'engine': 'lite_streaming',
            'inferencer': inferencer,
            'streaming_session': streaming_session,
            'base_seed': int(req.base_seed or 42),
            'use_face_crop': bool(req.use_face_crop),
            'sample_rate': sample_rate,
            'tgt_fps': tgt_fps,
            'frame_num': frame_num,
            'motion_frames_num': motion_frames_num,
            'slice_len': native_frame_count,
            'speech_slice_len': native_frame_count * sample_rate // tgt_fps,
            'cached_audio_length_sum': cached_audio_length_sum,
            'audio_start_idx': cached_audio_duration * tgt_fps - frame_num,
            'audio_end_idx': cached_audio_duration * tgt_fps,
            'audio_dq': deque([0.0] * cached_audio_length_sum, maxlen=cached_audio_length_sum),
            'chunks': {},
            'audio_paths': [],
            'video_paths': [],
            'created_at': time.time(),
            'updated_at': time.time(),
            'status': 'active',
            'emit_frame_count': FLASHHEAD_EMIT_FRAME_COUNT,
            'first_frame_ms': None,
            'fallback_reason': '',
        }
        _flashhead_capture_session_state(inferencer.pipeline, session)

    _flashhead_session_dir(session_id)
    with _FLASHHEAD_SESSION_LOCK:
        _FLASHHEAD_SESSIONS[session_id] = session
    return {
        'ok': True,
        'status': 'success',
        'message': 'FlashHead Lite streaming session initialized.',
        'mode': mode,
        'engine': 'lite_streaming',
        'session_id': session_id,
        'image_path': str(image_path),
        'model_type': 'lite',
        'sample_rate': int(session['sample_rate']),
        'tgt_fps': int(session['tgt_fps']),
        'emit_frame_count': FLASHHEAD_EMIT_FRAME_COUNT,
        'elapsed_sec': round(time.time() - started_at, 3),
        'cache': {'audio_dq': True, 'latent_motion_frames': True, 'generator_state': session.get('generator_state') is not None},
        'numpy_version': getattr(np, '__version__', ''),
    }


def _mark_flashhead_fallback(result: Dict[str, Any], reason: str) -> Dict[str, Any]:
    payload = dict(result or {})
    payload['engine'] = 'current_fallback'
    payload['fallback_reason'] = str(reason or 'lite_streaming_failed')
    return payload


def _start_flashhead_session(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
    if not FLASHHEAD_LITE_STREAMING_ENABLED:
        return _start_flashhead_current_session(req)
    if not _flashhead_lite_api_ready():
        if FLASHHEAD_LITE_FALLBACK_TO_CURRENT:
            return _mark_flashhead_fallback(_start_flashhead_current_session(req), 'lite_streaming_unready')
        return {'ok': False, 'status': 'unavailable', 'message': 'FlashHead Lite streaming is not ready.', 'engine': 'lite_streaming'}
    try:
        return _start_flashhead_lite_session(req)
    except Exception as exc:
        logger.exception('FlashHead Lite session start failed: %s', exc)
        if FLASHHEAD_LITE_FALLBACK_TO_CURRENT:
            return _mark_flashhead_fallback(_start_flashhead_current_session(req), str(exc))
        return {'ok': False, 'status': 'error', 'message': str(exc), 'engine': 'lite_streaming'}


def _ensure_flashhead_lite_session_image(inferencer: Any, session: Dict[str, Any]) -> None:
    image_path = str(session.get('image_path') or '').strip()
    if not image_path:
        return
    current_image = str(getattr(inferencer, 'person_png', '') or '').strip()
    if current_image == image_path:
        return
    replace = getattr(inferencer, 'replace_person_image', None)
    if not callable(replace):
        return
    replace(
        image_path,
        base_seed=int(session.get('base_seed') or 42),
        use_face_crop=bool(session.get('use_face_crop')),
    )


def _run_flashhead_current_session_chunk(req: FlashHeadAudioChunkRequest, audio_path: Path, save_mp4: bool = True) -> Dict[str, Any]:
    import librosa
    import numpy as np
    import torch

    session_id = _sanitize_output_token(req.session_id or '')
    chunk_index = max(0, int(req.chunk_index or 0))
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(session_id)
    if not session:
        return {'ok': False, 'status': 'not_found', 'message': 'FlashHead session 不存在或已结束。', 'session_id': session_id}
    if str(session.get('status') or '') != 'active':
        return {'ok': False, 'status': 'finished', 'message': 'FlashHead session 已结束。', 'session_id': session_id}
    if not audio_path.exists():
        return {'ok': False, 'status': 'unavailable', 'message': 'audio_chunk_path 不存在。', 'audio_path': str(audio_path)}

    session_dir = _flashhead_session_dir(session_id)
    output_path = session_dir / f'chunk_{chunk_index:04d}.mp4'
    stream_session_id = _sanitize_output_token(req.stream_session_id or req.session_id or '')
    stream_mode = (req.stream_mode or '').strip().lower()
    webrtc_primary = bool(stream_mode == 'webrtc')
    webrtc_sync_primary = bool(stream_mode == 'webrtc_sync')
    rtc_primary = bool(webrtc_primary or webrtc_sync_primary)
    started_at = time.time()
    generated_list = []
    internal_timings: List[Dict[str, Any]] = []
    emitted_frame_count = 0
    emitted_webrtc_frame_count = 0
    playback_pcm = b''
    playback_sample_rate = int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE)
    if webrtc_sync_primary:
        playback_pcm, playback_sample_rate = _load_audio_pcm16(audio_path, playback_sample_rate)

    with _FLASHHEAD_RUN_LOCK:
        api = _flashhead_api()
        pipeline = session['pipeline']
        _flashhead_restore_session_state(pipeline, session)

        sample_rate = int(session['sample_rate'])
        tgt_fps = int(session['tgt_fps'])
        speech_slice_len = int(session['speech_slice_len'])
        motion_frames_num = int(session['motion_frames_num'])
        speech, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        remainder = len(speech) % speech_slice_len
        if remainder > 0:
            speech = np.concatenate([speech, np.zeros(speech_slice_len - remainder, dtype=speech.dtype)])
        speech_chunks = speech.reshape(-1, speech_slice_len)
        if len(speech_chunks) == 0:
            return {'ok': False, 'status': 'error', 'message': 'Audio chunk too short: no FlashHead slices generated.'}

        audio_dq = session['audio_dq']
        for inner_idx, speech_chunk in enumerate(speech_chunks):
            audio_dq.extend(speech_chunk.tolist())
            audio_array = np.array(audio_dq)
            audio_embedding = api['get_audio_embedding'](
                pipeline,
                audio_array,
                int(session['audio_start_idx']),
                int(session['audio_end_idx']),
            )
            _flashhead_cuda_sync(torch)
            chunk_started_at = time.time()
            video = api['run_pipeline'](pipeline, audio_embedding)
            video = video[motion_frames_num:]
            _flashhead_cuda_sync(torch)
            if webrtc_sync_primary:
                emitted_webrtc_frame_count += _push_webrtc_sync_frame_audio_items(
                    stream_session_id,
                    req,
                    video,
                    playback_pcm,
                    playback_sample_rate,
                    int(session['tgt_fps']),
                    emitted_webrtc_frame_count,
                )
            elif webrtc_primary:
                emitted_webrtc_frame_count += _push_webrtc_video_frames(
                    stream_session_id,
                    req,
                    video,
                    int(session['tgt_fps']),
                    emitted_webrtc_frame_count,
                )
            elif _flashhead_frame_stream_ready():
                emitted_frame_count += _push_flashhead_frames(
                    session_id,
                    req,
                    video,
                    int(session['tgt_fps']),
                    emitted_frame_count,
                    stream_session_id,
                )
            if save_mp4:
                generated_list.append(video.cpu())
            internal_timings.append({'inner_chunk': inner_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
        _flashhead_capture_session_state(pipeline, session)

    public_url = ''
    if save_mp4:
        api['save_video'](generated_list, str(output_path), str(audio_path), fps=int(session['tgt_fps']))
        public_url = _flashhead_public_url(output_path)
    if webrtc_primary:
        try:
            _push_webrtc_audio_file(stream_session_id, audio_path, int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
        except Exception as exc:
            _push_stream_event(
                stream_session_id,
                {
                    'type': 'webrtc_error',
                    'mode': 'soulx_flashhead_2d',
                    'stream_mode': 'webrtc',
                    'clock_mode': 'audio_master',
                    'fallback_stream_mode': 'flashhead_frames',
                    'session_id': stream_session_id,
                    'flashhead_session_id': session_id,
                    'turn_id': int(req.turn_id or 0),
                    'chunk_index': chunk_index,
                    'message': f'FlashHead WebRTC audio queue failed: {exc}',
                    'timestamp': time.time(),
                },
            )
    chunk_record = {
        'chunk_index': chunk_index,
        'text': req.text,
        'turn_id': int(req.turn_id or 0),
        'audio_path': str(audio_path),
        'video_chunk_path': str(output_path) if save_mp4 else '',
        'video_chunk_url': public_url,
        'video_url': public_url,
        'elapsed_sec': round(time.time() - started_at, 3),
        'internal_chunk_count': len(internal_timings),
        'internal_timings': internal_timings,
        'frame_stream_primary': bool(_flashhead_frame_stream_ready() and not rtc_primary),
        'webrtc_primary': rtc_primary,
        'frame_count': emitted_webrtc_frame_count if rtc_primary else emitted_frame_count,
        'audio_sample_rate': playback_sample_rate if webrtc_sync_primary else int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
        'audio_samples_per_frame': round(playback_sample_rate / max(1, int(session['tgt_fps']))) if webrtc_sync_primary else 0,
        'created_at': time.time(),
        'cache': {'audio_dq': True, 'latent_motion_frames': True},
    }
    with _FLASHHEAD_SESSION_LOCK:
        current = _FLASHHEAD_SESSIONS.get(session_id)
        if current is not None:
            current.setdefault('chunks', {})[chunk_index] = chunk_record
            current.setdefault('audio_paths', []).append(str(audio_path))
            if save_mp4:
                current.setdefault('video_paths', []).append(str(output_path))
            current['updated_at'] = time.time()
    if save_mp4:
        _mark_flashhead_mp4_save_result(
            session_id,
            chunk_index,
            output_path,
            {'ok': True, 'status': 'done', 'output_path': str(output_path), 'elapsed_sec': round(time.time() - started_at, 3)},
        )
        with _FLASHHEAD_SESSION_LOCK:
            current = _FLASHHEAD_SESSIONS.get(session_id)
            if current is not None:
                chunk_record = dict(current.get('chunks', {}).get(chunk_index) or chunk_record)
    if rtc_primary and not save_mp4:
        result_stream_mode = 'webrtc_sync' if webrtc_sync_primary else 'webrtc'
        result_clock_mode = 'frame_audio_sync' if webrtc_sync_primary else 'audio_master'
        return {
            'ok': True,
            'status': 'streaming',
            'message': 'FlashHead chunk forwarded to WebRTC sync media tracks.' if webrtc_sync_primary else 'FlashHead chunk forwarded to WebRTC media tracks.',
            'mode': 'soulx_flashhead_2d',
            'engine': 'current',
            'session_id': session_id,
            'stream_session_id': stream_session_id,
            'chunk_index': chunk_index,
            'stream_mode': result_stream_mode,
            'clock_mode': result_clock_mode,
            'fallback_stream_mode': 'flashhead_frames',
            'webrtc_primary': True,
            'frame_stream_primary': False,
            'frame_count': emitted_webrtc_frame_count,
            'audio_sample_rate': playback_sample_rate if webrtc_sync_primary else int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
            'audio_samples_per_frame': round(playback_sample_rate / max(1, int(session['tgt_fps']))) if webrtc_sync_primary else 0,
            'details': chunk_record,
        }
    return {
        'ok': True,
        'status': 'success',
        'message': 'FlashHead video chunk generated.',
        'mode': 'soulx_flashhead_2d',
        'engine': 'current',
        'session_id': session_id,
        'chunk_index': chunk_index,
        'video_chunk_path': str(output_path),
        'video_chunk_url': public_url,
        'video_url': public_url,
        'mse_chunk_url': str(chunk_record.get('mse_chunk_url') or ''),
        'mse_mime': str(chunk_record.get('mse_mime') or ''),
        'stream_mode': 'flashhead_frames' if _flashhead_frame_stream_ready() else '',
        'frame_stream_primary': bool(_flashhead_frame_stream_ready() and not rtc_primary),
        'webrtc_primary': rtc_primary,
        'mp4_fallback': bool(_flashhead_frame_stream_ready() or rtc_primary),
        'details': chunk_record,
    }


def _fallback_flashhead_session_to_current(session_id: str, reason: str) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        old = dict(_FLASHHEAD_SESSIONS.get(sid) or {})
    image_path = str(old.get('image_path') or '')
    avatar_id = str(old.get('avatar_id') or '')
    start = _start_flashhead_current_session(
        FlashHeadSessionStartRequest(
            session_id=sid,
            avatar_id=avatar_id,
            image_path=image_path,
            model_type=str(old.get('model_type') or FLASHHEAD_MODEL_TYPE),
        )
    )
    with _FLASHHEAD_SESSION_LOCK:
        current = _FLASHHEAD_SESSIONS.get(sid)
        if current is not None:
            current['engine'] = 'current'
            current['fallback_reason'] = str(reason or 'lite_streaming_failed')
    return start


def _run_flashhead_lite_session_chunk(req: FlashHeadAudioChunkRequest, audio_path: Path, save_mp4: bool = True) -> Dict[str, Any]:
    import librosa
    import numpy as np

    session_id = _sanitize_output_token(req.session_id or '')
    chunk_index = max(0, int(req.chunk_index or 0))
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(session_id)
    if not session:
        return {'ok': False, 'status': 'not_found', 'message': 'FlashHead session 不存在或已结束。', 'session_id': session_id}
    if str(session.get('status') or '') != 'active':
        return {'ok': False, 'status': 'finished', 'message': 'FlashHead session 已结束。', 'session_id': session_id}
    if not audio_path.exists():
        return {'ok': False, 'status': 'unavailable', 'message': 'audio_chunk_path 不存在。', 'audio_path': str(audio_path)}

    session_dir = _flashhead_session_dir(session_id)
    output_path = session_dir / f'chunk_{chunk_index:04d}.mp4'
    stream_session_id = _sanitize_output_token(req.stream_session_id or req.session_id or '')
    stream_mode = (req.stream_mode or '').strip().lower()
    webrtc_primary = bool(stream_mode == 'webrtc')
    webrtc_sync_primary = bool(stream_mode == 'webrtc_sync')
    rtc_primary = bool(webrtc_primary or webrtc_sync_primary)
    started_at = time.time()
    first_frame_deadline = started_at + FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS / 1000.0
    generated_list = []
    internal_timings: List[Dict[str, Any]] = []
    emitted_frame_count = 0
    emitted_webrtc_frame_count = 0
    first_frame_ms: float | None = None
    playback_pcm = b''
    playback_sample_rate = int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE)
    if webrtc_sync_primary:
        playback_pcm, playback_sample_rate = _load_audio_pcm16(audio_path, playback_sample_rate)

    with _FLASHHEAD_RUN_LOCK:
        inferencer = session.get('inferencer')
        if inferencer is None:
            image_path = Path(str(session.get('image_path') or FLASHHEAD_DEFAULT_IMAGE))
            inferencer = _get_flashhead_lite_inferencer(image_path)
            session['inferencer'] = inferencer
        _ensure_flashhead_lite_session_image(inferencer, session)
        pipeline = inferencer.pipeline
        streaming_session = session.get('streaming_session')
        if streaming_session is None and hasattr(inferencer, 'create_session'):
            streaming_session = inferencer.create_session(emit_frame_count=FLASHHEAD_EMIT_FRAME_COUNT)
            session['streaming_session'] = streaming_session

        if streaming_session is not None and hasattr(streaming_session, 'feed_audio_file'):
            for inner_idx, item in enumerate(streaming_session.feed_audio_file(
                str(audio_path),
                segment_id=str(chunk_index),
                is_final=False,
                emit_frame_count=FLASHHEAD_EMIT_FRAME_COUNT,
                frames_to_cpu=True,
            )):
                chunk_started_at = time.time()
                frames = _flashhead_stream_item_frames(item)
                if _flashhead_frames_count(frames) <= 0:
                    continue
                if time.time() > first_frame_deadline and first_frame_ms is None:
                    raise TimeoutError(f'FlashHead Lite first frame timeout after {FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS}ms')
                if webrtc_sync_primary:
                    before = emitted_webrtc_frame_count
                    emitted_webrtc_frame_count += _push_webrtc_sync_frame_audio_items(
                        stream_session_id,
                        req,
                        frames,
                        playback_pcm,
                        playback_sample_rate,
                        int(session['tgt_fps']),
                        emitted_webrtc_frame_count,
                    )
                    if emitted_webrtc_frame_count > before and first_frame_ms is None:
                        first_frame_ms = round((time.time() - started_at) * 1000, 2)
                elif webrtc_primary:
                    before = emitted_webrtc_frame_count
                    emitted_webrtc_frame_count += _push_webrtc_video_frames(
                        stream_session_id,
                        req,
                        frames,
                        int(session['tgt_fps']),
                        emitted_webrtc_frame_count,
                    )
                    if emitted_webrtc_frame_count > before and first_frame_ms is None:
                        first_frame_ms = round((time.time() - started_at) * 1000, 2)
                elif _flashhead_frame_stream_ready():
                    for frame_block in _split_flashhead_frames(frames, int(session.get('emit_frame_count') or FLASHHEAD_EMIT_FRAME_COUNT)):
                        before = emitted_frame_count
                        emitted_frame_count += _push_flashhead_frames(
                            session_id,
                            req,
                            frame_block,
                            int(session['tgt_fps']),
                            emitted_frame_count,
                            stream_session_id,
                        )
                        if emitted_frame_count > before and first_frame_ms is None:
                            first_frame_ms = round((time.time() - started_at) * 1000, 2)
                if save_mp4:
                    generated_list.append(_flashhead_frames_for_save(frames))
                internal_timings.append({'inner_chunk': inner_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
            pending_count = int(getattr(streaming_session, 'pending_sample_count', getattr(streaming_session, 'pending_samples', 0)) or 0)
            session['pending_sample_count'] = pending_count
            if not internal_timings:
                frame_stream_primary = bool(_flashhead_frame_stream_ready() and not rtc_primary)
                chunk_record = {
                    'chunk_index': chunk_index,
                    'text': req.text,
                    'turn_id': int(req.turn_id or 0),
                    'audio_path': str(audio_path),
                    'video_chunk_path': '',
                    'video_chunk_url': '',
                    'video_url': '',
                    'elapsed_sec': round(time.time() - started_at, 3),
                    'internal_chunk_count': 0,
                    'internal_timings': [],
                    'frame_stream_primary': frame_stream_primary,
                    'webrtc_primary': rtc_primary,
                    'frame_count': 0,
                    'first_frame_ms': None,
                    'emit_frame_count': int(session.get('emit_frame_count') or FLASHHEAD_EMIT_FRAME_COUNT),
                    'engine': 'lite_streaming',
                    'mp4_save_status': 'waiting_for_audio',
                    'mp4_save_async': False,
                    'pending_sample_count': pending_count,
                    'created_at': time.time(),
                    'cache': {'audio_dq': True, 'pending_samples': True, 'latent_motion_frames': True},
                }
                with _FLASHHEAD_SESSION_LOCK:
                    current = _FLASHHEAD_SESSIONS.get(session_id)
                    if current is not None:
                        current.setdefault('chunks', {})[chunk_index] = chunk_record
                        current.setdefault('audio_paths', []).append(str(audio_path))
                        current['updated_at'] = time.time()
                return {
                    'ok': True,
                    'status': 'pending',
                    'message': 'FlashHead Lite audio chunk buffered; waiting for enough samples to emit a video slice.',
                    'mode': 'soulx_flashhead_2d',
                    'engine': 'lite_streaming',
                    'session_id': session_id,
                    'chunk_index': chunk_index,
                    'stream_mode': 'webrtc_sync' if webrtc_sync_primary else ('flashhead_frames' if _flashhead_frame_stream_ready() else ''),
                    'frame_stream_primary': frame_stream_primary,
                    'webrtc_primary': rtc_primary,
                    'mp4_fallback': False,
                    'first_frame_ms': None,
                    'details': chunk_record,
                }
        else:
            _flashhead_restore_session_state(pipeline, session)

            sample_rate = int(session['sample_rate'])
            tgt_fps = int(session['tgt_fps'])
            speech_slice_len = int(session['speech_slice_len'])
            motion_frames_num = int(session['motion_frames_num'])
            speech, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
            speech = np.asarray(speech, dtype=np.float32)
            remainder = len(speech) % speech_slice_len
            if remainder > 0:
                speech = np.concatenate([speech, np.zeros(speech_slice_len - remainder, dtype=speech.dtype)])
            speech_chunks = speech.reshape(-1, speech_slice_len)
            if len(speech_chunks) == 0:
                return {'ok': False, 'status': 'error', 'message': 'Audio chunk too short: no FlashHead slices generated.'}

            audio_dq = session['audio_dq']
            with inferencer._torch.inference_mode():
                for inner_idx, speech_chunk in enumerate(speech_chunks):
                    chunk_started_at = time.time()
                    audio_dq.extend(speech_chunk.tolist())
                    audio_array = np.array(audio_dq, dtype=np.float32)
                    audio_embedding = inferencer._get_audio_embedding(
                        pipeline,
                        audio_array,
                        int(session['audio_start_idx']),
                        int(session['audio_end_idx']),
                    )
                    inferencer._cuda_synchronize()
                    frames = inferencer._run_pipeline(pipeline, audio_embedding)
                    frames = frames[motion_frames_num:]
                    inferencer._cuda_synchronize()
                    if time.time() > first_frame_deadline and first_frame_ms is None:
                        raise TimeoutError(f'FlashHead Lite first frame timeout after {FLASHHEAD_LITE_FIRST_FRAME_TIMEOUT_MS}ms')
                    if webrtc_sync_primary:
                        before = emitted_webrtc_frame_count
                        emitted_webrtc_frame_count += _push_webrtc_sync_frame_audio_items(
                            stream_session_id,
                            req,
                            frames,
                            playback_pcm,
                            playback_sample_rate,
                            int(tgt_fps),
                            emitted_webrtc_frame_count,
                        )
                        if emitted_webrtc_frame_count > before and first_frame_ms is None:
                            first_frame_ms = round((time.time() - started_at) * 1000, 2)
                    elif webrtc_primary:
                        before = emitted_webrtc_frame_count
                        emitted_webrtc_frame_count += _push_webrtc_video_frames(
                            stream_session_id,
                            req,
                            frames,
                            int(tgt_fps),
                            emitted_webrtc_frame_count,
                        )
                        if emitted_webrtc_frame_count > before and first_frame_ms is None:
                            first_frame_ms = round((time.time() - started_at) * 1000, 2)
                    elif _flashhead_frame_stream_ready():
                        for frame_block in _split_flashhead_frames(frames, int(session.get('emit_frame_count') or FLASHHEAD_EMIT_FRAME_COUNT)):
                            before = emitted_frame_count
                            emitted_frame_count += _push_flashhead_frames(
                                session_id,
                                req,
                                frame_block,
                                int(tgt_fps),
                                emitted_frame_count,
                                stream_session_id,
                            )
                            if emitted_frame_count > before and first_frame_ms is None:
                                first_frame_ms = round((time.time() - started_at) * 1000, 2)
                    if save_mp4:
                        generated_list.append(frames.cpu())
                    internal_timings.append({'inner_chunk': inner_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
            _flashhead_capture_session_state(pipeline, session)

    frame_stream_primary = bool(_flashhead_frame_stream_ready() and not rtc_primary)
    public_url = _flashhead_public_url(output_path) if save_mp4 else ''
    if webrtc_primary:
        try:
            _push_webrtc_audio_file(stream_session_id, audio_path, int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE))
        except Exception as exc:
            _push_stream_event(
                stream_session_id,
                {
                    'type': 'webrtc_error',
                    'mode': 'soulx_flashhead_2d',
                    'stream_mode': 'webrtc',
                    'clock_mode': 'audio_master',
                    'fallback_stream_mode': 'flashhead_frames',
                    'session_id': stream_session_id,
                    'flashhead_session_id': session_id,
                    'turn_id': int(req.turn_id or 0),
                    'chunk_index': chunk_index,
                    'message': f'FlashHead WebRTC audio queue failed: {exc}',
                    'timestamp': time.time(),
                },
            )
    chunk_record = {
        'chunk_index': chunk_index,
        'text': req.text,
        'turn_id': int(req.turn_id or 0),
        'audio_path': str(audio_path),
        'video_chunk_path': str(output_path) if save_mp4 else '',
        'video_chunk_url': public_url,
        'video_url': public_url,
        'elapsed_sec': round(time.time() - started_at, 3),
        'internal_chunk_count': len(internal_timings),
        'internal_timings': internal_timings,
        'frame_stream_primary': frame_stream_primary,
        'webrtc_primary': rtc_primary,
        'frame_count': emitted_webrtc_frame_count if rtc_primary else emitted_frame_count,
        'audio_sample_rate': playback_sample_rate if webrtc_sync_primary else int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
        'audio_samples_per_frame': round(playback_sample_rate / max(1, int(session['tgt_fps']))) if webrtc_sync_primary else 0,
        'first_frame_ms': first_frame_ms,
        'emit_frame_count': int(session.get('emit_frame_count') or FLASHHEAD_EMIT_FRAME_COUNT),
        'engine': 'lite_streaming',
        'mp4_save_status': 'pending' if save_mp4 and frame_stream_primary else ('disabled' if not save_mp4 else 'saving'),
        'mp4_save_async': bool(save_mp4 and frame_stream_primary),
        'created_at': time.time(),
        'cache': {'audio_dq': True, 'latent_motion_frames': True},
    }
    with _FLASHHEAD_SESSION_LOCK:
        current = _FLASHHEAD_SESSIONS.get(session_id)
        if current is not None:
            current.setdefault('chunks', {})[chunk_index] = chunk_record
            current.setdefault('audio_paths', []).append(str(audio_path))
            if save_mp4 and not frame_stream_primary:
                current.setdefault('video_paths', []).append(str(output_path))
            current['updated_at'] = time.time()
            if first_frame_ms is not None and current.get('first_frame_ms') is None:
                current['first_frame_ms'] = first_frame_ms
    if save_mp4:
        if frame_stream_primary:
            _submit_flashhead_mp4_save(
                session_id,
                chunk_index,
                generated_list,
                output_path,
                audio_path,
                int(session['tgt_fps']),
            )
        else:
            api = _flashhead_api()
            api['save_video'](generated_list, str(output_path), str(audio_path), fps=int(session['tgt_fps']))
            _mark_flashhead_mp4_save_result(
                session_id,
                chunk_index,
                output_path,
                {'ok': True, 'status': 'done', 'output_path': str(output_path), 'elapsed_sec': round(time.time() - started_at, 3)},
            )
            with _FLASHHEAD_SESSION_LOCK:
                current = _FLASHHEAD_SESSIONS.get(session_id)
                if current is not None:
                    chunk_record = dict(current.get('chunks', {}).get(chunk_index) or chunk_record)
    if rtc_primary and not save_mp4:
        result_stream_mode = 'webrtc_sync' if webrtc_sync_primary else 'webrtc'
        result_clock_mode = 'frame_audio_sync' if webrtc_sync_primary else 'audio_master'
        return {
            'ok': True,
            'status': 'streaming',
            'message': 'FlashHead Lite chunk forwarded to WebRTC sync media tracks.' if webrtc_sync_primary else 'FlashHead Lite chunk forwarded to WebRTC media tracks.',
            'mode': 'soulx_flashhead_2d',
            'engine': 'lite_streaming',
            'session_id': session_id,
            'stream_session_id': stream_session_id,
            'chunk_index': chunk_index,
            'stream_mode': result_stream_mode,
            'clock_mode': result_clock_mode,
            'fallback_stream_mode': 'flashhead_frames',
            'webrtc_primary': True,
            'frame_stream_primary': False,
            'frame_count': emitted_webrtc_frame_count,
            'first_frame_ms': first_frame_ms,
            'audio_sample_rate': playback_sample_rate if webrtc_sync_primary else int(req.sample_rate or WEBRTC_AUDIO_SAMPLE_RATE),
            'audio_samples_per_frame': round(playback_sample_rate / max(1, int(session['tgt_fps']))) if webrtc_sync_primary else 0,
            'details': chunk_record,
        }
    return {
        'ok': True,
        'status': 'success',
        'message': 'FlashHead Lite video chunk generated.',
        'mode': 'soulx_flashhead_2d',
        'engine': 'lite_streaming',
        'session_id': session_id,
        'chunk_index': chunk_index,
        'video_chunk_path': str(output_path),
        'video_chunk_url': public_url,
        'video_url': public_url,
        'mse_chunk_url': str(chunk_record.get('mse_chunk_url') or ''),
        'mse_mime': str(chunk_record.get('mse_mime') or ''),
        'stream_mode': 'flashhead_frames' if _flashhead_frame_stream_ready() else '',
        'frame_stream_primary': frame_stream_primary,
        'webrtc_primary': rtc_primary,
        'mp4_fallback': bool(_flashhead_frame_stream_ready() or rtc_primary),
        'first_frame_ms': first_frame_ms,
        'details': chunk_record,
    }


def _run_flashhead_session_chunk(req: FlashHeadAudioChunkRequest, audio_path: Path, save_mp4: bool = True) -> Dict[str, Any]:
    session_id = _sanitize_output_token(req.session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        session = dict(_FLASHHEAD_SESSIONS.get(session_id) or {})
    if str(session.get('engine') or '') != 'lite_streaming':
        return _run_flashhead_current_session_chunk(req, audio_path, save_mp4=save_mp4)
    try:
        return _run_flashhead_lite_session_chunk(req, audio_path, save_mp4=save_mp4)
    except Exception as exc:
        logger.exception('FlashHead Lite chunk failed session=%s chunk=%s: %s', session_id, req.chunk_index, exc)
        if not FLASHHEAD_LITE_FALLBACK_TO_CURRENT:
            return {'ok': False, 'status': 'error', 'message': str(exc), 'engine': 'lite_streaming', 'session_id': session_id}
        _fallback_flashhead_session_to_current(session_id, str(exc))
        return _mark_flashhead_fallback(
            _run_flashhead_current_session_chunk(req, audio_path, save_mp4=save_mp4),
            str(exc),
        )


def _flashhead_lite_tail_flush_items(streaming_session: Any) -> List[Any]:
    for method_name in ('flush', 'finish'):
        method = getattr(streaming_session, method_name, None)
        if not callable(method):
            continue
        kwargs = {'emit_frame_count': FLASHHEAD_EMIT_FRAME_COUNT, 'frames_to_cpu': True}
        if method_name == 'flush':
            kwargs['is_final'] = True
        try:
            return _flashhead_stream_items(method(**kwargs))
        except TypeError:
            try:
                return _flashhead_stream_items(method())
            except TypeError:
                continue
    return []


def _flush_flashhead_lite_streaming_tail(session_id: str) -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        if not session or str(session.get('engine') or '') != 'lite_streaming':
            return {'ok': True, 'status': 'skipped', 'reason': 'not_lite_streaming'}
        streaming_session = session.get('streaming_session')
        chunks = dict(session.get('chunks') or {})
        pending_count = int(getattr(streaming_session, 'pending_sample_count', getattr(streaming_session, 'pending_samples', 0)) or session.get('pending_sample_count') or 0)
        pending_indexes = [
            int(idx)
            for idx, chunk in chunks.items()
            if str((chunk or {}).get('mp4_save_status') or '') == 'waiting_for_audio'
        ]
    if not streaming_session or pending_count <= 0 or not pending_indexes:
        return {'ok': True, 'status': 'skipped', 'reason': 'no_pending_tail', 'pending_sample_count': pending_count}

    chunk_index = max(0, pending_indexes[-1])
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        chunk = dict((session or {}).get('chunks', {}).get(chunk_index) or {})
        audio_paths = list((session or {}).get('audio_paths') or [])
    audio_path = Path(str(chunk.get('audio_path') or (audio_paths[-1] if audio_paths else '')))
    if not audio_path.exists():
        return {'ok': False, 'status': 'error', 'reason': 'tail_audio_missing', 'audio_path': str(audio_path)}

    generated_list: List[Any] = []
    internal_timings: List[Dict[str, Any]] = []
    started_at = time.time()
    with _FLASHHEAD_RUN_LOCK:
        with _FLASHHEAD_SESSION_LOCK:
            session = _FLASHHEAD_SESSIONS.get(sid)
            streaming_session = (session or {}).get('streaming_session')
        if not streaming_session:
            return {'ok': True, 'status': 'skipped', 'reason': 'streaming_session_missing'}
        for inner_idx, item in enumerate(_flashhead_lite_tail_flush_items(streaming_session)):
            chunk_started_at = time.time()
            frames = _flashhead_stream_item_frames(item)
            if _flashhead_frames_count(frames) <= 0:
                continue
            generated_list.append(_flashhead_frames_for_save(frames))
            internal_timings.append({'inner_chunk': inner_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
        with _FLASHHEAD_SESSION_LOCK:
            session = _FLASHHEAD_SESSIONS.get(sid)
            if session is not None:
                session['pending_sample_count'] = int(getattr(streaming_session, 'pending_sample_count', getattr(streaming_session, 'pending_samples', 0)) or 0)
    if not generated_list:
        return {'ok': True, 'status': 'skipped', 'reason': 'tail_flush_empty', 'pending_sample_count': pending_count}

    session_dir = _flashhead_session_dir(sid)
    output_path = session_dir / f'chunk_{chunk_index:04d}.mp4'
    api = _flashhead_api()
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        fps = int((session or {}).get('tgt_fps') or 25)
    api['save_video'](generated_list, str(output_path), str(audio_path), fps=fps)
    frame_count = sum(_flashhead_frames_count(item) for item in generated_list)
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(sid)
        if session is not None:
            chunk_record = session.setdefault('chunks', {}).setdefault(chunk_index, {'chunk_index': chunk_index})
            chunk_record.update(
                {
                    'video_chunk_path': str(output_path),
                    'video_chunk_url': _flashhead_public_url(output_path),
                    'video_url': _flashhead_public_url(output_path),
                    'elapsed_sec': round(time.time() - started_at, 3),
                    'internal_chunk_count': len(internal_timings),
                    'internal_timings': internal_timings,
                    'frame_count': frame_count,
                    'mp4_save_status': 'saving',
                    'mp4_save_async': False,
                    'pending_sample_count': int(getattr(streaming_session, 'pending_sample_count', getattr(streaming_session, 'pending_samples', 0)) or 0),
                    'updated_at': time.time(),
                }
            )
            session['updated_at'] = time.time()
    _mark_flashhead_mp4_save_result(
        sid,
        chunk_index,
        output_path,
        {'ok': True, 'status': 'done', 'output_path': str(output_path), 'elapsed_sec': round(time.time() - started_at, 3), 'tail_flush': True},
    )
    return {'ok': True, 'status': 'done', 'chunk_index': chunk_index, 'output_path': str(output_path), 'elapsed_sec': round(time.time() - started_at, 3)}


def _log_flashhead_chunk_result(result: Dict[str, Any]) -> Dict[str, Any]:
    details = result.get('details') if isinstance(result, dict) else {}
    if not isinstance(details, dict):
        details = {}
    logger.info(
        'flashhead chunk result session=%s chunk=%s engine=%s status=%s first_frame_ms=%s frame_count=%s elapsed_sec=%s internal_chunks=%s mp4_save_status=%s',
        result.get('session_id') if isinstance(result, dict) else '',
        result.get('chunk_index') if isinstance(result, dict) else '',
        result.get('engine') if isinstance(result, dict) else '',
        result.get('status') if isinstance(result, dict) else '',
        result.get('first_frame_ms') if isinstance(result, dict) else details.get('first_frame_ms'),
        details.get('frame_count'),
        details.get('elapsed_sec'),
        details.get('internal_chunk_count'),
        details.get('mp4_save_status'),
    )
    return result


def _clone_2d_sync(req: VisionRequest) -> VisionResponse:
    mode = 'soulx_flashhead_2d'
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)

    entry = FLASHHEAD_ROOT / 'generate_video.py'
    if not entry.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 代码入口不存在。')
    if not _flashhead_ckpt_ready() or not _wav2vec_ready():
        return _unavailable_response(mode, 'SoulX-FlashHead 权重或 wav2vec2 目录未挂载。')
    if not _gpu_ready():
        return _unavailable_response(mode, 'SoulX-FlashHead 需要可用 NVIDIA GPU/CUDA，当前容器内 torch.cuda 不可用。')

    image_path = Path(req.image_path) if req.image_path else FLASHHEAD_DEFAULT_IMAGE
    audio_path = _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls)
    if not image_path.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 需要可访问的参考图片。', {'image_path': str(image_path)})
    if not audio_path:
        return _unavailable_response(mode, 'SoulX-FlashHead 需要 TTS/语音音频文件，当前请求未提供可解析音频。')

    output_path = _output_file('.mp4', req=req)
    model_type = req.model_type or FLASHHEAD_MODEL_TYPE
    if FLASHHEAD_INPROCESS_ENABLED:
        try:
            result = _run_flashhead_inprocess(audio_path, image_path, output_path, model_type)
        except Exception as exc:
            logger.exception('SoulX-FlashHead in-process inference failed: %s', exc)
            return _unavailable_response(
                mode,
                f'SoulX-FlashHead 推理失败：{exc}',
                {'engine': 'inprocess_cached_pipeline', 'traceback_tail': traceback.format_exc()[-2000:]},
            )
        return VisionResponse(
            status='success',
            message='SoulX-FlashHead 2D 数字人视频生成成功。',
            mode=mode,
            enabled=True,
            available=_component_status(),
            video_url=f'/outputs/{output_path.name}',
            output_path=str(output_path),
            animation_data={'expression': req.emotion, 'talking': True},
            details=result,
        )

    cmd = [
        sys.executable,
        str(entry),
        '--ckpt_dir',
        str(FLASHHEAD_CKPT_DIR),
        '--wav2vec_dir',
        str(FLASHHEAD_WAV2VEC_DIR),
        '--model_type',
        model_type,
        '--cond_image',
        str(image_path),
        '--audio_path',
        str(audio_path),
        '--audio_encode_mode',
        FLASHHEAD_AUDIO_ENCODE_MODE,
        '--save_file',
        str(output_path),
    ]
    try:
        result = _run_command(cmd, FLASHHEAD_ROOT, _timeout(req.timeout_sec))
    except subprocess.TimeoutExpired:
        return _unavailable_response(mode, 'SoulX-FlashHead 推理超时。')
    except Exception as exc:
        return _unavailable_response(mode, f'SoulX-FlashHead 推理启动失败：{exc}')
    if result['returncode'] != 0:
        return _unavailable_response(mode, 'SoulX-FlashHead 推理失败。', result)
    return VisionResponse(
        status='success',
        message='SoulX-FlashHead 2D 数字人视频生成成功。',
        mode=mode,
        enabled=True,
        available=_component_status(),
        video_url=f'/outputs/{output_path.name}',
        output_path=str(output_path),
        animation_data={'expression': req.emotion, 'talking': True},
        details=result,
    )


@app.get('/health')
async def health() -> Dict[str, Any]:
    components = _component_status()
    return {
        'status': 'healthy',
        'service': 'vision',
        'enabled': DIGITAL_HUMAN_ENABLED,
        'backend': DIGITAL_HUMAN_BACKEND,
        'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
        'frame_stream_ready': bool(components.get('frame_stream_ready')),
        'models': ['SoulX-FlashHead', 'MuseTalk1.5', 'IDOL', 'Emotalk'],
        'components': components,
    }


@app.post('/flashhead/session/start')
async def flashhead_session_start(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
    stream_mode = str(req.stream_mode or '').strip().lower()
    if stream_mode == 'ws_av_clocked':
        _reset_av_ws_clock(
            req.stream_session_id or req.session_id or 'default',
            flashhead_session_id=req.session_id,
            turn_id=int(req.turn_id or 0),
        )
    if stream_mode == 'webrtc_sync':
        _reset_webrtc_sync_media_clock(_webrtc_sync_session(req.stream_session_id or req.session_id or 'default'))
    return _start_flashhead_session(req)


@app.post('/flashhead/session/push_audio_chunk')
async def flashhead_push_audio_chunk(req: FlashHeadAudioChunkRequest) -> Dict[str, Any]:
    audio_path = _write_flashhead_uploaded_audio(req)
    if audio_path is None:
        audio_path = _resolve_audio_path(
            req.audio_chunk_path or req.audio_path,
            req.audio_url,
            [req.audio_url] if req.audio_url else [],
        )
    if not audio_path:
        return {
            'ok': False,
            'status': 'unavailable',
            'message': 'FlashHead push_audio_chunk 需要 audio_chunk_path、audio_path、audio_url 或 audio_b64。',
            'session_id': _sanitize_output_token(req.session_id or ''),
            'chunk_index': req.chunk_index,
        }
    return _log_flashhead_chunk_result(await asyncio.to_thread(_run_flashhead_session_chunk, req, audio_path))


@app.post('/flashhead/webrtc/audio')
async def flashhead_webrtc_audio(req: FlashHeadAudioChunkRequest) -> Dict[str, Any]:
    req.stream_mode = 'webrtc'
    audio_path = _write_flashhead_uploaded_audio(req)
    if audio_path is None:
        audio_path = _resolve_audio_path(
            req.audio_chunk_path or req.audio_path,
            req.audio_url,
            [req.audio_url] if req.audio_url else [],
        )
    if not audio_path:
        return {
            'ok': False,
            'status': 'unavailable',
            'message': 'FlashHead WebRTC audio 需要 audio_chunk_path、audio_path、audio_url 或 audio_b64。',
            'session_id': _sanitize_output_token(req.session_id or ''),
            'stream_session_id': _sanitize_output_token(req.stream_session_id or req.session_id or ''),
            'chunk_index': req.chunk_index,
        }
    return _log_flashhead_chunk_result(await asyncio.to_thread(_run_flashhead_session_chunk, req, audio_path, False))


@app.post('/flashhead/webrtc-sync/audio')
async def flashhead_webrtc_sync_audio(req: FlashHeadAudioChunkRequest) -> Dict[str, Any]:
    req.stream_mode = 'webrtc_sync'
    audio_path = _write_flashhead_uploaded_audio(req)
    if audio_path is None:
        audio_path = _resolve_audio_path(
            req.audio_chunk_path or req.audio_path,
            req.audio_url,
            [req.audio_url] if req.audio_url else [],
        )
    if not audio_path:
        return {
            'ok': False,
            'status': 'unavailable',
            'message': 'FlashHead WebRTC sync audio 需要 audio_chunk_path、audio_path、audio_url 或 audio_b64。',
            'session_id': _sanitize_output_token(req.session_id or ''),
            'stream_session_id': _sanitize_output_token(req.stream_session_id or req.session_id or ''),
            'chunk_index': req.chunk_index,
        }
    return _log_flashhead_chunk_result(await asyncio.to_thread(_run_flashhead_session_chunk, req, audio_path, False))


@app.post('/flashhead/session/push_audio_chunk/upload')
async def flashhead_push_audio_chunk_upload(request: Request) -> Dict[str, Any]:
    params = request.query_params
    session_id = str(params.get('session_id') or '')
    chunk_index = int(params.get('chunk_index') or 0)
    filename = str(params.get('filename') or 'chunk.wav')
    suffix = Path(filename).suffix or '.wav'
    audio_path = _flashhead_session_dir(session_id) / f'audio_upload_{chunk_index:04d}{suffix}'
    audio_bytes = await request.body()
    if not audio_bytes:
        return {'ok': False, 'status': 'unavailable', 'message': '上传音频为空。', 'session_id': session_id, 'chunk_index': chunk_index}
    audio_path.write_bytes(audio_bytes)
    req = FlashHeadAudioChunkRequest(
        session_id=session_id,
        chunk_index=chunk_index,
        audio_chunk_path=str(audio_path),
        text=str(params.get('text') or ''),
        turn_id=int(params.get('turn_id') or 0),
    )
    return _log_flashhead_chunk_result(await asyncio.to_thread(_run_flashhead_session_chunk, req, audio_path))


@app.get('/flashhead/session/{session_id}/chunks')
async def flashhead_session_chunks(session_id: str) -> Dict[str, Any]:
    snapshot = _flashhead_session_snapshot(session_id)
    if not snapshot:
        return {'ok': False, 'status': 'not_found', 'message': 'FlashHead session 不存在或已结束。', 'session_id': _sanitize_output_token(session_id or '')}
    return {'ok': True, 'status': snapshot.get('status') or 'active', **snapshot}


@app.post('/flashhead/session/finish')
async def flashhead_session_finish(req: FlashHeadFinishRequest) -> Dict[str, Any]:
    session_id = _sanitize_output_token(req.session_id or '')
    with _FLASHHEAD_SESSION_LOCK:
        session = _FLASHHEAD_SESSIONS.get(session_id)
    if not session:
        return {'ok': False, 'status': 'not_found', 'message': 'FlashHead session 不存在或已结束。', 'session_id': session_id}

    tail_flush_result = _flush_flashhead_lite_streaming_tail(session_id)
    save_results = _wait_flashhead_mp4_saves(session_id)
    chunks = [dict(item) for _, item in sorted((session.get('chunks') or {}).items())]
    video_paths = [Path(item['video_chunk_path']) for item in chunks if item.get('video_chunk_path') and Path(item['video_chunk_path']).exists()]
    final_video_path = None
    final_video_url = ''
    merge_result: Dict[str, Any] = {}
    if req.merge and video_paths:
        final_video_path = _flashhead_session_dir(session_id) / 'final.mp4'
        merge_result = _concat_mp4_chunks(video_paths, final_video_path)
        if final_video_path.exists() and int(merge_result.get('returncode', 1)) == 0:
            final_video_url = _flashhead_public_url(final_video_path)

    with _FLASHHEAD_SESSION_LOCK:
        current = _FLASHHEAD_SESSIONS.pop(session_id, session)
    cleaned: List[str] = []
    if req.cleanup:
        keep = {str(final_video_path)} if final_video_path else set()
        for raw in list(current.get('audio_paths') or []) + list(current.get('video_paths') or []):
            if raw in keep:
                continue
            try:
                path = Path(raw)
                path.unlink(missing_ok=True)
                cleaned.append(raw)
            except Exception:
                logger.debug('FlashHead cleanup skipped for %s', raw, exc_info=True)

    return {
        'ok': True,
        'status': 'finished',
        'message': 'FlashHead session finished.',
        'mode': 'soulx_flashhead_2d',
        'session_id': session_id,
        'total_chunks': len(chunks),
        'chunks': chunks,
        'merged': bool(final_video_url),
        'final_video_path': str(final_video_path or ''),
        'final_video_url': final_video_url,
        'cleanup': bool(req.cleanup),
        'cleaned_paths': cleaned,
        'merge_result': merge_result,
        'mp4_save_results': save_results,
        'tail_flush_result': tail_flush_result,
    }


@app.post('/avatar/init', response_model=VisionResponse)
async def avatar_init(req: AvatarInitRequest) -> VisionResponse:
    session_id = _sanitize_output_token(req.session_id or uuid.uuid4().hex)
    avatar_id = _avatar_id(req.avatar_id)
    backend = (req.backend or DIGITAL_HUMAN_BACKEND or 'musetalk').strip()
    stream_mode = (req.stream_mode or DIGITAL_HUMAN_STREAM_MODE or 'flashhead_frames').strip().lower()
    avatar_path = AVATAR_ASSET_DIR / avatar_id
    prepared = avatar_path.exists()

    details: Dict[str, Any] = {
        'avatar_path': str(avatar_path),
        'avatar_found': prepared,
        'musetalk_repo_found': _musetalk_repo_ready(),
        'musetalk_v15_found': _musetalk_v15_ready(),
        'musetalk_aux': _musetalk_aux_status(),
        'musetalk_official_ready': _musetalk_official_ready(),
        'default_source_found': _musetalk_source_path(AvatarSpeakRequest(image_path=req.image_path, video_path=req.video_path)).exists(),
    }
    record = _set_avatar_record(
        session_id,
        {
            'avatar_id': avatar_id,
            'backend': backend,
            'stream_mode': stream_mode,
            'prepared': prepared,
            'image_path': req.image_path,
            'video_path': req.video_path,
            'details': details,
        },
    )
    _stream_queue(session_id)
    status = 'success' if (prepared or MUSETALK_COMMAND_TEMPLATE or _musetalk_official_ready() or DIGITAL_HUMAN_BUILTIN_2D_FALLBACK) else 'unavailable'
    message = (
        'MuseTalk avatar session is ready.'
        if status == 'success'
        else 'Avatar assets or realtime backend are not ready. Mount MuseTalk 1.5 code/weights, configure MUSETALK_COMMAND_TEMPLATE, or enable DIGITAL_HUMAN_BUILTIN_2D_FALLBACK.'
    )
    return VisionResponse(
        status=status,
        message=message,
        mode=backend,
        enabled=DIGITAL_HUMAN_ENABLED,
        stream_url=_avatar_stream_url(session_id),
        stream_mode=stream_mode,
        available=_component_status(),
        details={**details, 'session': record},
    )


def _submit_avatar_speak(req: AvatarSpeakRequest, audio_path: Path) -> VisionResponse:
    session_id = _sanitize_output_token(req.session_id or uuid.uuid4().hex)
    avatar_id = _avatar_id(req.avatar_id)
    _avatar_record(session_id, avatar_id)
    stream_mode = (req.stream_mode or DIGITAL_HUMAN_STREAM_MODE or 'flashhead_frames').strip().lower()

    task_id = uuid.uuid4().hex
    _set_avatar_record(
        session_id,
        {
            'avatar_id': avatar_id,
            'last_task_id': task_id,
            'last_audio_path': str(audio_path),
            'stream_mode': req.stream_mode or DIGITAL_HUMAN_STREAM_MODE,
        },
    )
    _put_task(
        task_id,
        {
            'status': 'queued',
            'mode': 'musetalk',
            'created_at': time.time(),
            'message': 'MuseTalk 任务已排队。',
            'session_id': session_id,
            'avatar_id': avatar_id,
            'turn_id': int(req.turn_id or 0),
            'segment_index': int(req.segment_index if req.segment_index is not None else -1),
            'audio_path': str(audio_path),
        },
    )
    _EXECUTOR.submit(_run_musetalk_stream_task, task_id, req.copy(update={'session_id': session_id, 'avatar_id': avatar_id}), audio_path)
    response = VisionResponse(
        status='streaming',
        message='MuseTalk 2D 数字人任务已接收，前端可连接流并等待真实视频帧或生成后的视频片段。',
        mode='musetalk',
        enabled=DIGITAL_HUMAN_ENABLED,
        task_id=task_id,
        poll_url=f'/vision/tasks/{task_id}',
        stream_url=_avatar_stream_url(session_id),
        stream_mode=stream_mode,
        queued=True,
        real_time_fallback=not (_musetalk_official_ready() or bool(MUSETALK_COMMAND_TEMPLATE)),
        available=_component_status(),
        animation_data={'talking': True, 'source': 'musetalk_realtime_stream'},
        details={
            'audio_path': str(audio_path),
            'avatar_id': avatar_id,
            'turn_id': int(req.turn_id or 0),
            'segment_index': int(req.segment_index if req.segment_index is not None else -1),
            'musetalk_official_ready': _musetalk_official_ready(),
            'command_template_configured': bool(MUSETALK_COMMAND_TEMPLATE),
        },
    )
    return response


@app.post('/avatar/speak', response_model=VisionResponse)
async def avatar_speak(req: AvatarSpeakRequest) -> VisionResponse:
    audio_path = _resolve_audio_path(req.audio_path, req.audio_url, [req.audio_url] if req.audio_url else [])
    if not audio_path or not audio_path.exists():
        return _unavailable_response('musetalk', 'MuseTalk 需要可访问的 TTS/语音音频文件。')
    return _submit_avatar_speak(req, audio_path)


@app.post('/avatar/speak/upload', response_model=VisionResponse)
async def avatar_speak_upload(request: Request) -> VisionResponse:
    """Upload audio without requiring python-multipart at import time.

    The main chatbot path sends JSON audio paths from TTS. This raw-body upload
    endpoint is a compatibility helper for smoke tests or external callers, so
    query parameters are enough and keep the old Docker image bootable.
    """
    params = request.query_params
    filename = str(params.get('filename') or 'upload.wav')
    suffix = Path(filename).suffix or '.wav'
    audio_path = UPLOAD_AUDIO_DIR / f'{uuid.uuid4().hex}{suffix}'
    audio_bytes = await request.body()
    if not audio_bytes:
        return _unavailable_response('musetalk', '上传音频为空。')
    audio_path.write_bytes(audio_bytes)
    req = AvatarSpeakRequest(
        avatar_id=str(params.get('avatar_id') or ''),
        session_id=str(params.get('session_id') or ''),
        emotion=str(params.get('emotion') or 'neutral'),
        expression=str(params.get('expression') or ''),
        text=str(params.get('text') or ''),
        stream_mode=str(params.get('stream_mode') or ''),
    )
    return _submit_avatar_speak(req, audio_path)


@app.websocket('/ws/avatar/{session_id}')
async def avatar_ws(websocket: WebSocket, session_id: str) -> None:
    sid = _sanitize_output_token(session_id or 'default')
    await websocket.accept()
    q = _stream_queue(sid)
    send_lock = asyncio.Lock()
    webrtc_ready = _flashhead_webrtc_ready() or _flashhead_webrtc_sync_ready()
    async with send_lock:
        await websocket.send_json(
            {
                'type': 'ready',
                'session_id': sid,
                'mode': DIGITAL_HUMAN_BACKEND,
                'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
                'fallback_stream_mode': 'flashhead_frames' if webrtc_ready else '',
                'webrtc_ready': webrtc_ready,
                'webrtc_sync_ready': _flashhead_webrtc_sync_ready(),
                'ice_servers': _webrtc_ice_servers() if webrtc_ready else [],
                'supported_signal_types': ['webrtc_offer', 'webrtc_ice'] if webrtc_ready else [],
                'message': 'Avatar websocket connected.',
            }
        )

    async def send_stream_events() -> None:
        while True:
            try:
                event = await asyncio.to_thread(q.get, True, 1.0)
            except queue.Empty:
                event = {'type': 'heartbeat', 'session_id': sid, 'timestamp': time.time()}
            async with send_lock:
                await websocket.send_json(event)

    async def receive_signals() -> None:
        while True:
            payload = await websocket.receive_json()
            if not isinstance(payload, dict):
                continue
            msg_type = str(payload.get('type') or '')
            if not msg_type.startswith('webrtc_'):
                continue
            reply = await _handle_webrtc_signal(sid, payload)
            async with send_lock:
                await websocket.send_json(reply)

    send_task = asyncio.create_task(send_stream_events())
    receive_task = asyncio.create_task(receive_signals())
    try:
        done, pending = await asyncio.wait(
            {send_task, receive_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in done:
            task.result()
        for task in pending:
            task.cancel()
    except WebSocketDisconnect:
        logger.info('avatar websocket disconnected session=%s', sid)
    finally:
        send_task.cancel()
        receive_task.cancel()


@app.websocket('/ws/av/{session_id}')
async def avatar_av_ws(websocket: WebSocket, session_id: str) -> None:
    sid = _sanitize_output_token(session_id or 'default')
    await websocket.accept()
    session = _av_ws_session(sid)
    await websocket.send_json(_av_ws_config_message(sid))
    try:
        while True:
            try:
                event = await asyncio.to_thread(session['queue'].get, True, 1.0)
            except queue.Empty:
                await websocket.send_json({'type': 'heartbeat', 'session_id': sid, 'stream_mode': 'ws_av_clocked', 'timestamp': time.time()})
                continue
            if not isinstance(event, dict):
                continue
            if event.get('kind') == 'control':
                await websocket.send_json(dict(event.get('data') or {}))
                continue
            if event.get('kind') == 'media':
                await websocket.send_bytes(bytes(event.get('data') or b''))
    except WebSocketDisconnect:
        logger.info('av websocket disconnected session=%s', sid)


@app.post('/vision/generate', response_model=VisionResponse)
async def generate_digital_human(req: VisionRequest) -> VisionResponse:
    """Default chatbot entrypoint.

    The main chat chain sends text/emotion plus the TTS audio URL. When enabled,
    the default mode currently routes to SoulX-FlashHead because it can generate
    a talking 2D avatar video from a reference image and speech audio.
    """
    mode = _avatar_mode(req.avatar_provider, req.mode)
    logger.info(
        'digital_human generate mode=%s user=%s avatar_id=%s avatar_provider=%s text=%s',
        mode,
        req.user_id,
        str(req.avatar_id or '')[:64],
        str(req.avatar_provider or '')[:32],
        req.text[:80],
    )
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)
    if _is_realtime_2d_mode(mode):
        audio = _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls)
        if not audio:
            return _unavailable_response('musetalk', 'MuseTalk 需要 TTS/语音音频文件，当前请求未提供可解析音频。')
        return _submit_avatar_speak(
            AvatarSpeakRequest(
                avatar_id=req.avatar_id or MUSETALK_DEFAULT_AVATAR_ID,
                avatar_provider=req.avatar_provider,
                avatar_config=req.avatar_config or {},
                session_id=req.session_id or req.user_id,
                audio_path=str(audio),
                image_path=req.image_path or _avatar_config_image_path(req.avatar_config),
                emotion=req.emotion,
                text=req.text,
                stream_mode=DIGITAL_HUMAN_STREAM_MODE,
                timeout_sec=req.timeout_sec,
            ),
            audio,
        )
    if mode in {'flashhead_2d', 'soulx_flashhead', '2d_clone'}:
        if DIGITAL_HUMAN_ASYNC_ENABLED:
            return _submit_flashhead_task(req, mode)
        return await clone_2d(req)
    if mode in {'idol_3d', 'idol_3d_clone', '3d_clone'}:
        return await clone_3d(IdolRequest(input_path=req.image_path, timeout_sec=req.timeout_sec))
    if mode in {'emotalk', 'emotalk_3d_drive', '3d_drive'}:
        audio = _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls)
        return await drive_3d(EmotalkRequest(audio_path=str(audio or ''), timeout_sec=req.timeout_sec))
    return _unavailable_response(mode, f'未知数字人模式：{mode}')


@app.get('/vision/tasks/{task_id}')
async def get_vision_task(task_id: str) -> Dict[str, Any]:
    task = _task_snapshot(task_id)
    if not task:
        return {
            'ok': False,
            'status': 'not_found',
            'task_id': task_id,
            'message': '数字人任务不存在或已清理。',
        }
    result = dict(task.get('result') or {})
    result.pop('output_path', None)
    result.pop('video_chunk_path', None)
    status = str(task.get('status') or 'unknown')
    return {
        'ok': status == 'success',
        'task_id': task_id,
        'status': status,
        'mode': task.get('mode') or '',
        'message': task.get('message') or result.get('message') or '',
        'video_url': task.get('video_url') or result.get('video_url') or '',
        'result': result,
        'created_at': task.get('created_at'),
        'started_at': task.get('started_at'),
        'finished_at': task.get('finished_at'),
    }


@app.post('/vision/clone2d', response_model=VisionResponse)
async def clone_2d(req: VisionRequest) -> VisionResponse:
    return _clone_2d_sync(req)


@app.post('/vision/clone3d', response_model=VisionResponse)
async def clone_3d(req: IdolRequest) -> VisionResponse:
    mode = 'idol_3d_clone'
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)

    entry = IDOL_ROOT / 'run_demo.py'
    if not entry.exists():
        return _unavailable_response(mode, 'IDOL 代码入口不存在。')

    render_mode = req.render_mode or IDOL_DEFAULT_RENDER_MODE
    output_path = req.output_path or str(OUTPUT_DIR / f'idol_{uuid.uuid4().hex}')
    resume_path = req.resume_path or IDOL_DEFAULT_RESUME
    cmd = ['python', 'run_demo.py', '--render_mode', render_mode, '--output_path', output_path]
    if req.input_path:
        cmd.extend(['--input_path', req.input_path])
    if resume_path:
        cmd.extend(['--resume_path', resume_path])

    try:
        result = _run_command(cmd, IDOL_ROOT, _timeout(req.timeout_sec))
    except subprocess.TimeoutExpired:
        return _unavailable_response(mode, 'IDOL 推理超时。')
    except Exception as exc:
        return _unavailable_response(mode, f'IDOL 推理启动失败：{exc}')
    if result['returncode'] != 0:
        return _unavailable_response(mode, 'IDOL 推理失败。', result)
    return VisionResponse(
        status='success',
        message='IDOL 3D 数字人生成成功。',
        mode=mode,
        enabled=True,
        available=_component_status(),
        output_path=output_path,
        details=result,
    )


@app.post('/vision/drive3d', response_model=VisionResponse)
async def drive_3d(req: EmotalkRequest) -> VisionResponse:
    mode = 'emotalk_3d_drive'
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)

    entry = EMOTALK_ROOT / EMOTALK_ENTRY
    if not entry.exists():
        return _unavailable_response(mode, 'Emotalk 代码入口不存在，当前环境尚未挂载 Emotalk 仓库。')
    if not req.audio_path or not Path(req.audio_path).exists():
        return _unavailable_response(mode, 'Emotalk 需要可访问的驱动音频文件。')

    output_path = req.output_path or str(OUTPUT_DIR / f'emotalk_{uuid.uuid4().hex}')
    cmd = ['python', str(entry), '--audio_path', req.audio_path, '--output_path', output_path]
    if req.mesh_path:
        cmd.extend(['--mesh_path', req.mesh_path])
    try:
        result = _run_command(cmd, EMOTALK_ROOT, _timeout(req.timeout_sec))
    except subprocess.TimeoutExpired:
        return _unavailable_response(mode, 'Emotalk 推理超时。')
    except Exception as exc:
        return _unavailable_response(mode, f'Emotalk 推理启动失败：{exc}')
    if result['returncode'] != 0:
        return _unavailable_response(mode, 'Emotalk 推理失败。', result)
    return VisionResponse(
        status='success',
        message='Emotalk 3D 数字人驱动成功。',
        mode=mode,
        enabled=True,
        available=_component_status(),
        output_path=output_path,
        details=result,
    )


@app.post('/tts/speak')
async def text_to_speech(text: str, voice: str = 'default') -> Dict[str, Any]:
    """Compatibility shim; real TTS is provided by speech_service."""
    return {'status': 'disabled', 'message': 'TTS 请调用 speech_service /tts/synthesize。', 'text': text[:100], 'voice': voice}


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(app, host='0.0.0.0', port=8003)
