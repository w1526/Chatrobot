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
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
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


def _normalize_digital_human_2d(value: str | None, fallback: str = 'flashhead_2d') -> str:
    raw = str(value or '').strip()
    key = raw.lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'flashhead': 'flashhead_2d',
        'flashhead_2d': 'flashhead_2d',
        'soulx_flashhead': 'flashhead_2d',
        'soulx_flashhead_2d': 'flashhead_2d',
        '2d_clone': 'flashhead_2d',
        'musetalk': 'livetalking_musetalk',
        'livetalking': 'livetalking_musetalk',
        'livetalking_musetalk': 'livetalking_musetalk',
        'musetalk_v15': 'livetalking_musetalk',
        'realtime_2d': 'livetalking_musetalk',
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
DIGITAL_HUMAN_STREAM_MODE = os.getenv('DIGITAL_HUMAN_STREAM_MODE', 'websocket').strip().lower() or 'websocket'
DIGITAL_HUMAN_TIMEOUT = int(os.getenv('DIGITAL_HUMAN_TIMEOUT', '1800'))
DIGITAL_HUMAN_ASYNC_ENABLED = _env_bool('DIGITAL_HUMAN_ASYNC_ENABLED', '1')
DIGITAL_HUMAN_MAX_WORKERS = max(1, int(os.getenv('DIGITAL_HUMAN_MAX_WORKERS', '1')))
DIGITAL_HUMAN_QUEUE_LIMIT = max(1, int(os.getenv('DIGITAL_HUMAN_QUEUE_LIMIT', '4')))
DIGITAL_HUMAN_REALTIME_TARGET_MS = max(100, int(os.getenv('DIGITAL_HUMAN_REALTIME_TARGET_MS', '1200')))
FLASHHEAD_INPROCESS_ENABLED = _env_bool('FLASHHEAD_INPROCESS_ENABLED', '1')
DIGITAL_HUMAN_FRAME_POLL_MS = max(20, int(os.getenv('DIGITAL_HUMAN_FRAME_POLL_MS', '40')))
DIGITAL_HUMAN_STREAM_IDLE_TIMEOUT = max(5, int(os.getenv('DIGITAL_HUMAN_STREAM_IDLE_TIMEOUT', '180')))
DIGITAL_HUMAN_BUILTIN_2D_FALLBACK = _env_bool('DIGITAL_HUMAN_BUILTIN_2D_FALLBACK', '1')
DIGITAL_HUMAN_BUILTIN_2D_FPS = max(8, min(30, int(os.getenv('DIGITAL_HUMAN_BUILTIN_2D_FPS', '20'))))

OUTPUT_DIR = Path(os.getenv('DIGITAL_HUMAN_OUTPUT_DIR', '/app/digital_human_outputs'))
TTS_AUDIO_DIR = Path(os.getenv('TTS_AUDIO_DIR', '/app/tts_audio'))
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

IDOL_ROOT = Path(os.getenv('IDOL_ROOT', '/app/repos/IDOL'))
IDOL_DEFAULT_RESUME = os.getenv('IDOL_DEFAULT_RESUME_PATH', '')
IDOL_DEFAULT_RENDER_MODE = os.getenv('IDOL_DEFAULT_RENDER_MODE', 'novel_pose')

EMOTALK_ROOT = Path(os.getenv('EMOTALK_ROOT', '/app/repos/Emotalk'))
EMOTALK_ENTRY = os.getenv('EMOTALK_ENTRY', 'demo.py')
EMOTALK_CKPT_PATH = Path(os.getenv('EMOTALK_CKPT_PATH', '/app/models/EmoTalk/pretrain_model/EmoTalk.pth'))

LIVETALKING_DIR = Path(os.getenv('LIVETALKING_DIR', '/models/digital_human/LiveTalking'))
LIVETALKING_URL = os.getenv('LIVETALKING_URL', '').strip().rstrip('/')
LIVETALKING_TIMEOUT = max(3, int(os.getenv('LIVETALKING_TIMEOUT', '30')))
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
_FLASHHEAD_PIPELINES: Dict[str, Dict[str, Any]] = {}
_FLASHHEAD_SESSION_LOCK = threading.Lock()
_FLASHHEAD_SESSIONS: Dict[str, Dict[str, Any]] = {}
_AVATAR_LOCK = threading.Lock()
_AVATAR_SESSIONS: Dict[str, Dict[str, Any]] = {}
_AVATAR_FRAME_QUEUES: Dict[str, "queue.Queue[Dict[str, Any]]"] = {}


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


def _livetalking_repo_ready() -> bool:
    return (LIVETALKING_DIR / 'app.py').exists()


def _livetalking_url_ready() -> bool:
    if not LIVETALKING_URL:
        return False
    try:
        resp = requests.get(f'{LIVETALKING_URL}/', timeout=3)
        return resp.status_code < 500
    except Exception:
        return False


def _livetalking_webrtc_ready(livetalking_url_ready: bool | None = None) -> bool:
    ready = _livetalking_url_ready() if livetalking_url_ready is None else bool(livetalking_url_ready)
    return bool(ready and (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'webrtc')


def _webrtc_contract(session_id: str = '') -> Dict[str, Any]:
    sid = _sanitize_output_token(session_id or '')
    return {
        'offer_url': '/avatar/offer',
        'speak_url': '/avatar/speak',
        'session_id': sid,
        'realtime_backend': 'livetalking',
        'livetalking_url_configured': bool(LIVETALKING_URL),
        'livetalking_url_ready': _livetalking_url_ready(),
        'webrtc_ready': _livetalking_webrtc_ready(),
    }


def _is_realtime_2d_mode(mode: str = '') -> bool:
    raw = (mode or DIGITAL_HUMAN_BACKEND or '').strip().lower()
    return raw in {'musetalk', 'musetalk_v15', 'livetalking_musetalk', 'livetalking', 'realtime_2d'}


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
    avatar_id: str = ''
    image_path: str = ''
    model_type: str = ''
    base_seed: int = 42
    use_face_crop: bool = False


class FlashHeadAudioChunkRequest(BaseModel):
    session_id: str
    chunk_index: int
    audio_chunk_path: str = ''
    audio_path: str = ''
    audio_url: str = ''
    audio_b64: str = ''
    filename: str = ''
    text: str = ''
    turn_id: int = 0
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
    webrtc: Dict[str, Any] | None = None
    output_path: str | None = None
    animation_data: Dict[str, Any] | None = None
    details: Dict[str, Any] | None = None


def _component_status() -> Dict[str, Any]:
    flashhead_entry = FLASHHEAD_ROOT / 'generate_video.py'
    idol_entry = IDOL_ROOT / 'run_demo.py'
    emotalk_entry = EMOTALK_ROOT / EMOTALK_ENTRY
    dependency_modules = ['torch', 'torchvision', 'xformers', 'xfuser', 'diffusers', 'transformers', 'cv2', 'librosa', 'mediapipe', 'decord', 'omegaconf', 'ffmpeg', 'moviepy']
    gpu = _torch_gpu_status()
    musetalk_aux = _musetalk_aux_status()
    livetalking_ready = _livetalking_url_ready()
    webrtc_ready = _livetalking_webrtc_ready(livetalking_ready)
    webrtc = _webrtc_contract()
    return {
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
        'default_mode': DIGITAL_HUMAN_DEFAULT_MODE,
        'realtime_backend': 'livetalking' if webrtc_ready else '',
        'livetalking_url_ready': livetalking_ready,
        'webrtc_ready': webrtc_ready,
        'webrtc': {**webrtc, 'livetalking_url_ready': livetalking_ready, 'webrtc_ready': webrtc_ready},
        'output_dir': str(OUTPUT_DIR),
        'tts_audio_dir': str(TTS_AUDIO_DIR),
        'dependencies': {name: importlib.util.find_spec(name) is not None for name in dependency_modules},
        'gpu': gpu,
        'models': {
            'livetalking_musetalk': {
                'name': 'LiveTalking + MuseTalk 1.5',
                'livetalking_dir': str(LIVETALKING_DIR),
                'livetalking_repo_found': _livetalking_repo_ready(),
                'livetalking_url': LIVETALKING_URL,
                'livetalking_url_ready': livetalking_ready,
                'realtime_backend': 'livetalking' if webrtc_ready else '',
                'webrtc_ready': webrtc_ready,
                'webrtc': {**webrtc, 'livetalking_url_ready': livetalking_ready, 'webrtc_ready': webrtc_ready},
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
        'musetalk': 'livetalking_musetalk',
        'musetalk_v15': 'livetalking_musetalk',
        'livetalking': 'livetalking_musetalk',
        'livetalking_musetalk': 'livetalking_musetalk',
        'realtime_2d': 'livetalking_musetalk',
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


def _call_livetalking_audio(session_id: str, audio_path: Path, avatar_id: str, text: str = '') -> Dict[str, Any]:
    if not LIVETALKING_URL:
        raise RuntimeError('LIVETALKING_URL is not configured.')
    with audio_path.open('rb') as fh:
        files = {'file': (audio_path.name, fh, 'audio/wav' if audio_path.suffix.lower() == '.wav' else 'application/octet-stream')}
        data = {
            'sessionid': session_id,
            'session_id': session_id,
            'avatar': avatar_id,
            'avatar_id': avatar_id,
            'type': 'echo',
            'text': text or '',
        }
        resp = requests.post(f'{LIVETALKING_URL}/humanaudio', data=data, files=files, timeout=LIVETALKING_TIMEOUT)
    try:
        body = resp.json()
    except Exception:
        body = {'text': resp.text[-1000:]}
    if resp.status_code >= 400:
        raise RuntimeError(f'LiveTalking /humanaudio failed: HTTP {resp.status_code} {body}')
    return {'status_code': resp.status_code, 'response': body}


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
            'mode': 'livetalking_musetalk',
            'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
        },
    )
    try:
        if LIVETALKING_URL:
            result = _call_livetalking_audio(session_id, audio_path, avatar_id, req.text)
            _patch_task(
                task_id,
                status='success',
                finished_at=time.time(),
                message='LiveTalking accepted the audio. Video is delivered by its WebRTC session.',
                result={'status': 'success', 'mode': 'livetalking_musetalk', 'details': result},
            )
            _push_stream_event(session_id, {'type': 'livetalking_audio_accepted', 'task_id': task_id, 'turn_id': turn_id, 'segment_index': segment_index, 'details': result})
            _push_stream_event(session_id, {'type': 'done', 'task_id': task_id, 'turn_id': turn_id, 'segment_index': segment_index, 'message': 'LiveTalking accepted the audio. Video is delivered by its WebRTC session.'})
            return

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
            result={'status': 'error', 'message': str(exc), 'mode': 'livetalking_musetalk'},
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


def _start_flashhead_session(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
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


def _run_flashhead_session_chunk(req: FlashHeadAudioChunkRequest, audio_path: Path) -> Dict[str, Any]:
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
    started_at = time.time()
    generated_list = []
    internal_timings: List[Dict[str, Any]] = []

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
            generated_list.append(video.cpu())
            internal_timings.append({'inner_chunk': inner_idx, 'elapsed_sec': round(time.time() - chunk_started_at, 3)})
        _flashhead_capture_session_state(pipeline, session)

    api['save_video'](generated_list, str(output_path), str(audio_path), fps=int(session['tgt_fps']))
    public_url = _flashhead_public_url(output_path)
    chunk_record = {
        'chunk_index': chunk_index,
        'text': req.text,
        'turn_id': int(req.turn_id or 0),
        'audio_path': str(audio_path),
        'video_chunk_path': str(output_path),
        'video_chunk_url': public_url,
        'video_url': public_url,
        'elapsed_sec': round(time.time() - started_at, 3),
        'internal_chunk_count': len(internal_timings),
        'internal_timings': internal_timings,
        'created_at': time.time(),
        'cache': {'audio_dq': True, 'latent_motion_frames': True},
    }
    with _FLASHHEAD_SESSION_LOCK:
        current = _FLASHHEAD_SESSIONS.get(session_id)
        if current is not None:
            current.setdefault('chunks', {})[chunk_index] = chunk_record
            current.setdefault('audio_paths', []).append(str(audio_path))
            current.setdefault('video_paths', []).append(str(output_path))
            current['updated_at'] = time.time()
    return {
        'ok': True,
        'status': 'success',
        'message': 'FlashHead video chunk generated.',
        'mode': 'soulx_flashhead_2d',
        'session_id': session_id,
        'chunk_index': chunk_index,
        'video_chunk_path': str(output_path),
        'video_chunk_url': public_url,
        'video_url': public_url,
        'details': chunk_record,
    }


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
        'realtime_backend': components.get('realtime_backend', ''),
        'livetalking_url_ready': bool(components.get('livetalking_url_ready')),
        'webrtc_ready': bool(components.get('webrtc_ready')),
        'models': ['LiveTalking+MuseTalk1.5', 'SoulX-FlashHead', 'IDOL', 'Emotalk'],
        'components': components,
    }


@app.post('/flashhead/session/start')
async def flashhead_session_start(req: FlashHeadSessionStartRequest) -> Dict[str, Any]:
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
    return _run_flashhead_session_chunk(req, audio_path)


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
    return _run_flashhead_session_chunk(req, audio_path)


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
    }


@app.post('/avatar/init', response_model=VisionResponse)
async def avatar_init(req: AvatarInitRequest) -> VisionResponse:
    session_id = _sanitize_output_token(req.session_id or uuid.uuid4().hex)
    avatar_id = _avatar_id(req.avatar_id)
    backend = (req.backend or DIGITAL_HUMAN_BACKEND or 'musetalk').strip()
    stream_mode = (req.stream_mode or DIGITAL_HUMAN_STREAM_MODE or 'websocket').strip().lower()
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
        'livetalking_repo_found': _livetalking_repo_ready(),
        'livetalking_url_ready': _livetalking_url_ready(),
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
    status = 'success' if (prepared or LIVETALKING_URL or MUSETALK_COMMAND_TEMPLATE or _musetalk_official_ready() or DIGITAL_HUMAN_BUILTIN_2D_FALLBACK) else 'unavailable'
    message = (
        'LiveTalking + MuseTalk avatar session is ready.'
        if status == 'success'
        else 'Avatar assets or realtime backend are not ready. Mount MuseTalk 1.5 code/weights, configure LIVETALKING_URL/MUSETALK_COMMAND_TEMPLATE, or enable DIGITAL_HUMAN_BUILTIN_2D_FALLBACK.'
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
    stream_mode = (req.stream_mode or DIGITAL_HUMAN_STREAM_MODE or 'websocket').strip().lower()
    if stream_mode == 'webrtc' and not _livetalking_url_ready():
        return _unavailable_response(
            'livetalking_musetalk',
            'LiveTalking WebRTC 实时后端未就绪；请配置可访问的 LIVETALKING_URL。',
            {'webrtc': _webrtc_contract(session_id), 'realtime_backend': 'livetalking'},
        )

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
            'mode': 'livetalking_musetalk',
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
        mode='livetalking_musetalk',
        enabled=DIGITAL_HUMAN_ENABLED,
        task_id=task_id,
        poll_url=f'/vision/tasks/{task_id}',
        stream_url=_avatar_stream_url(session_id),
        stream_mode=stream_mode,
        queued=True,
        real_time_fallback=not (_musetalk_official_ready() or bool(LIVETALKING_URL) or bool(MUSETALK_COMMAND_TEMPLATE)),
        available=_component_status(),
        animation_data={'talking': True, 'source': 'musetalk_realtime_stream'},
        details={
            'audio_path': str(audio_path),
            'avatar_id': avatar_id,
            'turn_id': int(req.turn_id or 0),
            'segment_index': int(req.segment_index if req.segment_index is not None else -1),
            'musetalk_official_ready': _musetalk_official_ready(),
            'livetalking_url_configured': bool(LIVETALKING_URL),
            'livetalking_url_ready': _livetalking_url_ready(),
            'realtime_backend': 'livetalking' if stream_mode == 'webrtc' else '',
            'command_template_configured': bool(MUSETALK_COMMAND_TEMPLATE),
        },
    )
    if stream_mode == 'webrtc':
        response.webrtc = _webrtc_contract(session_id)
    return response


@app.post('/avatar/speak', response_model=VisionResponse)
async def avatar_speak(req: AvatarSpeakRequest) -> VisionResponse:
    audio_path = _resolve_audio_path(req.audio_path, req.audio_url, [req.audio_url] if req.audio_url else [])
    if not audio_path or not audio_path.exists():
        return _unavailable_response('livetalking_musetalk', 'LiveTalking + MuseTalk 需要可访问的 TTS/语音音频文件。')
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
        return _unavailable_response('livetalking_musetalk', '上传音频为空。')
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


@app.post('/avatar/offer')
async def avatar_offer(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not LIVETALKING_URL:
        return {'ok': False, 'status': 'unavailable', 'message': 'LIVETALKING_URL is not configured.'}
    try:
        resp = requests.post(f'{LIVETALKING_URL}/offer', json=payload, timeout=LIVETALKING_TIMEOUT)
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {'text': resp.text}
        data['ok'] = resp.status_code < 400
        data['status_code'] = resp.status_code
        return data
    except Exception as exc:
        return {'ok': False, 'status': 'error', 'message': str(exc)}


@app.websocket('/ws/avatar/{session_id}')
async def avatar_ws(websocket: WebSocket, session_id: str) -> None:
    sid = _sanitize_output_token(session_id or 'default')
    await websocket.accept()
    q = _stream_queue(sid)
    await websocket.send_json(
        {
            'type': 'ready',
            'session_id': sid,
            'mode': 'livetalking_musetalk',
            'stream_mode': DIGITAL_HUMAN_STREAM_MODE,
            'message': 'Avatar websocket connected.',
        }
    )
    try:
        while True:
            try:
                event = await asyncio.to_thread(q.get, True, 1.0)
            except queue.Empty:
                await websocket.send_json({'type': 'heartbeat', 'session_id': sid, 'timestamp': time.time()})
                continue
            await websocket.send_json(event)
    except WebSocketDisconnect:
        logger.info('avatar websocket disconnected session=%s', sid)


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
            return _unavailable_response('livetalking_musetalk', 'LiveTalking + MuseTalk 需要 TTS/语音音频文件，当前请求未提供可解析音频。')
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
