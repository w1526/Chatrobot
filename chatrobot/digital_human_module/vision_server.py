"""Vision & Digital Human Service.

This service exposes model-specific digital-human entrypoints while keeping the
feature disabled by default. The chatbot can call it safely in the main chain;
real inference only runs after DIGITAL_HUMAN_ENABLED=1 and the required model
code/checkpoints are mounted.
"""
from __future__ import annotations

import logging
import os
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

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


LOG_PATH = Path('/app/chatrobot_system/logs/vision_stdout.log')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_PATH), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def _env_bool(name: str, default: str = '0') -> bool:
    return os.getenv(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


DIGITAL_HUMAN_ENABLED = _env_bool('DIGITAL_HUMAN_ENABLED', '0')
DIGITAL_HUMAN_DEFAULT_MODE = os.getenv('DIGITAL_HUMAN_DEFAULT_MODE', 'flashhead_2d')
DIGITAL_HUMAN_TIMEOUT = int(os.getenv('DIGITAL_HUMAN_TIMEOUT', '1800'))
DIGITAL_HUMAN_ASYNC_ENABLED = _env_bool('DIGITAL_HUMAN_ASYNC_ENABLED', '1')
DIGITAL_HUMAN_MAX_WORKERS = max(1, int(os.getenv('DIGITAL_HUMAN_MAX_WORKERS', '1')))
DIGITAL_HUMAN_QUEUE_LIMIT = max(1, int(os.getenv('DIGITAL_HUMAN_QUEUE_LIMIT', '4')))
DIGITAL_HUMAN_REALTIME_TARGET_MS = max(100, int(os.getenv('DIGITAL_HUMAN_REALTIME_TARGET_MS', '1200')))
FLASHHEAD_INPROCESS_ENABLED = _env_bool('FLASHHEAD_INPROCESS_ENABLED', '1')

OUTPUT_DIR = Path(os.getenv('DIGITAL_HUMAN_OUTPUT_DIR', '/app/digital_human_outputs'))
TTS_AUDIO_DIR = Path(os.getenv('TTS_AUDIO_DIR', '/app/tts_audio'))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


app = FastAPI(title='Vision & Digital Human Service')
app.mount('/outputs', StaticFiles(directory=str(OUTPUT_DIR)), name='digital_human_outputs')

_TASK_LOCK = threading.Lock()
_TASKS: Dict[str, Dict[str, Any]] = {}
_EXECUTOR = ThreadPoolExecutor(max_workers=DIGITAL_HUMAN_MAX_WORKERS)
_FLASHHEAD_RUN_LOCK = threading.Lock()
_FLASHHEAD_API: Dict[str, Any] | None = None
_FLASHHEAD_PIPELINES: Dict[str, Dict[str, Any]] = {}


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


def _torch_gpu_status() -> Dict[str, Any]:
    status: Dict[str, Any] = {
        'nvidia_visible_devices': os.getenv('NVIDIA_VISIBLE_DEVICES', ''),
        'cuda_visible_devices': os.getenv('CUDA_VISIBLE_DEVICES', ''),
        'torch_found': importlib.util.find_spec('torch') is not None,
        'cuda_available': False,
        'device_count': 0,
        'devices': [],
    }
    if not status['torch_found']:
        return status
    try:
        import torch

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
    status = _torch_gpu_status()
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
    audio_url: str = ''
    audio_urls: List[str] = []
    audio_path: str = ''
    image_path: str = ''
    model_type: str = ''
    timeout_sec: Optional[int] = None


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
    output_path: str | None = None
    animation_data: Dict[str, Any] | None = None
    details: Dict[str, Any] | None = None


def _component_status() -> Dict[str, Any]:
    flashhead_entry = FLASHHEAD_ROOT / 'generate_video.py'
    idol_entry = IDOL_ROOT / 'run_demo.py'
    emotalk_entry = EMOTALK_ROOT / EMOTALK_ENTRY
    dependency_modules = ['torch', 'torchvision', 'xformers', 'xfuser', 'diffusers', 'transformers', 'cv2', 'librosa', 'mediapipe', 'decord']
    gpu = _torch_gpu_status()
    return {
        'enabled': DIGITAL_HUMAN_ENABLED,
        'async_enabled': DIGITAL_HUMAN_ASYNC_ENABLED,
        'max_workers': DIGITAL_HUMAN_MAX_WORKERS,
        'queue_limit': DIGITAL_HUMAN_QUEUE_LIMIT,
        'real_time_target_ms': DIGITAL_HUMAN_REALTIME_TARGET_MS,
        'flashhead_inprocess_enabled': FLASHHEAD_INPROCESS_ENABLED,
        'flashhead_pipeline_cache_size': len(_FLASHHEAD_PIPELINES),
        'default_mode': DIGITAL_HUMAN_DEFAULT_MODE,
        'output_dir': str(OUTPUT_DIR),
        'tts_audio_dir': str(TTS_AUDIO_DIR),
        'dependencies': {name: importlib.util.find_spec(name) is not None for name in dependency_modules},
        'gpu': gpu,
        'models': {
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


def _patch_task(task_id: str, **updates: Any) -> None:
    with _TASK_LOCK:
        item = dict(_TASKS.get(task_id) or {})
        item.update(updates)
        _TASKS[task_id] = item


def _queue_response(mode: str, task_id: str, req: VisionRequest) -> VisionResponse:
    return VisionResponse(
        status='queued',
        message='FlashHead 真实视频推理已进入后台任务；前端先使用浏览器 2D 口型保证实时交互，视频完成后自动切换。',
        mode=mode,
        enabled=True,
        task_id=task_id,
        poll_url=f'/vision/tasks/{task_id}',
        queued=True,
        real_time_fallback=True,
        available=_component_status(),
        animation_data={
            'talking': bool(req.audio_url or req.audio_urls or req.audio_path),
            'source': 'browser_realtime_fallback',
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
    image_path = Path(req.image_path) if req.image_path else FLASHHEAD_DEFAULT_IMAGE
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
            message='FlashHead 推理队列已满，前端继续使用浏览器 2D 数字人实时口型。',
            mode=mode,
            enabled=True,
            real_time_fallback=True,
            available=_component_status(),
            animation_data={'talking': bool(req.audio_url or req.audio_urls or req.audio_path), 'source': 'browser_realtime_fallback'},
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


def _run_command(cmd: List[str], cwd: Path, timeout_sec: int) -> Dict[str, Any]:
    started_at = time.time()
    logger.info('Running digital human command cwd=%s cmd=%s', cwd, ' '.join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout_sec,
        env=os.environ.copy(),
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


def _output_file(suffix: str) -> Path:
    return OUTPUT_DIR / f'{uuid.uuid4().hex}{suffix}'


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

    output_path = _output_file('.mp4')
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
        'models': ['SoulX-FlashHead', 'IDOL', 'Emotalk'],
        'components': components,
    }


@app.post('/vision/generate', response_model=VisionResponse)
async def generate_digital_human(req: VisionRequest) -> VisionResponse:
    """Default chatbot entrypoint.

    The main chat chain sends text/emotion plus the TTS audio URL. When enabled,
    the default mode currently routes to SoulX-FlashHead because it can generate
    a talking 2D avatar video from a reference image and speech audio.
    """
    mode = req.mode or DIGITAL_HUMAN_DEFAULT_MODE
    logger.info('digital_human generate mode=%s user=%s text=%s', mode, req.user_id, req.text[:80])
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)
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
