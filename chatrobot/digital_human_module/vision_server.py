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
import time
import uuid
import wave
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
    return {
        'enabled': DIGITAL_HUMAN_ENABLED,
        'default_mode': DIGITAL_HUMAN_DEFAULT_MODE,
        'output_dir': str(OUTPUT_DIR),
        'tts_audio_dir': str(TTS_AUDIO_DIR),
        'models': {
            'soulx_flashhead_2d': {
                'name': 'SoulX-FlashHead',
                'repo_root': str(FLASHHEAD_ROOT),
                'entry': str(flashhead_entry),
                'repo_found': FLASHHEAD_ROOT.exists(),
                'entry_found': flashhead_entry.exists(),
                'ckpt_dir': str(FLASHHEAD_CKPT_DIR),
                'ckpt_found': FLASHHEAD_CKPT_DIR.exists(),
                'wav2vec_dir': str(FLASHHEAD_WAV2VEC_DIR),
                'wav2vec_found': FLASHHEAD_WAV2VEC_DIR.exists(),
                'default_image': str(FLASHHEAD_DEFAULT_IMAGE),
                'default_image_found': FLASHHEAD_DEFAULT_IMAGE.exists(),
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
        return await clone_2d(req)
    if mode in {'idol_3d', 'idol_3d_clone', '3d_clone'}:
        return await clone_3d(IdolRequest(input_path=req.image_path, timeout_sec=req.timeout_sec))
    if mode in {'emotalk', 'emotalk_3d_drive', '3d_drive'}:
        audio = _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls)
        return await drive_3d(EmotalkRequest(audio_path=str(audio or ''), timeout_sec=req.timeout_sec))
    return _unavailable_response(mode, f'未知数字人模式：{mode}')


@app.post('/vision/clone2d', response_model=VisionResponse)
async def clone_2d(req: VisionRequest) -> VisionResponse:
    mode = 'soulx_flashhead_2d'
    if not DIGITAL_HUMAN_ENABLED:
        return _disabled_response(mode)

    entry = FLASHHEAD_ROOT / 'generate_video.py'
    if not entry.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 代码入口不存在。')
    if not FLASHHEAD_CKPT_DIR.exists() or not FLASHHEAD_WAV2VEC_DIR.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 权重或 wav2vec2 目录未挂载。')

    image_path = Path(req.image_path) if req.image_path else FLASHHEAD_DEFAULT_IMAGE
    audio_path = _resolve_audio_path(req.audio_path, req.audio_url, req.audio_urls)
    if not image_path.exists():
        return _unavailable_response(mode, 'SoulX-FlashHead 需要可访问的参考图片。', {'image_path': str(image_path)})
    if not audio_path:
        return _unavailable_response(mode, 'SoulX-FlashHead 需要 TTS/语音音频文件，当前请求未提供可解析音频。')

    output_path = _output_file('.mp4')
    model_type = req.model_type or FLASHHEAD_MODEL_TYPE
    cmd = [
        'python',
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
