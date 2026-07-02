"""ASR 微服务。

职责：
- 启动时加载 Qwen3-ASR-0.6B 模型（本地优先，远端兜底）。
- 提供健康检查接口和语音转写接口。
- 可选：ffmpeg 统一转为 16kHz 单声道 WAV；上传大小/时长限制。
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from fastapi import FastAPI, File, UploadFile

LOG_PATH = Path('logs/asr_service.log')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
QWEN_ASR_MODEL_DIR = Path('models/Qwen3-ASR-0.6B')
QWEN_ASR_MODEL_ID = os.getenv('ASR_MODEL_ID', 'Qwen/Qwen3-ASR-0.6B')
ACTIVE_BACKEND_NAME = 'qwen3_asr'

ASR_LANGUAGE_RAW = os.getenv('ASR_LANGUAGE', '').strip()
ASR_LANGUAGE: Optional[str] = ASR_LANGUAGE_RAW if ASR_LANGUAGE_RAW else None
try:
    ASR_MAX_UPLOAD_BYTES = max(1, int(os.getenv('ASR_MAX_UPLOAD_BYTES', str(25 * 1024 * 1024))))
except ValueError:
    ASR_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
try:
    ASR_MAX_DURATION_SEC = float(os.getenv('ASR_MAX_DURATION_SEC', '120'))
except ValueError:
    ASR_MAX_DURATION_SEC = 120.0
ASR_FFMPEG_CONVERT = os.getenv('ASR_FFMPEG_CONVERT', '1').strip().lower() in ('1', 'true', 'yes', 'on')


def _ffmpeg_ffprobe_paths() -> Tuple[Optional[str], Optional[str]]:
    """解析 ffmpeg/ffprobe 可执行路径。

    顺序：环境变量 FFMPEG_PATH / FFPROBE_PATH → 与 sys.executable 同目录（conda env 的 bin）→ PATH。
    ASR 由 env_main 的 Python 启动时，conda-forge 安装的 ffmpeg 通常在 envs/env_main/bin 下。
    """
    e_ff = os.getenv('FFMPEG_PATH', '').strip()
    e_fp = os.getenv('FFPROBE_PATH', '').strip()
    if e_ff:
        ff = e_ff
        if e_fp:
            return ff, e_fp
        sibling = Path(ff).resolve().parent / 'ffprobe'
        return ff, str(sibling) if sibling.is_file() else shutil.which('ffprobe')

    py_bin = Path(sys.executable).resolve().parent
    cand_ff = py_bin / 'ffmpeg'
    cand_fp = py_bin / 'ffprobe'
    if cand_ff.is_file():
        fp = str(cand_fp) if cand_fp.is_file() else shutil.which('ffprobe')
        return str(cand_ff), fp

    return shutil.which('ffmpeg'), shutil.which('ffprobe')


class LastNFileHandler(logging.FileHandler):
    """仅保留日志文件末尾最近 N 行，避免容器内日志无限增长。"""

    def __init__(self, filename: Path, n: int = 3, **kwargs):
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
                    f.writelines(lines[-self._keep_n :])
        except Exception:
            pass


def _build_logger() -> logging.Logger:
    """初始化服务日志器。

    约束：
    - 避免重复挂载 handler（例如热重载场景）。
    - 文件日志仅保留最近 3 行；同时输出到 stdout，便于容器排障。
    """
    service_logger = logging.getLogger('asr_service')
    service_logger.setLevel(logging.INFO)
    if service_logger.handlers:
        return service_logger

    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    file_handler = LastNFileHandler(LOG_PATH, n=3, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    service_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    service_logger.addHandler(stream_handler)
    return service_logger


def _resolve_model_target() -> str:
    """优先使用本地模型目录；目录不可用时回退到模型 ID。"""
    if QWEN_ASR_MODEL_DIR.exists() and any(QWEN_ASR_MODEL_DIR.iterdir()):
        return str(QWEN_ASR_MODEL_DIR)
    return QWEN_ASR_MODEL_ID


def _build_model_kwargs() -> dict[str, Any]:
    """根据运行设备生成模型加载参数。"""
    model_kwargs: dict[str, Any] = {
        'max_inference_batch_size': 8,
        'max_new_tokens': 256,
    }
    if torch.cuda.is_available():
        model_kwargs.update({'dtype': torch.bfloat16, 'device_map': 'cuda:0'})
    else:
        model_kwargs.update({'dtype': torch.float32, 'device_map': 'cpu'})
    return model_kwargs


def _ffmpeg_available() -> bool:
    ff, _ = _ffmpeg_ffprobe_paths()
    return bool(ff)


def _ffprobe_duration_sec(path: Path) -> Optional[float]:
    """返回音频时长（秒）；不可用则 None。"""
    _, fp = _ffmpeg_ffprobe_paths()
    if not fp:
        return None
    try:
        r = subprocess.run(
            [
                fp,
                '-v',
                'error',
                '-show_entries',
                'format=duration',
                '-of',
                'default=noprint_wrappers=1:nokey=1',
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode != 0 or not (r.stdout or '').strip():
            return None
        return float((r.stdout or '').strip())
    except (ValueError, subprocess.TimeoutExpired, OSError):
        return None


def _convert_to_wav_16k_mono(src: Path, dst: Path) -> bool:
    """用 ffmpeg 转为 16kHz 单声道 WAV。"""
    ff, _ = _ffmpeg_ffprobe_paths()
    if not ff:
        return False
    try:
        r = subprocess.run(
            [
                ff,
                '-y',
                '-i',
                str(src),
                '-ac',
                '1',
                '-ar',
                '16000',
                '-f',
                'wav',
                str(dst),
            ],
            capture_output=True,
            timeout=120,
        )
        return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _prepare_audio_file(audio_bytes: bytes) -> tuple[Optional[Path], Optional[str]]:
    """将上传字节落盘并尽量转为标准 WAV；返回 (路径, 错误信息)。"""
    if len(audio_bytes) > ASR_MAX_UPLOAD_BYTES:
        return None, f'upload_too_large max_bytes={ASR_MAX_UPLOAD_BYTES}'

    suffix_in = '.bin'
    raw = Path(tempfile.mkdtemp(prefix='asr_in_')) / f'upload{suffix_in}'
    raw.write_bytes(audio_bytes)

    use_ffmpeg = ASR_FFMPEG_CONVERT and _ffmpeg_available()
    if use_ffmpeg:
        wav = raw.parent / 'converted.wav'
        if _convert_to_wav_16k_mono(raw, wav):
            dur = _ffprobe_duration_sec(wav)
            if dur is not None and dur > ASR_MAX_DURATION_SEC:
                wav.unlink(missing_ok=True)
                raw.unlink(missing_ok=True)
                try:
                    raw.parent.rmdir()
                except OSError:
                    pass
                return None, f'audio_too_long max_sec={ASR_MAX_DURATION_SEC}'
            raw.unlink(missing_ok=True)
            return wav, None
        logger.warning('ffmpeg convert failed, fallback to raw bytes as wav')

    # 无 ffmpeg 或转码失败：沿用原字节，扩展名 wav（与旧行为一致）
    legacy = raw.parent / 'legacy.wav'
    legacy.write_bytes(audio_bytes)
    raw.unlink(missing_ok=True)
    dur = _ffprobe_duration_sec(legacy)
    if dur is not None and dur > ASR_MAX_DURATION_SEC:
        legacy.unlink(missing_ok=True)
        try:
            legacy.parent.rmdir()
        except OSError:
            pass
        return None, f'audio_too_long max_sec={ASR_MAX_DURATION_SEC}'
    return legacy, None


def _cleanup_audio_workdir(audio_path: Path) -> None:
    parent = audio_path.parent
    audio_path.unlink(missing_ok=True)
    try:
        parent.rmdir()
    except OSError:
        pass


def _extract_text(results: Any) -> str:
    """从 `MODEL.transcribe` 返回值中提取首条文本。

    当前 qwen_asr 一般返回列表，首元素可能包含 `text` 属性。
    """
    if isinstance(results, list) and results:
        first = results[0]
        return str(getattr(first, 'text', '') or '').strip()
    return ''


logger = _build_logger()

app = FastAPI(title='ASR Service')
MODEL = None
LOAD_ERROR = None
ACTIVE_BACKEND = None
ACTIVE_TARGET = None


@app.on_event('startup')
def startup_event() -> None:
    """服务启动时加载模型并记录初始化结果。
    导入移到函数内以避免顶层依赖冲突导致 uvicorn 无法启动。
    """
    global MODEL, LOAD_ERROR, ACTIVE_BACKEND, ACTIVE_TARGET
    try:
        # 动态导入，避免顶层 ModuleNotFoundError 或版本冲突
        from qwen_asr import Qwen3ASRModel
        target = _resolve_model_target()
        model_kwargs = _build_model_kwargs()
        MODEL = Qwen3ASRModel.from_pretrained(target, **model_kwargs)
        ACTIVE_BACKEND = ACTIVE_BACKEND_NAME
        ACTIVE_TARGET = target
        LOAD_ERROR = None
        ff_bin, fp_bin = _ffmpeg_ffprobe_paths()
        logger.info(
            'asr backend active=%s target=%s python=%s ffmpeg=%s ffprobe=%s',
            ACTIVE_BACKEND,
            ACTIVE_TARGET,
            sys.executable,
            ff_bin,
            fp_bin,
        )
    except Exception as e:
        MODEL = None
        ACTIVE_BACKEND = None
        ACTIVE_TARGET = None
        LOAD_ERROR = str(e)
        logger.exception('asr model load failed: %s', e)
        logger.info('提示：若出现版本冲突，可尝试创建独立 conda 环境并 pip install qwen-asr[transformers]')


@app.get('/health')
def health() -> dict[str, Any]:
    """模型是否就绪及加载错误信息。"""
    ff_bin, fp_bin = _ffmpeg_ffprobe_paths()
    return {
        'ok': MODEL is not None,
        'backend': ACTIVE_BACKEND,
        'model_target': ACTIVE_TARGET,
        'error': LOAD_ERROR,
        'python_executable': sys.executable,
        'ffmpeg': bool(ff_bin),
        'ffmpeg_path': ff_bin,
        'ffprobe_path': fp_bin,
        'asr_max_upload_bytes': ASR_MAX_UPLOAD_BYTES,
        'asr_max_duration_sec': ASR_MAX_DURATION_SEC,
        'asr_language': ASR_LANGUAGE,
    }


@app.post('/asr/transcribe')
async def transcribe(file: UploadFile = File(...)) -> dict[str, Any]:
    """接收音频文件并调用模型转写。

    处理流程：
    1) 校验大小；可选 ffmpeg 转为 16k 单声道 WAV。
    2) 调用 `MODEL.transcribe` 获取识别结果。
    3) 清理临时目录并返回统一响应结构。
    """
    if MODEL is None:
        return {'ok': False, 'text': '', 'error': LOAD_ERROR or 'model_not_loaded'}

    audio_bytes = await file.read()
    audio_path, prep_err = _prepare_audio_file(audio_bytes)
    if prep_err or audio_path is None:
        logger.warning('asr prepare failed: %s bytes=%s', prep_err, len(audio_bytes))
        return {'ok': False, 'text': '', 'error': prep_err or 'prepare_failed'}

    try:
        transcribe_kw: dict[str, Any] = {'audio': str(audio_path)}
        if ASR_LANGUAGE is not None:
            transcribe_kw['language'] = ASR_LANGUAGE
        try:
            results = MODEL.transcribe(**transcribe_kw)
        except TypeError:
            # 部分版本不支持 language 参数
            results = MODEL.transcribe(audio=str(audio_path))
        text = _extract_text(results)
        logger.info(
            'asr ok bytes_in=%s text_len=%s ffmpeg=%s lang=%s snip=%s',
            len(audio_bytes),
            len(text),
            ASR_FFMPEG_CONVERT and _ffmpeg_available(),
            ASR_LANGUAGE,
            text[:120],
        )
        return {
            'ok': True,
            'text': text,
            'audio_bytes': len(audio_bytes),
            'model_target': ACTIVE_TARGET,
        }
    except Exception as e:
        logger.exception('asr failed: %s', e)
        return {'ok': False, 'text': '', 'error': str(e)}
    finally:
        _cleanup_audio_workdir(audio_path)
