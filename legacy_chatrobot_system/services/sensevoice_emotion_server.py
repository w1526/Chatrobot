"""SenseVoice Small 语音情感（SER）微服务：在 env_main 下与 ASR 并行部署。

依赖：funasr、torch；模型目录需含完整 SenseVoiceSmall 权重（可 modelscope snapshot_download）。
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

from fastapi import FastAPI, File, UploadFile

LOG_PATH = Path('/app/chatrobot_system/logs/sensevoice_emotion.log')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger('sensevoice_emotion')
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_PATH, mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(sh)

_BASE = Path(__file__).resolve().parent.parent
SENSEVOICE_MODEL_DIR = Path(
    os.getenv('SENSEVOICE_MODEL_DIR', str(_BASE / 'models/SenseVoice/iic/SenseVoiceSmall'))
).resolve()

try:
    ASR_MAX_UPLOAD_BYTES = max(1, int(os.getenv('SENSEVOICE_MAX_UPLOAD_BYTES', os.getenv('ASR_MAX_UPLOAD_BYTES', str(25 * 1024 * 1024)))))
except ValueError:
    ASR_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
try:
    ASR_MAX_DURATION_SEC = float(os.getenv('SENSEVOICE_MAX_DURATION_SEC', os.getenv('ASR_MAX_DURATION_SEC', '120')))
except ValueError:
    ASR_MAX_DURATION_SEC = 120.0
ASR_FFMPEG_CONVERT = os.getenv('ASR_FFMPEG_CONVERT', '1').strip().lower() in ('1', 'true', 'yes', 'on')

# SenseVoice 富文本里可能出现的情感标签（与 FunAudioLLM 文档一致，英文大写）
_SER_TOKEN_CANDIDATES = frozenset(
    {
        'NEUTRAL',
        'HAPPY',
        'ANGRY',
        'SAD',
        'FEAR',
        'SURPRISED',
        'DISGUSTED',
        'UNKNOWN',
        'EMO_UNKNOWN',
        'CRY',
        'CALM',
    }
)


def map_sensevoice_to_coarse(raw_tag: str) -> str:
    """将 SenseVoice SER 标签映射为内部粗粒度：negative|positive|neutral|curious。"""
    u = (raw_tag or '').strip().upper()
    if u in ('HAPPY',):
        return 'positive'
    if u in ('ANGRY', 'SAD', 'FEAR', 'DISGUSTED', 'CRY'):
        return 'negative'
    if u in ('NEUTRAL', 'UNKNOWN', 'EMO_UNKNOWN', 'CALM', ''):
        return 'neutral'
    if u == 'SURPRISED':
        return 'neutral'
    return 'neutral'


def _extract_first_ser_token(rich_text: str) -> str:
    """从 SenseVoice 原始 rich 输出中取出首个情感类 <|TAG|>。"""
    s = rich_text or ''
    for m in re.finditer(r'<\|([^|]+)\|>', s):
        tag = m.group(1).strip().upper()
        if tag in _SER_TOKEN_CANDIDATES:
            return tag
    # 若无白名单命中，取第二个 <|...|>（常见顺序：语种|情感|事件|...）
    all_tags = re.findall(r'<\|([^|]+)\|>', s)
    if len(all_tags) >= 2:
        return all_tags[1].strip().upper()
    if all_tags:
        return all_tags[0].strip().upper()
    return ''


def _ffmpeg_ffprobe_paths() -> Tuple[Optional[str], Optional[str]]:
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


def _ffmpeg_available() -> bool:
    ff, _ = _ffmpeg_ffprobe_paths()
    return bool(ff)


def _ffprobe_duration_sec(path: Path) -> Optional[float]:
    _, fp = _ffmpeg_ffprobe_paths()
    if not fp:
        return None
    try:
        r = subprocess.run(
            [fp, '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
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
    ff, _ = _ffmpeg_ffprobe_paths()
    if not ff:
        return False
    try:
        r = subprocess.run(
            [ff, '-y', '-i', str(src), '-ac', '1', '-ar', '16000', '-f', 'wav', str(dst)],
            capture_output=True,
            timeout=120,
        )
        return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def _prepare_audio_file(audio_bytes: bytes) -> tuple[Optional[Path], Optional[str]]:
    if len(audio_bytes) > ASR_MAX_UPLOAD_BYTES:
        return None, f'upload_too_large max_bytes={ASR_MAX_UPLOAD_BYTES}'
    raw = Path(tempfile.mkdtemp(prefix='sv_emotion_in_')) / 'upload.bin'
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


MODEL = None
LOAD_ERROR: Optional[str] = None


def _load_model() -> Any:
    global MODEL, LOAD_ERROR
    if MODEL is not None:
        return MODEL
    try:
        import torch
        from funasr import AutoModel

        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        if not SENSEVOICE_MODEL_DIR.exists():
            LOAD_ERROR = f'model_dir_missing:{SENSEVOICE_MODEL_DIR}'
            logger.error(LOAD_ERROR)
            return None
        # 无 VAD 的短音频推理，降低首包延迟；长音频仍由上游限制时长
        MODEL = AutoModel(
            model=str(SENSEVOICE_MODEL_DIR),
            trust_remote_code=True,
            device=device,
        )
        LOAD_ERROR = None
        logger.info('sensevoice loaded dir=%s device=%s', SENSEVOICE_MODEL_DIR, device)
        return MODEL
    except Exception as e:
        LOAD_ERROR = str(e)
        logger.exception('sensevoice load failed: %s', e)
        return None


app = FastAPI(title='SenseVoice Emotion (SER)')


@app.on_event('startup')
def startup_event() -> None:
    _load_model()


@app.get('/health')
def health() -> dict[str, Any]:
    return {
        'ok': MODEL is not None,
        'model_dir': str(SENSEVOICE_MODEL_DIR),
        'error': LOAD_ERROR,
        'python_executable': sys.executable,
    }


@app.post('/emotion/sensevoice')
async def emotion_sensevoice(file: UploadFile = File(...)) -> dict[str, Any]:
    """上传与 ASR 相同格式的音频，返回 SenseVoice SER 粗粒度情绪。"""
    m = _load_model()
    if m is None:
        return {
            'ok': False,
            'emotion_raw': '',
            'emotion_coarse': 'neutral',
            'error': LOAD_ERROR or 'model_not_loaded',
        }

    audio_bytes = await file.read()
    audio_path, prep_err = _prepare_audio_file(audio_bytes)
    if prep_err or audio_path is None:
        return {'ok': False, 'emotion_raw': '', 'emotion_coarse': 'neutral', 'error': prep_err or 'prepare_failed'}

    try:
        res = m.generate(
            input=str(audio_path),
            cache={},
            language='auto',
            use_itn=False,
        )
        raw_text = ''
        if isinstance(res, list) and res and isinstance(res[0], dict):
            raw_text = str(res[0].get('text', '') or '')
        ser = _extract_first_ser_token(raw_text)
        coarse = map_sensevoice_to_coarse(ser)
        logger.info('sensevoice ser raw_tag=%s coarse=%s text_snip=%s', ser, coarse, raw_text[:120])
        return {
            'ok': True,
            'emotion_raw': ser or raw_text[:200],
            'emotion_coarse': coarse,
            'error': None,
        }
    except Exception as e:
        logger.exception('sensevoice generate failed: %s', e)
        return {'ok': False, 'emotion_raw': '', 'emotion_coarse': 'neutral', 'error': str(e)}
    finally:
        _cleanup_audio_workdir(audio_path)
