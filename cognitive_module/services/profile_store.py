"""Voice and digital-human profile asset storage.

This module owns the local JSON metadata and runtime file validation for user
provided TTS voice references and digital-human face images.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

logger = logging.getLogger('chat_api')

TTS_ENABLED = os.getenv('TTS_ENABLED', os.getenv('CHATROBOT_TTS_ENABLED', '1')).strip().lower() in ('1', 'true', 'yes', 'on', '开')
VOICE_CLONE_ENABLED = TTS_ENABLED and os.getenv('VOICE_CLONE_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
VOICE_CLONE_DIR = Path(os.getenv('VOICE_CLONE_DIR', '/app/data/voice_clone'))
MAX_REFERENCE_AUDIO_SIZE_MB = max(1, int(os.getenv('MAX_REFERENCE_AUDIO_SIZE_MB', '20')))
MAX_REFERENCE_AUDIO_DURATION_SEC = max(3.0, float(os.getenv('MAX_REFERENCE_AUDIO_DURATION_SEC', '30')))
VOICE_CLONE_NATIVE_EXTS = {'.wav', '.mp3', '.flac', '.m4a'}
VOICE_CLONE_TRANSCODE_EXTS = {'.webm', '.ogg', '.mp4'}
VOICE_CLONE_EXTS = VOICE_CLONE_NATIVE_EXTS | VOICE_CLONE_TRANSCODE_EXTS
DIGITAL_HUMAN_FACE_DIR = Path(os.getenv('DIGITAL_HUMAN_FACE_DIR', '/app/digital_human_faces'))
MAX_DIGITAL_HUMAN_FACE_SIZE_MB = max(1, int(os.getenv('MAX_DIGITAL_HUMAN_FACE_SIZE_MB', '8')))
DIGITAL_HUMAN_FACE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
TZ_NAME = os.getenv('TZ', 'Asia/Shanghai')
SINGLE_USER_MODE = os.getenv('SINGLE_USER_MODE', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
PRIMARY_USER_ID = os.getenv('PRIMARY_USER_ID', '').strip()


def _app_timezone() -> ZoneInfo:
    try:
        return ZoneInfo(TZ_NAME)
    except Exception:
        return ZoneInfo('UTC')


def resolve_session_id(raw_session_id: Optional[str]) -> str:
    if SINGLE_USER_MODE:
        if not PRIMARY_USER_ID:
            raise RuntimeError('PRIMARY_USER_ID is required when SINGLE_USER_MODE=true')
        return PRIMARY_USER_ID
    sid = (raw_session_id or '').strip()
    return sid or 'default'


VOICE_PROFILES_PATH = VOICE_CLONE_DIR / 'voice_profiles.json'
VOICE_PROFILES: Dict[str, Dict[str, Any]] = {}
SESSION_VOICE_IDS: Dict[str, str] = {}
VOICE_PROFILE_LOCK = threading.Lock()
DIGITAL_HUMAN_FACE_PROFILES_PATH = DIGITAL_HUMAN_FACE_DIR / 'face_profiles.json'
DIGITAL_HUMAN_FACE_PROFILES: Dict[str, Dict[str, Any]] = {}
SESSION_DIGITAL_HUMAN_FACE_IDS: Dict[str, str] = {}
DIGITAL_HUMAN_FACE_LOCK = threading.Lock()


def _load_voice_profiles() -> None:
    global VOICE_PROFILES, SESSION_VOICE_IDS
    try:
        if VOICE_PROFILES_PATH.exists():
            data = json.loads(VOICE_PROFILES_PATH.read_text(encoding='utf-8'))
            VOICE_PROFILES.clear()
            VOICE_PROFILES.update(dict(data.get('profiles') or {}))
            SESSION_VOICE_IDS.clear()
            SESSION_VOICE_IDS.update({str(k): str(v) for k, v in (data.get('sessions') or {}).items() if v})
    except Exception as exc:
        logger.warning('voice profile metadata load failed: %s', exc)
        VOICE_PROFILES.clear()
        SESSION_VOICE_IDS.clear()


def _persist_voice_profiles() -> None:
    try:
        VOICE_CLONE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {'profiles': VOICE_PROFILES, 'sessions': SESSION_VOICE_IDS}
        VOICE_PROFILES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as exc:
        logger.warning('voice profile metadata persist failed: %s', exc)


def _resolve_executable(binary_name: str, env_var: str) -> Optional[str]:
    explicit = os.getenv(env_var, '').strip()
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.is_file():
            return str(candidate)
    try:
        py_bin = Path(sys.executable).resolve().parent
        sibling = py_bin / binary_name
        if sibling.is_file():
            return str(sibling)
    except Exception:
        pass
    return shutil.which(binary_name)


def _ffmpeg_ffprobe_paths() -> tuple[Optional[str], Optional[str]]:
    return _resolve_executable('ffmpeg', 'FFMPEG_PATH'), _resolve_executable('ffprobe', 'FFPROBE_PATH')


def voice_reference_audio_runtime_status() -> Dict[str, Any]:
    ffmpeg, ffprobe = _ffmpeg_ffprobe_paths()
    return {
        'enabled': VOICE_CLONE_ENABLED,
        'supported_exts': sorted(VOICE_CLONE_EXTS),
        'transcode_exts': sorted(VOICE_CLONE_TRANSCODE_EXTS),
        'dependencies': {
            'ffmpeg': {'ok': bool(ffmpeg), 'path': ffmpeg or ''},
            'ffprobe': {'ok': bool(ffprobe), 'path': ffprobe or ''},
        },
    }


def _ffprobe_duration_sec(path: Path) -> Optional[float]:
    try:
        with wave.open(str(path), 'rb') as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            if rate > 0:
                return round(frames / float(rate), 3)
    except Exception:
        pass
    _, ffprobe = _ffmpeg_ffprobe_paths()
    if not ffprobe:
        return None
    try:
        res = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', str(path)],
            capture_output=True,
            timeout=8,
        )
        if res.returncode == 0:
            raw = (res.stdout or b'').decode('utf-8', errors='ignore').strip()
            return round(float(raw), 3)
    except Exception:
        return None
    return None


def validate_reference_audio(filename: str, size_bytes: int, duration_sec: Optional[float] = None) -> None:
    ext = Path(filename or '').suffix.lower()
    if ext not in VOICE_CLONE_EXTS:
        raise ValueError(f'unsupported_audio_format: only wav/mp3/flac/m4a/webm/ogg/mp4 are supported, got {ext or "none"}')
    max_bytes = MAX_REFERENCE_AUDIO_SIZE_MB * 1024 * 1024
    if size_bytes <= 0:
        raise ValueError('empty_reference_audio')
    if size_bytes > max_bytes:
        raise ValueError(f'reference_audio_too_large: max {MAX_REFERENCE_AUDIO_SIZE_MB}MB')
    if duration_sec is not None and duration_sec > MAX_REFERENCE_AUDIO_DURATION_SEC:
        raise ValueError(f'reference_audio_too_long: max {MAX_REFERENCE_AUDIO_DURATION_SEC:g}s')


def _transcode_reference_audio(source_path: Path, output_path: Path) -> None:
    ffmpeg, _ = _ffmpeg_ffprobe_paths()
    if not ffmpeg:
        raise RuntimeError('reference_audio_transcode_unavailable: ffmpeg not found')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = subprocess.run(
            [
                ffmpeg,
                '-y',
                '-i',
                str(source_path),
                '-ac',
                '1',
                '-ar',
                '16000',
                str(output_path),
            ],
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('reference_audio_transcode_timeout') from exc
    if res.returncode != 0:
        stderr = (res.stderr or b'').decode('utf-8', errors='ignore').strip()
        raise RuntimeError(f'reference_audio_transcode_failed: {stderr[:200] or res.returncode}')
    if not output_path.exists() or output_path.stat().st_size <= 0:
        raise RuntimeError('reference_audio_transcode_failed: empty output')


def save_voice_profile(
    session_id: str,
    audio_bytes: bytes,
    filename: str,
    content_type: str = '',
    ref_text: str = '',
) -> Dict[str, Any]:
    if not VOICE_CLONE_ENABLED:
        raise ValueError('voice_clone_disabled')
    sid = resolve_session_id(session_id)
    validate_reference_audio(filename, len(audio_bytes))
    VOICE_CLONE_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or '').suffix.lower()
    voice_id = f'{sid}_{int(time.time())}_{uuid4().hex[:10]}'
    source_format = ext or ''
    transcoded = ext in VOICE_CLONE_TRANSCODE_EXTS
    upload_path = VOICE_CLONE_DIR / f'{voice_id}{ext}'
    upload_path.write_bytes(audio_bytes)
    path = upload_path
    if transcoded:
        path = VOICE_CLONE_DIR / f'{voice_id}.wav'
        _transcode_reference_audio(upload_path, path)
        try:
            upload_path.unlink(missing_ok=True)
        except Exception:
            pass
    duration_sec = _ffprobe_duration_sec(path)
    try:
        validate_reference_audio(filename, len(audio_bytes), duration_sec)
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    profile = {
        'voice_id': voice_id,
        'session_id': sid,
        'reference_audio_path': str(path),
        'filename': filename or path.name,
        'content_type': content_type or '',
        'size_bytes': len(audio_bytes),
        'duration_sec': duration_sec,
        'ref_text': ref_text or '',
        'source_format': source_format,
        'stored_format': path.suffix.lower(),
        'transcoded': transcoded,
        'uploaded_at': datetime.now(_app_timezone()).isoformat(),
        'enabled': True,
    }
    with VOICE_PROFILE_LOCK:
        VOICE_PROFILES[voice_id] = profile
        SESSION_VOICE_IDS[sid] = voice_id
        _persist_voice_profiles()
    return dict(profile)


def reset_voice_profile(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with VOICE_PROFILE_LOCK:
        previous = SESSION_VOICE_IDS.pop(sid, '')
        _persist_voice_profiles()
    return {'ok': True, 'session_id': sid, 'voice_clone_enabled': False, 'previous_voice_id': previous}


def get_voice_status(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with VOICE_PROFILE_LOCK:
        voice_id = SESSION_VOICE_IDS.get(sid, '')
        profile = dict(VOICE_PROFILES.get(voice_id, {})) if voice_id else {}
    active = bool(VOICE_CLONE_ENABLED and voice_id and profile and Path(profile.get('reference_audio_path', '')).exists())
    if not active:
        return {
            'ok': True,
            'session_id': sid,
            'voice_clone_enabled': False,
            'voice_id': '',
            'profile': {},
            'clone_available': VOICE_CLONE_ENABLED,
        }
    return {
        'ok': True,
        'session_id': sid,
        'voice_clone_enabled': True,
        'voice_id': voice_id,
        'profile': profile,
        'clone_available': VOICE_CLONE_ENABLED,
    }


def get_active_voice_profile(session_id: str) -> Optional[Dict[str, Any]]:
    status = get_voice_status(session_id)
    if status.get('voice_clone_enabled'):
        return dict(status.get('profile') or {})
    return None


def _load_digital_human_faces() -> None:
    global DIGITAL_HUMAN_FACE_PROFILES, SESSION_DIGITAL_HUMAN_FACE_IDS
    try:
        if DIGITAL_HUMAN_FACE_PROFILES_PATH.exists():
            data = json.loads(DIGITAL_HUMAN_FACE_PROFILES_PATH.read_text(encoding='utf-8'))
            DIGITAL_HUMAN_FACE_PROFILES.clear()
            DIGITAL_HUMAN_FACE_PROFILES.update(dict(data.get('profiles') or {}))
            SESSION_DIGITAL_HUMAN_FACE_IDS.clear()
            SESSION_DIGITAL_HUMAN_FACE_IDS.update({
                str(k): str(v) for k, v in (data.get('sessions') or {}).items() if v
            })
    except Exception as exc:
        logger.warning('digital human face metadata load failed: %s', exc)
        DIGITAL_HUMAN_FACE_PROFILES.clear()
        SESSION_DIGITAL_HUMAN_FACE_IDS.clear()


def _persist_digital_human_faces() -> None:
    try:
        DIGITAL_HUMAN_FACE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {'profiles': DIGITAL_HUMAN_FACE_PROFILES, 'sessions': SESSION_DIGITAL_HUMAN_FACE_IDS}
        DIGITAL_HUMAN_FACE_PROFILES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as exc:
        logger.warning('digital human face metadata persist failed: %s', exc)


def _detect_image_ext(image_bytes: bytes, filename: str = '') -> str:
    ext = Path(filename or '').suffix.lower()
    if ext == '.jpg':
        ext = '.jpeg'
    if image_bytes.startswith(b'\xff\xd8\xff'):
        return '.jpeg'
    if image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
        return '.webp'
    if ext in DIGITAL_HUMAN_FACE_EXTS:
        return ext
    return ''


def validate_digital_human_face(filename: str, content_type: str, image_bytes: bytes) -> str:
    max_bytes = MAX_DIGITAL_HUMAN_FACE_SIZE_MB * 1024 * 1024
    if not image_bytes:
        raise ValueError('empty_face_image')
    if len(image_bytes) > max_bytes:
        raise ValueError(f'face_image_too_large: max {MAX_DIGITAL_HUMAN_FACE_SIZE_MB}MB')
    ext = _detect_image_ext(image_bytes, filename)
    if ext not in DIGITAL_HUMAN_FACE_EXTS:
        raise ValueError('unsupported_face_image_format: only jpg/png/webp are supported')
    normalized_content_type = str(content_type or '').lower().split(';', 1)[0].strip()
    if normalized_content_type and not normalized_content_type.startswith('image/') and normalized_content_type not in {'application/octet-stream', 'binary/octet-stream'}:
        raise ValueError('unsupported_face_image_content_type')
    return '.jpg' if ext == '.jpeg' else ext


def save_digital_human_face_profile(
    session_id: str,
    image_bytes: bytes,
    filename: str,
    content_type: str = '',
) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    ext = validate_digital_human_face(filename, content_type, image_bytes)
    DIGITAL_HUMAN_FACE_DIR.mkdir(parents=True, exist_ok=True)
    face_id = f'{sid}_{int(time.time())}_{uuid4().hex[:10]}'
    path = DIGITAL_HUMAN_FACE_DIR / f'{face_id}{ext}'
    path.write_bytes(image_bytes)
    profile = {
        'face_id': face_id,
        'session_id': sid,
        'reference_image_path': str(path),
        'filename': filename or path.name,
        'content_type': content_type or f'image/{ext.lstrip(".")}',
        'size_bytes': len(image_bytes),
        'uploaded_at': datetime.now(_app_timezone()).isoformat(),
        'enabled': True,
        'image_url': f'/api/digital-human/face/file/{face_id}',
    }
    with DIGITAL_HUMAN_FACE_LOCK:
        DIGITAL_HUMAN_FACE_PROFILES[face_id] = profile
        SESSION_DIGITAL_HUMAN_FACE_IDS[sid] = face_id
        _persist_digital_human_faces()
    return dict(profile)


def reset_digital_human_face_profile(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with DIGITAL_HUMAN_FACE_LOCK:
        previous = SESSION_DIGITAL_HUMAN_FACE_IDS.pop(sid, '')
        _persist_digital_human_faces()
    return {'ok': True, 'session_id': sid, 'custom_face_enabled': False, 'previous_face_id': previous}


def get_digital_human_face_status(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with DIGITAL_HUMAN_FACE_LOCK:
        face_id = SESSION_DIGITAL_HUMAN_FACE_IDS.get(sid, '')
        profile = dict(DIGITAL_HUMAN_FACE_PROFILES.get(face_id, {})) if face_id else {}
    active = bool(face_id and profile and Path(profile.get('reference_image_path', '')).exists())
    if not active:
        return {'ok': True, 'session_id': sid, 'custom_face_enabled': False, 'face_id': '', 'profile': {}}
    profile['image_url'] = f'/api/digital-human/face/file/{face_id}'
    return {'ok': True, 'session_id': sid, 'custom_face_enabled': True, 'face_id': face_id, 'profile': profile}


def get_active_digital_human_face(session_id: str) -> Optional[Dict[str, Any]]:
    status = get_digital_human_face_status(session_id)
    if status.get('custom_face_enabled'):
        return dict(status.get('profile') or {})
    return None
