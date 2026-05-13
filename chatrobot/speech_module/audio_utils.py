"""Audio session helpers and ASR text normalization."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict

try:
    from cognitive_module.config import AUDIO_CHUNK_MAX_BYTES
except Exception:
    from config import AUDIO_CHUNK_MAX_BYTES
try:
    from cognitive_module.common import resolve_session_id
except Exception:
    from common import resolve_session_id
try:
    from record.logging_utils import logger
except Exception:
    from logging_utils import logger

audio_sessions: Dict[str, Dict[str, Any]] = {}
AUDIO_SESSION_LOCK = threading.Lock()
_SICHUAN_LEXICON: Dict[str, str] = {}
_LEXICON_LOAD_ATTEMPTED = False


def _audio_multipart_file(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
) -> tuple[str, bytes, str]:
    safe_name = (filename or '').strip() or 'audio.webm'
    safe_type = (content_type or '').strip() or 'application/octet-stream'
    return safe_name, audio_bytes, safe_type

def _load_sichuan_lexicon() -> Dict[str, str]:
    """从 data/sichuan_lexicon.json 加载方言词→通用书面映射（失败则空）。"""
    global _SICHUAN_LEXICON, _LEXICON_LOAD_ATTEMPTED
    if _LEXICON_LOAD_ATTEMPTED:
        return _SICHUAN_LEXICON
    _LEXICON_LOAD_ATTEMPTED = True
    candidates = [
        Path('/app/data/sichuan_lexicon.json'),
        Path(__file__).resolve().parent / 'data' / 'sichuan_lexicon.json',
        Path(__file__).resolve().parent.parent / 'cognitive_module' / 'data' / 'sichuan_lexicon.json',
    ]
    p = next((it for it in candidates if it.exists()), candidates[0])
    try:
        if p.exists():
            raw = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                _SICHUAN_LEXICON = {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}
    except Exception as e:
        logger.warning('sichuan lexicon load failed: %s', e)
    return _SICHUAN_LEXICON


def normalize_asr_text(text: str) -> str:
    """ASR 后处理：去特殊标记、空白规整、重复标点压缩、可选四川话词典替换。"""
    t = re.sub(r'<\|[^>]+\|>', '', text or '').strip()
    t = re.sub(r'\s+', ' ', t)
    t = re.sub(r'([，。！？；：、])\1+', r'\1', t)
    # 过长的语气叠字略收（不影响语义过多）
    t = re.sub(r'(啊|呀|哦|嗯|嘛){3,}', r'\1\1', t)
    lex = _load_sichuan_lexicon()
    if lex:
        for key in sorted(lex.keys(), key=len, reverse=True):
            if key in t:
                t = t.replace(key, lex[key])
    return t.strip()


def merge_incremental_transcript(session_id: str, new_text: str, is_final: bool = False) -> str:
    """VAD流式支持：累积ASR分片文本，返回当前完整user_text。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        if sid not in audio_sessions:
            audio_sessions[sid] = {'accum_text': '', 'chunks': [], 'finalized': False}
        sess = audio_sessions[sid]
        if sess.get('finalized', False):
            return sess.get('accum_text', new_text)

        if new_text and new_text.strip():
            # 简单去重合并（避免重复短语）
            current = sess.get('accum_text', '').strip()
            if not current or not new_text.strip().startswith(current[-min(20, len(current)):]):
                sess['accum_text'] = (current + ' ' + new_text.strip()).strip()
            else:
                sess['accum_text'] = new_text.strip()

        sess['chunks'].append(new_text)
        if is_final:
            sess['finalized'] = True
            logger.info('audio session %s finalized with text: %s', sid, sess['accum_text'][:80])

        return sess['accum_text']


def collect_audio_chunk_bytes(session_id: str, audio_bytes: bytes, is_final: bool = False) -> tuple[bool, bytes, int]:
    """缓存前端分片音频；final 到达时返回合并后的完整音频。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        if sid not in audio_sessions:
            audio_sessions[sid] = {'accum_text': '', 'chunks': [], 'finalized': False}
        sess = audio_sessions[sid]
        parts = sess.setdefault('audio_bytes_chunks', [])
        if audio_bytes:
            parts.append(audio_bytes)
        total = sum(len(part) for part in parts)
        if total > AUDIO_CHUNK_MAX_BYTES:
            audio_sessions.pop(sid, None)
            raise ValueError(f'audio_chunk_too_large: {total} bytes')
        if not is_final:
            return False, b'', total
        return True, b''.join(parts), total


def clear_audio_session(session_id: str):
    """清理会话状态（对话结束后）。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        audio_sessions.pop(sid, None)
