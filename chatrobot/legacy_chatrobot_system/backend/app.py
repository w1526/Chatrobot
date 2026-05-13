"""聊天机器人主 API：LangGraph 编排、Tavily 检索、情绪（仅内部）、对接 ASR/LLM。"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import operator
import os
import socket
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from zoneinfo import ZoneInfo
from typing import Annotated, Any, Dict, Iterator, List, NamedTuple, Optional, Protocol, Tuple, TypedDict

import requests
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.graph import END, StateGraph
try:
    from mem0 import Memory  # type: ignore
except Exception:
    Memory = None

LOG_PATH = Path('/app/chatrobot_system/logs/chat_api.log')
SEARCH_LOG_PATH = Path('/app/chatrobot_system/logs/search_pipeline.log')
NODE_TIMING_LOG_PATH = Path('/app/chatrobot_system/logs/node_timing.log')
MEMORY_RETRIEVAL_LOG_PATH = Path('/app/chatrobot_system/logs/memory_retrieval.log')
STATUS_PATH = Path('/app/chatrobot_system/runtime/service_status.json')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
SEARCH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
NODE_TIMING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
MEMORY_RETRIEVAL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger('chat_api')
logger.setLevel(logging.INFO)


class LastNFileHandler(logging.FileHandler):
    """仅保留文件末尾最近 N 条日志记录。"""

    def __init__(self, filename: Path, n: int = 3, **kwargs):
        self._keep_n = max(1, n)
        super().__init__(filename, **kwargs)

    def emit(self, record):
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


if not logger.handlers:
    fh = LastNFileHandler(LOG_PATH, n=3, mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(sh)

LLM_URL = os.getenv('LLM_SERVICE_URL', 'http://127.0.0.1:8000')
ASR_URL = os.getenv('ASR_SERVICE_URL', 'http://127.0.0.1:8001')
SENSEVOICE_EMOTION_URL = os.getenv('SENSEVOICE_EMOTION_URL', 'http://127.0.0.1:8002').strip().rstrip('/')
try:
    SENSEVOICE_EMOTION_TIMEOUT = max(5, int(os.getenv('SENSEVOICE_EMOTION_TIMEOUT', '120')))
except ValueError:
    SENSEVOICE_EMOTION_TIMEOUT = 120
# true：ASR 与 SenseVoice 情绪并行 HTTP（流程图对齐）；false：先 ASR 后情绪，显存紧张时优先 ASR 线路
CHAT_AUDIO_ASR_EMOTION_PARALLEL = os.getenv('CHAT_AUDIO_ASR_EMOTION_PARALLEL', '1').strip().lower() in (
    '1',
    'true',
    'yes',
    'on',
)
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY', '').strip()
_TAVILY_DEPTH_RAW = os.getenv('TAVILY_SEARCH_DEPTH', 'basic').strip().lower()
TAVILY_SEARCH_DEPTH = _TAVILY_DEPTH_RAW if _TAVILY_DEPTH_RAW in ('basic', 'advanced') else 'basic'
TAVILY_MAX_RESULTS = max(1, min(10, int(os.getenv('TAVILY_MAX_RESULTS', '3'))))
TAVILY_HTTP_TIMEOUT = max(5, int(os.getenv('TAVILY_HTTP_TIMEOUT', '20')))
MEM0_WRITE_ASYNC = os.getenv('MEM0_WRITE_ASYNC', '').strip().lower() in ('1', 'true', 'yes', 'on')
# 本地 Mem0 + Redis Stack 向量库（需 REDIS_URL 可连；embedding 维度须与 embedder 模型一致）
REDIS_URL = os.getenv('REDIS_URL', 'redis://127.0.0.1:6379').strip()
MEM0_REDIS_COLLECTION = os.getenv('MEM0_REDIS_COLLECTION', 'chatrobot_memories').strip() or 'chatrobot_memories'
try:
    MEM0_EMBEDDING_DIMS = max(32, min(4096, int(os.getenv('MEM0_EMBEDDING_DIMS', '384'))))
except ValueError:
    MEM0_EMBEDDING_DIMS = 384
# Mem0 OSS 仍用 SQLite 存运行期 history 元数据；默认 :memory: 不落盘，长期语义记忆以向量形式存 Redis
MEM0_HISTORY_DB_PATH = os.getenv('MEM0_HISTORY_DB_PATH', ':memory:').strip() or ':memory:'


def _pick_redis_docker_host() -> str:
    """容器内访问宿主机 Redis：优先显式 REDIS_DOCKER_HOST；否则若 host.docker.internal 可解析则用（Docker Desktop），否则用 docker0 网关 172.17.0.1（常见 Linux Docker）。"""
    explicit = os.getenv('REDIS_DOCKER_HOST', '').strip()
    if explicit:
        return explicit
    try:
        socket.getaddrinfo('host.docker.internal', 6379, socket.AF_UNSPEC, socket.SOCK_STREAM)
        return 'host.docker.internal'
    except OSError:
        pass
    return '172.17.0.1'


def _rewrite_redis_url_for_docker_to_host(url: str) -> str:
    """容器内 REDIS_URL 若指向 127.0.0.1，实际连的是容器自己而非宿主机上的 Redis（如 Windows Docker 里的 Redis Stack）。

    宿主机地址由 _pick_redis_docker_host() 决定。禁用改写：REDIS_DOCKER_LOOPBACK_FIX=0
    """
    if os.getenv('REDIS_DOCKER_LOOPBACK_FIX', '1').strip().lower() in ('0', 'false', 'no', 'off'):
        return url
    if not Path('/.dockerenv').exists():
        return url
    try:
        u = urlparse(url)
    except Exception:
        return url
    host = (u.hostname or '').lower()
    if host not in ('127.0.0.1', 'localhost'):
        return url
    new_host = _pick_redis_docker_host()
    port = u.port if u.port is not None else 6379
    netloc = u.netloc
    parts = netloc.split('@')
    hostpart = parts[-1]
    for old in ('127.0.0.1', 'localhost'):
        if not hostpart.startswith(old):
            continue
        rest = hostpart[len(old) :]
        if rest.startswith(':'):
            hostpart = f'{new_host}{rest}'
        elif rest == '':
            hostpart = f'{new_host}:{port}'
        else:
            continue
        parts[-1] = hostpart
        netloc = '@'.join(parts)
        break
    out = urlunparse((u.scheme, netloc, u.path, u.params, u.query, u.fragment))
    logger.info(
        'Docker 检测到 /.dockerenv：Redis URL 已从 localhost 指向宿主机 %s（host.docker.internal 不可解析时默认 172.17.0.1）。'
        '若仍连不上请显式设置 REDIS_DOCKER_HOST 或 REDIS_URL，或 REDIS_DOCKER_LOOPBACK_FIX=0。',
        out.split('@')[-1] if '@' in out else out,
    )
    return out


TZ_NAME = os.getenv('TZ', 'Asia/Shanghai')
SINGLE_USER_MODE = os.getenv('SINGLE_USER_MODE', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
PRIMARY_USER_ID = os.getenv('PRIMARY_USER_ID', 'wangca').strip() or 'wangca'

# ASR流式VAD支持：session级累积transcript状态（用于前端VAD分片上传）
audio_sessions: Dict[str, Dict[str, Any]] = {}
AUDIO_SESSION_LOCK = threading.Lock()

DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY', '').strip()
DASHSCOPE_BASE_URL = os.getenv(
    'DASHSCOPE_BASE_URL',
    'https://dashscope.aliyuncs.com/compatible-mode/v1',
).strip().rstrip('/')
INTENT_LLM_MODEL = os.getenv('INTENT_LLM_MODEL', 'qwen3-30b-a3b').strip()
INTENT_LLM_TIMEOUT = max(3, int(os.getenv('INTENT_LLM_TIMEOUT', '12')))
# 结构化 JSON（intent+slots）需要比单 intent 更多 token；默认放宽。
_INTENT_MAX_TOK_RAW = os.getenv('INTENT_LLM_MAX_TOKENS', '192')
try:
    INTENT_LLM_MAX_TOKENS = max(32, min(512, int(_INTENT_MAX_TOK_RAW)))
except ValueError:
    INTENT_LLM_MAX_TOKENS = 192
try:
    INTENT_LLM_TEMPERATURE = float(os.getenv('INTENT_LLM_TEMPERATURE', '0'))
except ValueError:
    INTENT_LLM_TEMPERATURE = 0.0

# 与 INTENT_REQUIRED_SLOTS / ActionExecutor 约定的封闭意图标签（百炼输出须落在此集合内）。
INTENT_LABELS_ALLOWED = frozenset(
    {
        'emergency',
        'weather_query',
        'news_query',
        'reminder',
        'music_query',
        'health_consult',
        'general_chat',
    }
)

# 结构化输出中允许的槽位键（与必填槽位校验一致）。
STRUCTURED_SLOT_KEYS_ALLOWED = frozenset({'city', 'topic', 'task', 'symptom'})

# 带必填槽的结构化意图：唯一配置源（缺失检测、grounding、澄清文案均依赖此表，避免按意图散落函数）
INTENT_REQUIRED_SLOTS: Dict[str, Tuple[str, ...]] = {
    'weather_query': ('city',),
    'news_query': ('topic',),
    'reminder': ('task',),
    'health_consult': ('symptom',),
}


class IntentKeywordRescue(NamedTuple):
    """当模型判成 general_chat 时，用语义关键词救回结构化意图（扩表即可，无需每意图写函数）。"""

    target: str
    hints: Tuple[str, ...]
    vetoes: Tuple[str, ...] = ()


# 按顺序匹配；vetoes 任一字串出现在用户话中则跳过该条
INTENT_KEYWORD_RESCUE_RULES: Tuple[IntentKeywordRescue, ...] = (
    IntentKeywordRescue(
        'weather_query',
        (
            '天气',
            '气温',
            '温度',
            '下雨',
            '降雨',
            '下雪',
            '台风',
            '雾霾',
            '空气质量',
            '冷不冷',
            '热不热',
            '多少度',
            '降温',
            '升温',
        ),
        ('心情', '脾气', '性格', '态度', '口气'),
    ),
    IntentKeywordRescue('news_query', ('新闻', '头条', '热点', '资讯', '联播', '报纸'), ()),
    IntentKeywordRescue(
        'music_query',
        ('听歌', '点歌', '放一首', '来一首', '音乐', '歌曲', '单曲', '专辑'),
        (),
    ),
    IntentKeywordRescue('reminder', ('提醒', '闹钟', '叫我', '待办', '备忘', '日程'), ()),
    IntentKeywordRescue(
        'health_consult',
        (
            '头疼',
            '头晕',
            '发烧',
            '发热',
            '咳嗽',
            '胸闷',
            '气短',
            '血压',
            '血糖',
            '心率',
            '不舒服',
            '难受',
            '症状',
            '生病',
        ),
        (),
    ),
)


def _app_timezone():
    """解析 TZ_NAME 为 ZoneInfo；无效时回退 UTC，避免启动失败。"""
    try:
        return ZoneInfo(TZ_NAME)
    except Exception:
        return ZoneInfo('UTC')


def format_clock_context() -> str:
    """返回一行可读时间：本地时区 + UTC，供 prompt 与检索查询注入。"""
    local = datetime.now(_app_timezone())
    utc = datetime.now(timezone.utc)
    return (
        f"本地 {local.strftime('%Y-%m-%d %H:%M:%S')} ({TZ_NAME})，"
        f"UTC {utc.strftime('%Y-%m-%d %H:%M:%S')}"
    )


def resolve_session_id(raw_session_id: Optional[str]) -> str:
    """单用户模式下固定用户ID；多用户模式下回退请求中的 session_id。"""
    if SINGLE_USER_MODE:
        return PRIMARY_USER_ID
    sid = (raw_session_id or '').strip()
    return sid or 'default'


def write_node_timing_trace(
    source: str,
    session_id: str,
    user_text: str,
    pipeline_wall_ms: float,
    timing_md: str,
) -> None:
    """将流程图节点耗时表写入后端日志（前端不展示）。"""
    ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
    sep = f"\n{'='*72}\n"
    snippet = (user_text or '').replace('\n', ' ')[:200]
    block = (
        f"[{ts}]\n"
        f"source={source} session_id={session_id}\n"
        f"user_text_snip={snippet}\n"
        f"pipeline_wall_ms={pipeline_wall_ms:.2f}\n"
        f"{timing_md}\n"
    )
    try:
        if NODE_TIMING_LOG_PATH.exists():
            old = NODE_TIMING_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
            parts = [p for p in old.split(sep) if p.strip()]
        else:
            parts = []
        parts.append(block.rstrip())
        keep = parts[-20:]
        NODE_TIMING_LOG_PATH.write_text(sep.join(keep).strip() + sep, encoding='utf-8')
    except Exception as e:
        logger.warning('write_node_timing_trace failed: %s', e)


def write_search_trace(block: str) -> None:
    """将可审计片段追加写入 search_pipeline.log（含本地时间与 UTC ISO）。"""
    ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
    sep = f"\n{'='*72}\n"
    new_block = f"{'='*72}\n{ts}\n{block.rstrip()}\n"
    if SEARCH_LOG_PATH.exists():
        old = SEARCH_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
        parts = [p for p in old.split(sep) if p.strip()]
    else:
        parts = []
    parts.append(new_block)
    keep = parts[-3:]
    SEARCH_LOG_PATH.write_text('\n'.join(keep).strip() + '\n', encoding='utf-8')


def write_memory_retrieval_log(
    session_id: str,
    phase: str,
    query: str,
    hits: List[str],
    merged_window: Optional[List[str]] = None,
) -> None:
    """将记忆检索结果追加写入 memory_retrieval.log（与 search_pipeline 类似的分块轮转）。"""
    try:
        ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
        q = (query or '').replace('\n', ' ').strip()
        if len(q) > 800:
            q = q[:800] + '...[truncated]'
        inner_lines = [
            ts,
            f"session_id={session_id}",
            f"phase={phase}",
            f"query={q}",
            f"hits_count={len(hits)}",
        ]
        if hits:
            for i, h in enumerate(hits, 1):
                inner_lines.append(f"  [{i}] {h}")
        else:
            inner_lines.append('  (无命中)')
        if merged_window is not None:
            inner_lines.append(
                f"merged_window_count={len(merged_window)}  # 长期+短期合并后供决策的窗口"
            )
            for i, h in enumerate(merged_window, 1):
                inner_lines.append(f"  [w{i}] {h}")
        new_block = f"{'='*72}\n" + '\n'.join(inner_lines) + '\n'
        sep = f"\n{'='*72}\n"
        if MEMORY_RETRIEVAL_LOG_PATH.exists():
            old = MEMORY_RETRIEVAL_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
            parts = [p for p in old.split(sep) if p.strip()]
        else:
            parts = []
        parts.append(new_block)
        keep_n = max(10, min(200, int(os.getenv('MEMORY_RETRIEVAL_LOG_MAX_BLOCKS', '80'))))
        keep = parts[-keep_n:]
        MEMORY_RETRIEVAL_LOG_PATH.write_text('\n'.join(keep).strip() + '\n', encoding='utf-8')
    except Exception as e:
        logger.warning('write_memory_retrieval_log failed: %s', e)


class LocalMem0Service:
    """本地 Mem0：长期记忆向量存 Redis Stack；mem0 内部 history 表用 MEM0_HISTORY_DB_PATH（默认内存库不落盘）。"""

    def __init__(self) -> None:
        if Memory is None:
            raise RuntimeError('mem0 not available for local mode')
        redis_url = _rewrite_redis_url_for_docker_to_host(os.getenv('REDIS_URL', REDIS_URL).strip())
        collection = os.getenv('MEM0_REDIS_COLLECTION', MEM0_REDIS_COLLECTION).strip() or MEM0_REDIS_COLLECTION
        history_db = os.getenv('MEM0_HISTORY_DB_PATH', MEM0_HISTORY_DB_PATH).strip() or ':memory:'
        try:
            edims = max(32, min(4096, int(os.getenv('MEM0_EMBEDDING_DIMS', str(MEM0_EMBEDDING_DIMS)))))
        except ValueError:
            edims = MEM0_EMBEDDING_DIMS
        config = {
            "version": "v1.1",
            "history_db_path": history_db,
            "embedder": {
                "provider": "huggingface",
                "config": {
                    "model": "sentence-transformers/all-MiniLM-L6-v2"
                }
            },
            "llm": {
                "provider": "dashscope",
                "config": {
                    "api_key": os.getenv("DASHSCOPE_API_KEY"),
                    "model": "qwen-turbo"  # 与主对话模型保持接近，可改为 qwen-plus 或 qwen-max
                }
            },
            "vector_store": {
                "provider": "redis",
                "config": {
                    "redis_url": redis_url,
                    "collection_name": collection,
                    "embedding_model_dims": edims,
                },
            },
        }
        self._client = Memory.from_config(config)
        self._recent_user_texts: Dict[str, List[str]] = {}
        safe_url = redis_url.split('@')[-1] if '@' in redis_url else redis_url
        logger.info(
            'memory backend: local_mem0 (redis %s collection=%s embedding_dims=%d history_db=%s llm=dashscope)',
            safe_url,
            collection,
            edims,
            history_db,
        )

    def write_memory(self, session_id: str, user_text: str, assistant_text: str) -> None:
        messages = [
            {'role': 'user', 'content': user_text},
            {'role': 'assistant', 'content': assistant_text},
        ]
        self._client.add(messages, user_id=session_id)
        bucket = self._recent_user_texts.setdefault(session_id, [])
        bucket.append(user_text)
        self._recent_user_texts[session_id] = bucket[-40:]

    def retrieve_memory(self, session_id: str, query: str, limit: int = 6) -> List[str]:
        """带时间戳的检索实现，支持低延时本地 Redis 向量查询。"""
        t0 = time.perf_counter()
        try:
            results = self._client.search(query=query, user_id=session_id, limit=limit)
            duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                'retrieve_memory[local] session=%s query_len=%d limit=%d duration_ms=%.2f',
                session_id, len(query), limit, duration_ms
            )
            items = []
            if isinstance(results, dict):
                items = results.get('results', []) or results.get('memories', []) or []
            elif isinstance(results, list):
                items = results
            out: List[str] = []
            for it in items[: max(1, limit)]:
                if isinstance(it, dict):
                    text = (it.get('memory') or it.get('text') or it.get('content') or '').strip()
                else:
                    text = str(it).strip()
                if text:
                    out.append(f'长期记忆: {text}')
            return out
        except Exception as e:
            duration_ms = (time.perf_counter() - t0) * 1000
            logger.warning(
                'local_mem0 retrieve failed session=%s query=%s duration_ms=%.2f error=%s',
                session_id, query[:80], duration_ms, str(e)[:100]
            )
            return []

    def get_recent_user_texts(self, session_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(session_id, [])[-limit:]


class MemoryBackend(Protocol):
    """统一记忆后端协议（`LocalMem0Service`：Mem0 OSS + Redis 向量库）。"""

    def write_memory(self, session_id: str, user_text: str, assistant_text: str) -> None:
        ...

    def retrieve_memory(self, session_id: str, query: str, limit: int = 6) -> List[str]:
        ...

    def get_recent_user_texts(self, session_id: str, limit: int = 12) -> List[str]:
        ...


_EMERGENCY_KEYWORDS = (
    '救命',
    '危险',
    '胸闷',
    '喘不过气',
    '昏倒',
    '跌倒',
    '快不行',
)


def _json_object_from_llm_text(content: str) -> Optional[dict]:
    """从模型回复中切出并解析一个 JSON 对象；失败返回 None。"""
    s = (content or '').strip()
    if not s:
        return None
    if '```' in s:
        chunks = s.split('```')
        for ch in chunks:
            ch = ch.strip()
            if ch.lower().startswith('json'):
                ch = ch[4:].lstrip()
            if ch.startswith('{'):
                s = ch
                break
    lb = s.find('{')
    rb = s.rfind('}')
    if lb >= 0 and rb > lb:
        s = s[lb : rb + 1]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_intent_slots_from_llm_text(content: str) -> Optional[tuple[str, Dict[str, str]]]:
    """解析 {\"intent\":\"...\", \"slots\": {...}}，intent 须在白名单内。"""
    obj = _json_object_from_llm_text(content)
    if not obj:
        return None
    intent_raw = obj.get('intent')
    if not isinstance(intent_raw, str):
        return None
    intent = intent_raw.strip()
    if intent not in INTENT_LABELS_ALLOWED:
        return None
    slots: Dict[str, str] = {}
    raw_slots = obj.get('slots')
    if isinstance(raw_slots, dict):
        for k, v in raw_slots.items():
            if k not in STRUCTURED_SLOT_KEYS_ALLOWED:
                continue
            if v is None:
                continue
            if isinstance(v, str):
                vv = v.strip()
                if vv:
                    slots[k] = vv[:500]
            elif isinstance(v, (int, float, bool)):
                slots[k] = str(v)[:500]
    return intent, slots


def _parse_slots_only_from_llm_text(content: str) -> Optional[Dict[str, str]]:
    """解析 {\"slots\": {...}}，键须在白名单内。"""
    obj = _json_object_from_llm_text(content)
    if not obj:
        return None
    raw_slots = obj.get('slots')
    if not isinstance(raw_slots, dict):
        return None
    slots: Dict[str, str] = {}
    for k, v in raw_slots.items():
        if k not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        if v is None:
            continue
        if isinstance(v, str):
            vv = v.strip()
            if vv:
                slots[k] = vv[:500]
        elif isinstance(v, (int, float, bool)):
            slots[k] = str(v)[:500]
    return slots


def _dashscope_fallback_intent_slots(_user_text: str) -> tuple[str, Dict[str, str]]:
    """无密钥或 API 失败时的保守回退。"""
    return 'general_chat', {}


def _slot_value_grounded_in_text(user_text: str, slot_key: str, value: str) -> bool:
    """槽位值须由用户原话支撑（防模型幻觉）。"""
    ut = (user_text or '').strip()
    val = (value or '').strip()
    if not ut or not val:
        return False
    if val in ut:
        return True
    if slot_key == 'symptom':
        for part in re.split(r'[，,、;；\s]+', val):
            p = part.strip()
            if len(p) >= 2 and p in ut:
                return True
        return False
    if slot_key == 'task' and len(val) >= 2:
        if ut in val and len(ut) >= 4:
            return True
    base = val.rstrip('省市县区自治区特别行政区')
    if slot_key == 'city' and base and len(base) >= 2:
        if base in ut:
            return True
        if val + '市' in ut or val + '县' in ut or val + '区' in ut:
            return True
    return False


def _filter_slots_grounded_in_user_text(user_text: str, intent: str, slots: Dict[str, str]) -> Dict[str, str]:
    """只保留 INTENT_REQUIRED_SLOTS 中声明且能在用户话中佐证的槽位。"""
    allowed_keys = set(INTENT_REQUIRED_SLOTS.get(intent, ()))
    if not slots or not allowed_keys:
        return {}
    out: Dict[str, str] = {}
    for k, v in slots.items():
        if k not in allowed_keys or k not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        if not isinstance(v, str) or not v.strip():
            continue
        vv = v.strip()[:500]
        if not _slot_value_grounded_in_text(user_text, k, vv):
            logger.info('slot dropped (not grounded in user text): intent=%s key=%s value=%s', intent, k, vv[:80])
            continue
        out[k] = vv
    return out


def _apply_intent_keyword_rescue(user_text: str, intent: str, slots: Dict[str, str]) -> tuple[str, Dict[str, str]]:
    """仅当 intent 为 general_chat 时，按 INTENT_KEYWORD_RESCUE_RULES 救回结构化意图；其它意图不覆盖百炼结果。"""
    if intent != 'general_chat':
        return intent, slots
    raw = user_text or ''
    for rule in INTENT_KEYWORD_RESCUE_RULES:
        if rule.target not in INTENT_LABELS_ALLOWED:
            continue
        if any(v in raw for v in rule.vetoes):
            continue
        if not any(h in raw for h in rule.hints):
            continue
        allowed = set(INTENT_REQUIRED_SLOTS.get(rule.target, ()))
        merged = {k: v for k, v in slots.items() if k in allowed}
        return rule.target, _filter_slots_grounded_in_user_text(raw, rule.target, merged)
    return intent, slots


class DashScopeStructuredIntentSlots:
    """调用阿里云百炼 OpenAI 兼容接口：首轮 intent+slots；澄清轮仅补 slots。"""

    def __init__(self) -> None:
        self._endpoint = f'{DASHSCOPE_BASE_URL}/chat/completions'

    def extract(self, text: str) -> tuple[str, Dict[str, str]]:
        raw = text or ''
        t = raw.lower()
        if any(k in t for k in _EMERGENCY_KEYWORDS):
            return 'emergency', {}
        if not DASHSCOPE_API_KEY:
            logger.warning('dashscope intent_slots skipped: DASHSCOPE_API_KEY empty')
            return _dashscope_fallback_intent_slots(raw)

        allowed_intents = ', '.join(sorted(INTENT_LABELS_ALLOWED))
        allowed_slots = ', '.join(sorted(STRUCTURED_SLOT_KEYS_ALLOWED))
        system_prompt = (
            '你是语音助手的语义理解模块。根据用户输入，**只输出一行 JSON**，不要其它说明或 Markdown。\n'
            '格式：{"intent":"<标签>", "slots":{...}}\n\n'
            '**槽位铁律（必须遵守）**：\n'
            '- **严禁无中生有**：slots 里每个键的值必须能从**用户原话**中直接找到依据；'
            '不得猜测默认城市、不得用常识补全、不得填写用户未说过的地名/主题/事项/症状。\n'
            '- **不确定就不写**：用户没说清楚时，对应槽位键**不要出现在 slots 里**（可省略该键或 slots 为 {}），'
            '宁可留空交给系统追问，也不要臆造。\n'
            '- 仅允许对用户**已说出口**的内容做轻微规范化（如繁简、常见别名与用户表述一致时保留原词）。\n\n'
            f'intent 必须且只能是其中之一：{allowed_intents}\n'
            f'slots 只使用这些键（不需要的键不要写）：{allowed_slots}\n'
            '填槽规则（均须在用户话中有依据）：\n'
            '- weather_query：仅当用户**明确提到**具体城市/地区名（或「这儿/本地」等且话里能认定与地点相关）时才填 city；'
            '若只问「天气怎么样」而未提地点，**不要写 city**。\n'
            '- news_query：仅当用户**明确提到**新闻主题或类别时才填 topic；否则不写。\n'
            '- reminder：仅当用户**明确说出**要提醒的具体事情时才填 task；否则不写。\n'
            '- health_consult：仅当用户**描述**了症状或不适时才填 symptom；否则不写。\n'
            '- music_query / general_chat / emergency：slots 一般为 {}\n\n'
            'intent 含义：\n'
            '- emergency：急救、生命危险、严重外伤、晕倒、跌倒需救助等\n'
            '- weather_query：查天气、气温、下雨等\n'
            '- news_query：新闻、头条、热点\n'
            '- reminder：提醒、闹钟、待办、叫我做什么\n'
            '- music_query：听歌、点歌、音乐\n'
            '- health_consult：症状咨询、血压血糖心率体温不适等非急救健康问讯\n'
            '- general_chat：不属于以上类别的闲聊或其它'
        )
        payload = {
            'model': INTENT_LLM_MODEL,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': raw},
            ],
            'temperature': INTENT_LLM_TEMPERATURE,
            'max_tokens': INTENT_LLM_MAX_TOKENS,
        }
        headers = {
            'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
            'Content-Type': 'application/json',
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=INTENT_LLM_TIMEOUT,
            )
        except requests.RequestException as e:
            logger.warning(
                'dashscope intent_slots request error: %s (%.0f ms)',
                e,
                (time.perf_counter() - t0) * 1000,
            )
            return _dashscope_fallback_intent_slots(raw)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            snip = (resp.text or '')[:400]
            logger.warning(
                'dashscope intent_slots http status=%s wall_ms=%.0f body_snip=%s',
                resp.status_code,
                elapsed_ms,
                snip,
            )
            return _dashscope_fallback_intent_slots(raw)

        try:
            body = resp.json()
        except json.JSONDecodeError:
            logger.warning('dashscope intent_slots invalid json body wall_ms=%.0f', elapsed_ms)
            return _dashscope_fallback_intent_slots(raw)

        choices = body.get('choices') if isinstance(body, dict) else None
        if not choices or not isinstance(choices, list):
            logger.warning('dashscope intent_slots missing choices wall_ms=%.0f', elapsed_ms)
            return _dashscope_fallback_intent_slots(raw)

        msg = choices[0].get('message', {}) if isinstance(choices[0], dict) else {}
        content = (msg.get('content') or '') if isinstance(msg, dict) else ''
        parsed = _parse_intent_slots_from_llm_text(content)
        if parsed:
            it, sl = parsed
            logger.info(
                'dashscope intent_slots ok intent=%s slots_keys=%s wall_ms=%.0f',
                it,
                list(sl.keys()),
                elapsed_ms,
            )
            return it, sl

        logger.warning(
            'dashscope intent_slots parse failed wall_ms=%.0f content_snip=%s',
            elapsed_ms,
            (content or '')[:200],
        )
        return _dashscope_fallback_intent_slots(raw)

    def extract_clarification_slots(
        self, intent: str, missing_slots: List[str], text: str
    ) -> Dict[str, str]:
        """澄清轮：在已确定意图下仅向模型索取 slots 片段。"""
        raw = text or ''
        if not missing_slots:
            return {}
        if not DASHSCOPE_API_KEY:
            logger.warning('dashscope clarification_slots skipped: DASHSCOPE_API_KEY empty')
            return {}

        ms = '、'.join(missing_slots)
        allowed = '、'.join(sorted(STRUCTURED_SLOT_KEYS_ALLOWED))
        system_prompt = (
            f'你是语音助手的槽位补全模块。已确定意图为「{intent}」，尚未填写的槽位：{ms}。\n'
            '用户本轮回复可能是简短补充。请只输出一行 JSON，不要其它说明或 Markdown。\n'
            f'格式：{{"slots":{{...}}}}；slots 的键只能从：{allowed} 中选取。\n'
            '**严禁无中生有**：每个槽位值必须**直接来自本轮用户输入原文**；不得猜测、不得用默认城市/默认主题补全；'
            '若用户仍未说出可对应缺失槽位的内容，**不要写该键**。\n'
            '若本轮无法可靠补任何槽，输出 {"slots":{}} 。'
        )
        payload = {
            'model': INTENT_LLM_MODEL,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': raw},
            ],
            'temperature': INTENT_LLM_TEMPERATURE,
            'max_tokens': INTENT_LLM_MAX_TOKENS,
        }
        headers = {
            'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
            'Content-Type': 'application/json',
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=INTENT_LLM_TIMEOUT,
            )
        except requests.RequestException as e:
            logger.warning(
                'dashscope clarification_slots request error: %s (%.0f ms)',
                e,
                (time.perf_counter() - t0) * 1000,
            )
            return {}

        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            logger.warning(
                'dashscope clarification_slots http status=%s wall_ms=%.0f',
                resp.status_code,
                elapsed_ms,
            )
            return {}

        try:
            body = resp.json()
        except json.JSONDecodeError:
            logger.warning('dashscope clarification_slots invalid json body wall_ms=%.0f', elapsed_ms)
            return {}

        choices = body.get('choices') if isinstance(body, dict) else None
        if not choices or not isinstance(choices, list):
            logger.warning('dashscope clarification_slots missing choices wall_ms=%.0f', elapsed_ms)
            return {}

        msg = choices[0].get('message', {}) if isinstance(choices[0], dict) else {}
        content = (msg.get('content') or '') if isinstance(msg, dict) else ''
        parsed = _parse_slots_only_from_llm_text(content)
        if parsed is not None:
            logger.info(
                'dashscope clarification_slots ok keys=%s wall_ms=%.0f',
                list(parsed.keys()),
                elapsed_ms,
            )
            return parsed

        logger.warning(
            'dashscope clarification_slots parse failed wall_ms=%.0f content_snip=%s',
            elapsed_ms,
            (content or '')[:200],
        )
        return {}


class SlotExtractor:
    """必填槽位校验（规则来自 INTENT_REQUIRED_SLOTS）。"""

    def missing_required(self, intent: str, slots: Dict[str, str]) -> List[str]:
        required = INTENT_REQUIRED_SLOTS.get(intent, ())
        return [k for k in required if not slots.get(k)]


CLARIFICATION_PROMPTS: Dict[str, str] = {
    'weather_query': '你想查询哪个城市的天气？',
    'news_query': '你想了解哪一类新闻？比如养老、健康、时政。',
    'reminder': '你希望我提醒你做什么事情？',
    'health_consult': '你现在主要有哪些不舒服的症状？',
}


class ClarificationService:
    """当关键槽位缺失时，生成单轮追问。"""

    def make_question(self, intent: str, missing_slots: List[str]) -> str:
        if not missing_slots:
            return ''
        tpl = CLARIFICATION_PROMPTS.get(intent)
        if tpl:
            return tpl
        return f"我还缺少这些信息：{', '.join(missing_slots)}，请补充一下。"


class UnitsAnomalyDetector:
    """边缘传感器指标异常检测（Units）。"""

    def detect(self, units: Dict[str, Any]) -> Dict[str, Any]:
        alerts: List[str] = []
        risk_level = 'low'
        if not units:
            return {'alerts': alerts, 'risk_level': risk_level}

        hr = self._to_float(units.get('heart_rate'))
        rr = self._to_float(units.get('respiration'))
        bt = self._to_float(units.get('body_temp'))

        if hr is not None and (hr < 45 or hr > 130):
            alerts.append(f'心率异常({hr})')
        if rr is not None and (rr < 8 or rr > 30):
            alerts.append(f'呼吸频率异常({rr})')
        if bt is not None and (bt < 35.0 or bt > 39.0):
            alerts.append(f'体温异常({bt})')

        if any('异常' in a for a in alerts):
            risk_level = 'medium'
        if (hr is not None and (hr < 40 or hr > 150)) or (rr is not None and (rr < 6 or rr > 35)) or (bt is not None and bt > 39.5):
            risk_level = 'high'
        return {'alerts': alerts, 'risk_level': risk_level}

    def _to_float(self, value: Any) -> Optional[float]:
        try:
            return float(value)
        except Exception:
            return None


class ActionExecutor:
    """动作执行器：普通动作 + 高风险干预。"""

    def execute(self, state: 'ChatState') -> Dict[str, Any]:
        intent = state.get('intent', 'general_chat')
        slots = state.get('slots', {})
        emotion = state.get('emotion', 'neutral')
        risk_level = state.get('risk_level', 'low')
        units_alerts = state.get('units_alerts', [])
        user_text = state.get('user_text', '')
        high_risk_words = ['救命', '危险', '胸闷', '喘不过气', '昏倒', '跌倒', '出血']
        text_high_risk = any(k in user_text for k in high_risk_words)

        if intent == 'emergency' or risk_level == 'high' or text_high_risk:
            return {
                'action_type': 'high_risk_intervention',
                'severity': 'high',
                'notify_targets': ['家属', '护理中心'],
                'result': '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。',
            }

        if risk_level == 'medium' or (emotion == 'negative' and units_alerts):
            return {
                'action_type': 'safety_followup',
                'severity': 'medium',
                'notify_targets': [],
                'result': f"检测到风险信号（{'; '.join(units_alerts) if units_alerts else '用户负向情绪'}），建议尽快复测并由家属关注。",
            }

        if intent in ['weather_query', 'news_query', 'music_query']:
            return {
                'action_type': 'mcp_content_service',
                'severity': 'low',
                'notify_targets': [],
                'result': '已通过内容服务完成信息类查询。',
            }

        if intent == 'reminder':
            task = slots.get('task', '待补充提醒事项')
            return {
                'action_type': 'normal_action',
                'severity': 'low',
                'notify_targets': [],
                'result': f'提醒动作已登记：{task}',
            }

        return {
            'action_type': 'normal_action',
            'severity': 'low',
            'notify_targets': [],
            'result': '已完成普通对话动作。',
        }


class ChatState(TypedDict):
    """LangGraph 状态，对齐用户提供的 Mermaid 目标流程图（支持 clarification 回路、memory_retriever 独立节点、llm决策中枢多输入汇聚、MCP、response_generator 等）。"""

    session_id: str
    user_text: str
    normalized_text: str  # 方言归一化 + 口语修正后的文本 (C)
    emotion_preset: str
    emotion: str  # G 情绪识别
    intent: str
    slots: Dict[str, str]
    missing_slots: List[str]
    need_clarification: bool
    clarification_question: str
    units: Dict[str, Any]
    units_alerts: List[str]
    risk_level: str
    memory_retrieved: List[str]  # E memory_retriever 输出
    mcp_context: str  # N MCP内容服务
    action_plan: Dict[str, Any]
    action_result: str  # L
    search_context: str
    high_risk_intervention: bool  # M 高风险干预
    response_draft: str  # O 回复生成草稿
    response: str
    node_timings: Annotated[List[Dict[str, Any]], operator.add]


def _strip_node_timings(update: Dict[str, Any]) -> Dict[str, Any]:
    """合并回写状态时去掉 node_timings，避免覆盖 reducer 的追加语义。"""
    return {k: v for k, v in update.items() if k != 'node_timings'}


def timing_chunk(node: str, t0: float) -> List[Dict[str, Any]]:
    """生成单段计时，供 node_timings 的 operator.add 合并。"""
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return [{'node': node, 'elapsed_ms': round(elapsed_ms, 2)}]


def timing_chunk_elapsed(node: str, elapsed_ms: float) -> List[Dict[str, Any]]:
    """使用已测得的耗时（毫秒）生成计时片段。"""
    return [{'node': node, 'elapsed_ms': round(elapsed_ms, 2)}]


def merge_chat_state_timings(acc: ChatState, update: ChatState) -> ChatState:
    """合并 LangGraph 状态更新与 node_timings 列表（用于流式路径手动跑节点）。"""
    nt = list(acc.get('node_timings') or []) + list(update.get('node_timings') or [])
    body = {k: v for k, v in update.items() if k != 'node_timings'}
    return {**acc, **body, 'node_timings': nt}


# 内部计时键 -> Langgraph流程图.png 上的节点名称（展示名与流程图框内文字一致；多键合并到同一节点）
# 参考：docker_agent/chatrobot_system/Langgraph流程图.png
_TIMING_TO_FLOWCHART: Dict[str, str] = {
    # 语音入口与 ASR 链路（图上：用户语音输入 四川方言 → ASR → 方言归一化）
    'asr.upload_read': '用户语音输入 四川方言',
    'asr.transcribe': 'ASR 语音转文本',
    'asr.normalize': '方言归一化 + 口语修正',
    'asr.sensevoice_emotion': '情绪识别',
    'emotion': '情绪识别',
    'intent_slot': '意图分类 + 槽位提取（小规模LLM）',
    'intent': '意图分类 + 槽位提取（小规模LLM）',
    'slot': '意图分类 + 槽位提取（小规模LLM）',
    'dialect_normalizer': '方言归一化 + 口语修正',
    'clarify': 'clarification 追问澄清',
    'memory_retriever': 'memory_retriever 记忆检索',
    'respond.compose_memory': 'memory_retriever 记忆检索',
    'respond.preference_lookup': 'memory_retriever 记忆检索',
    'respond.parallel_prefetch': 'memory_retriever 记忆检索',
    'units': 'Units 异常检测',
    'mcp_content': 'MCP内容服务',
    'respond.tavily': 'MCP内容服务',
    'action': 'action_excutor 执行动作',
    'llm_decision_hub': 'llm决策中枢',
    'respond.llm': 'llm决策中枢',
    'high_risk_intervention': '高风险干预',
    'response_generator': '回复生成',
    'respond.persist': '写入记忆',
    'respond.persist_shortcut': '写入记忆',
}

# 聚合时跳过：与 asr.transcribe + asr.sensevoice_emotion 重复统计墙钟，避免占比失真
_TIMING_AGGREGATE_SKIP = frozenset({'asr.parallel_asr_emotion'})


def aggregate_timings_for_flowchart(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将内部 node 名映射并合并为 Langgraph流程图.png 节点耗时（同一展示名求和）。"""
    buckets: Dict[str, float] = {}
    for t in timings:
        internal = str(t.get('node', '') or '')
        if internal in _TIMING_AGGREGATE_SKIP:
            continue
        label = _TIMING_TO_FLOWCHART.get(internal, internal)
        buckets[label] = buckets.get(label, 0.0) + float(t.get('elapsed_ms', 0) or 0)
    return [{'node': k, 'elapsed_ms': round(v, 2)} for k, v in buckets.items()]


def build_timing_markdown(timings: List[Dict[str, Any]], pipeline_wall_ms: float) -> str:
    """按 Langgraph流程图.png 节点名聚合后，按耗时从高到低生成对比表；占比以本轮 wall clock 为分母。"""
    flow_rows = aggregate_timings_for_flowchart(timings)
    if not flow_rows:
        return (
            '| 流程图节点 | 耗时(ms) | 占 wall 比 |\n|-------------|----------|------------|\n'
            '| （无） | — | — |\n'
            '\n*注：节点名称与 `Langgraph流程图.png` 框内文字一致；本轮无计时数据。*\n'
        )
    denom = pipeline_wall_ms if pipeline_wall_ms > 0 else sum(t.get('elapsed_ms', 0) for t in flow_rows)
    rows = sorted(flow_rows, key=lambda x: -float(x.get('elapsed_ms', 0)))
    sum_flow = sum(float(t.get('elapsed_ms', 0)) for t in flow_rows)
    lines = [
        '| 排名 | 流程图节点（Langgraph流程图.png） | 耗时(ms) | 占 wall 比 |',
        '|------|-----------------------------------|----------|------------|',
    ]
    for i, r in enumerate(rows, 1):
        ms = float(r.get('elapsed_ms', 0))
        pct = (ms / denom * 100) if denom else 0.0
        name = str(r.get('node', '')).replace('|', '\\|')
        lines.append(f'| {i} | {name} | {ms:.2f} | {pct:.1f}% |')
    lines.append(f'| — | **计时项合计（流程图聚合）** | **{sum_flow:.2f}** | — |')
    lines.append(f'| — | **流水线 wall** | **{pipeline_wall_ms:.2f}** | 100% |')
    lines.append('')
    lines.append(
        '*说明：表内「流程图节点」列与 `docker_agent/chatrobot_system/Langgraph流程图.png` 中框名一致；'
        '同一框可能合并多条内部计时（如记忆检索含 Mem0 与并行预取）。'
        '「ASR与情绪并行(墙钟)」已从聚合中排除，避免与「ASR 语音转文本」「情绪识别」重复计 wall。'
        '尚未接线的节点（如 action result、边缘传感器、TTS语音合成、数字人HTTP服务、语音输出、数字人形象输出）无耗时则不出现。*'
    )
    return '\n'.join(lines)


_SICHUAN_LEXICON: Dict[str, str] = {}
_LEXICON_LOAD_ATTEMPTED = False


def _load_sichuan_lexicon() -> Dict[str, str]:
    """从 data/sichuan_lexicon.json 加载方言词→通用书面映射（失败则空）。"""
    global _SICHUAN_LEXICON, _LEXICON_LOAD_ATTEMPTED
    if _LEXICON_LOAD_ATTEMPTED:
        return _SICHUAN_LEXICON
    _LEXICON_LOAD_ATTEMPTED = True
    p = Path(__file__).resolve().parent.parent / 'data' / 'sichuan_lexicon.json'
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


def clear_audio_session(session_id: str):
    """清理会话状态（对话结束后）。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        audio_sessions.pop(sid, None)


def should_search(text: str) -> bool:
    """根据关键词与问号启发式判断本轮是否需要触发 Tavily。"""
    q = (text or '').lower()
    keys = ['搜索', '查一下', '查一查', '最新', '新闻', '天气', '股价', '汇率', '今天', 'recent']
    return any(k in q for k in keys) or ('?' in q) or ('？' in q)


def tavily_search(
    query: str,
    session_id: str,
    user_text: str,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    """调用 Tavily Search API；成功/失败均写 search_pipeline 追踪。返回含 answer、results、error 等。"""
    mr = TAVILY_MAX_RESULTS if max_results is None else max(1, min(10, max_results))
    empty: Dict[str, Any] = {'answer': '', 'results': [], 'http_status': None, 'error': None, 'elapsed_ms': 0}
    if not TAVILY_API_KEY:
        empty['error'] = 'TAVILY_API_KEY missing'
        write_search_trace(
            f"[session] {session_id}\n[user] {user_text}\n[Tavily] SKIPPED: no API key configured\n"
        )
        return empty

    payload = {
        'api_key': TAVILY_API_KEY,
        'query': query,
        'search_depth': TAVILY_SEARCH_DEPTH,
        'max_results': mr,
        'include_answer': True,
        'include_raw_content': False,
    }
    req_meta = {
        'url': 'https://api.tavily.com/search',
        'query': query,
        'search_depth': payload['search_depth'],
        'max_results': mr,
        'include_answer': True,
        'api_key': '***REDACTED***',
    }
    t0 = time.time()
    try:
        r = requests.post('https://api.tavily.com/search', json=payload, timeout=TAVILY_HTTP_TIMEOUT)
        elapsed = int((time.time() - t0) * 1000)
        empty['http_status'] = r.status_code
        empty['elapsed_ms'] = elapsed
        if r.status_code != 200:
            empty['error'] = f'HTTP {r.status_code}: {r.text[:500]}'
            write_search_trace(
                f"[session] {session_id}\n[user] {user_text}\n"
                f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}\n"
                f"[Tavily RESPONSE] status={r.status_code} body={r.text[:800]}\n"
            )
            return empty
        d = r.json()
        answer = (d.get('answer') or '').strip()
        results = d.get('results', [])[:mr]
        empty['answer'] = answer
        empty['results'] = results
        lines = [
            f"[session] {session_id}",
            f"[user] {user_text}",
            f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}",
            f"[Tavily RESPONSE] status={r.status_code} elapsed_ms={elapsed}",
            f"[Tavily answer] {answer[:2000] if answer else '(empty)'}",
        ]
        for i, it in enumerate(results, 1):
            title = (it.get('title') or '').strip()
            url = (it.get('url') or '').strip()
            content = (it.get('content') or '').strip()
            lines.append(f"[Tavily result {i}] title={title}\n  url={url}\n  content={content[:1200]}")
        write_search_trace('\n'.join(lines))
        return empty
    except Exception as e:
        elapsed = int((time.time() - t0) * 1000)
        empty['elapsed_ms'] = elapsed
        empty['error'] = str(e)
        write_search_trace(
            f"[session] {session_id}\n[user] {user_text}\n"
            f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}\n"
            f"[Tavily ERROR] {e}\n"
        )
        return empty


def build_search_context_from_tavily(data: Dict[str, Any]) -> str:
    """将 Tavily 返回拼成多段文本，注入 LLM 的「检索参考」区块。"""
    parts: List[str] = []
    ans = data.get('answer', '')
    if ans:
        parts.append(f'摘要: {ans}')
    for i, it in enumerate(data.get('results', []) or [], 1):
        title = (it.get('title') or '').strip()
        url = (it.get('url') or '').strip()
        content = (it.get('content') or '').strip()
        line = f"{i}. {title}\n   {content}"
        if url:
            line += f"\n   来源: {url}"
        parts.append(line)
    if not parts:
        return ''
    return '\n\n'.join(parts)


def fetch_sensevoice_emotion_coarse(audio_bytes: bytes) -> Optional[str]:
    """调用 SenseVoice 情绪微服务，返回 coarse 标签；失败返回 None（上层 emotion 为 neutral）。"""
    if not audio_bytes or not SENSEVOICE_EMOTION_URL:
        return None
    try:
        r = requests.post(
            f'{SENSEVOICE_EMOTION_URL}/emotion/sensevoice',
            files={'file': ('audio.wav', audio_bytes, 'audio/wav')},
            timeout=SENSEVOICE_EMOTION_TIMEOUT,
        )
        data = r.json() if r.headers.get('content-type', '').startswith('application/json') else {}
        if r.status_code == 200 and data.get('ok'):
            c = (data.get('emotion_coarse') or '').strip()
            if c in ('neutral', 'negative', 'positive', 'curious'):
                return c
        logger.warning(
            'sensevoice emotion not ok status=%s body=%s',
            r.status_code,
            str(data)[:200],
        )
    except Exception as e:
        logger.warning('sensevoice emotion request failed: %s', e)
    return None


def _timed_asr_transcribe(audio_bytes: bytes) -> tuple[bool, str, str, float]:
    """POST ASR，返回 (ok, raw_text, err_detail, elapsed_ms)。"""
    t0 = time.perf_counter()
    ok_asr = False
    raw_text = ''
    err_detail = ''
    try:
        files = {'file': ('audio.wav', audio_bytes, 'audio/wav')}
        r = requests.post(f'{ASR_URL}/asr/transcribe', files=files, timeout=120)
        data = r.json()
        if r.status_code == 200 and data.get('ok'):
            ok_asr = True
            raw_text = data.get('text', '') or ''
        else:
            err_detail = str(data.get('error', 'unknown'))
    except Exception as e:
        err_detail = str(e)
    return ok_asr, raw_text, err_detail, (time.perf_counter() - t0) * 1000


def _timed_sensevoice_emotion(audio_bytes: bytes) -> tuple[Optional[str], float]:
    """SenseVoice 情绪调用 wall 耗时（与 fetch_sensevoice_emotion_coarse 一致）。"""
    t0 = time.perf_counter()
    emo = fetch_sensevoice_emotion_coarse(audio_bytes)
    return emo, (time.perf_counter() - t0) * 1000


def run_asr_and_emotion_for_audio(
    audio_bytes: bytes, parallel: bool
) -> tuple[bool, str, str, Optional[str], List[Dict[str, Any]]]:
    """ASR + SenseVoice：parallel=True 时线程池并行；False 时先 ASR 后情绪（显存紧张时优先转写）。"""
    chunks: List[Dict[str, Any]] = []
    if parallel:
        t_par = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_asr = pool.submit(_timed_asr_transcribe, audio_bytes)
            fut_sv = pool.submit(_timed_sensevoice_emotion, audio_bytes)
            ok_asr, raw_text, err_detail, ms_asr = fut_asr.result()
            emotion_preset, ms_sv = fut_sv.result()
        wall_ms = (time.perf_counter() - t_par) * 1000
        chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
        chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
        chunks.extend(timing_chunk_elapsed('asr.parallel_asr_emotion', wall_ms))
        return ok_asr, raw_text, err_detail, emotion_preset, chunks
    ok_asr, raw_text, err_detail, ms_asr = _timed_asr_transcribe(audio_bytes)
    chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
    emotion_preset, ms_sv = _timed_sensevoice_emotion(audio_bytes)
    chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
    return ok_asr, raw_text, err_detail, emotion_preset, chunks


def check_service(url: str, name: str) -> dict:
    """探测下游服务 /health，供聚合健康检查使用。"""
    try:
        r = requests.get(f'{url}/health', timeout=3)
        data = r.json() if r.headers.get('content-type', '').startswith('application/json') else {'raw': r.text[:300]}
        return {'name': name, 'ok': r.status_code == 200 and data.get('ok', True), 'status_code': r.status_code, 'detail': data}
    except Exception as e:
        return {'name': name, 'ok': False, 'status_code': None, 'detail': {'error': str(e)}}


def write_status(payload: dict):
    """将最近一次聚合健康状态落盘，供 /ops/status 读取。"""
    payload['timestamp'] = datetime.utcnow().isoformat() + 'Z'
    STATUS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def _coerce_units(payload: dict) -> Dict[str, Any]:
    """稳健读取请求体中的 units 字段，确保结果是字典。"""
    units = payload.get('units', {})
    return units if isinstance(units, dict) else {}


def call_llm_with_retry(prompt: str, retries: int = 3, interval_s: int = 2) -> tuple[str, str]:
    """POST 本地 LLM 服务；失败重试。返回 (回复文本, 简短元信息字符串)。"""
    last_error = ''
    for _ in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(f'{LLM_URL}/v1/chat/completions', json={'prompt': prompt}, timeout=90)
            dt = int((time.time() - t0) * 1000)
            data = resp.json()
            if resp.status_code == 200 and data.get('ok'):
                text = (data.get('text') or '').strip() or '我在认真听，请再说一次。'
                return text, f'ok http={resp.status_code} elapsed_ms={dt}'
            last_error = data.get('error', f'status_{resp.status_code}')
        except Exception as e:
            last_error = str(e)
        time.sleep(interval_s)
    return f'LLM接口异常：{last_error}', f'fail last_error={last_error}'


def iter_llm_stream_token_text(prompt: str) -> Iterator[str]:
    """单次尝试：从 LLM 流式 NDJSON 产出 token 文本片段（生成器）。"""
    with requests.post(
        f'{LLM_URL}/v1/chat/completions/stream',
        json={'prompt': prompt},
        stream=True,
        timeout=120,
    ) as resp:
        if resp.status_code != 200:
            detail = resp.text[:500] if resp.text else f'status_{resp.status_code}'
            raise RuntimeError(detail)
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            typ = obj.get('type')
            if typ == 'token':
                yield str(obj.get('text', ''))
            elif typ == 'error':
                raise RuntimeError(str(obj.get('message', 'stream_error')))
            elif typ == 'end':
                if not obj.get('ok'):
                    raise RuntimeError('stream_end_not_ok')
                return


class ChatGraph:
    """对齐用户 Mermaid 目标流程图：ASR → 方言归一化 → 意图+槽位 (with clarification回路) → memory_retriever / 情绪 / Units / action / MCP 汇聚到 llm决策中枢 → 回复生成 / 高风险干预 → TTS / 数字人 / memory_writer。"""

    def __init__(self) -> None:
        self._dashscope_intent_slots = DashScopeStructuredIntentSlots()
        self._slot = SlotExtractor()
        if not DASHSCOPE_API_KEY:
            logger.warning(
                'DASHSCOPE_API_KEY is empty; intent+slots will fall back to general_chat until a key is set'
            )
        logger.info('intent+slots backend: dashscope model=%s', INTENT_LLM_MODEL)
        self._clarification = ClarificationService()
        self._units_detector = UnitsAnomalyDetector()
        self._action_executor = ActionExecutor()
        self._session_memory: Dict[str, List[str]] = {}
        self._pending_clarifications: Dict[str, Dict[str, Any]] = {}
        self._default_city = os.getenv('DEFAULT_CITY', '上海')
        self._mem0: MemoryBackend = LocalMem0Service()
        logger.info(
            'memory backend: Mem0 + Redis (vectors, llm=dashscope), mem0_write_async=%s',
            MEM0_WRITE_ASYNC
        )
        self._app = self._build_graph()

    def _write_memory_maybe_async(self, session_id: str, user_text: str, assistant_text: str) -> None:
        """mem0 写入：可选后台线程（MEM0_WRITE_ASYNC），避免阻塞响应尾部。"""
        if MEM0_WRITE_ASYNC:

            def _run() -> None:
                try:
                    self._mem0.write_memory(session_id, user_text, assistant_text)
                except Exception as e:
                    logger.exception('mem0 async write failed session=%s: %s', session_id, e)

            threading.Thread(target=_run, daemon=True).start()
        else:
            self._mem0.write_memory(session_id, user_text, assistant_text)

    def _node_timed(self, name: str, fn, state: ChatState) -> ChatState:
        """包装图节点：记录该节点 wall time（毫秒），经 operator.add 合并。"""
        t0 = time.perf_counter()
        out = fn(state)
        chunk = timing_chunk(name, t0)
        return {**_strip_node_timings(dict(out)), 'node_timings': chunk}

    def _build_graph(self):
        """编译 LangGraph，对齐用户提供的 Mermaid 目标流程图：支持 clarification 回路 (F-->D)、memory_retriever 独立节点、多输入汇聚到 llm决策中枢 (J)、MCP、response_generator 等。"""
        workflow = StateGraph(ChatState)

        # 核心节点映射 Mermaid
        workflow.add_node('emotion', lambda s: self._node_timed('emotion', self._emotion_node, s))  # G
        workflow.add_node('intent_slot', lambda s: self._node_timed('intent_slot', self._intent_slot_node, s))  # D
        workflow.add_node('clarify', lambda s: self._node_timed('clarify', self._clarify_node, s))  # F (will support loop)
        workflow.add_node('dialect_normalizer', lambda s: self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))  # C (stub for now)
        workflow.add_node('memory_retriever', lambda s: self._node_timed('memory_retriever', self._memory_retriever_node, s))  # E
        workflow.add_node('units', lambda s: self._node_timed('units', self._units_node, s))  # I
        workflow.add_node('mcp_content', lambda s: self._node_timed('mcp_content', self._mcp_content_node, s))  # N
        workflow.add_node('llm_decision_hub', self._llm_decision_hub_node)  # J (renamed from respond, convergence point)
        workflow.add_node('action', lambda s: self._node_timed('action', self._action_node, s))  # K
        workflow.add_node('response_generator', lambda s: self._node_timed('response_generator', self._response_generator_node, s))  # O
        workflow.add_node('high_risk_intervention', lambda s: self._node_timed('high_risk_intervention', self._high_risk_node, s))  # M

        workflow.set_entry_point('emotion')
        workflow.add_edge('emotion', 'intent_slot')

        # Clarification回路 (F --> D)
        workflow.add_conditional_edges(
            'intent_slot',
            self._route_after_slot,
            {'clarify': 'clarify', 'continue': 'memory_retriever'},
        )
        workflow.add_conditional_edges(
            'clarify',
            self._route_after_clarify,
            {'back_to_intent': 'intent_slot', 'to_hub': 'memory_retriever'},
        )

        workflow.add_edge('memory_retriever', 'llm_decision_hub')
        workflow.add_edge('units', 'llm_decision_hub')
        workflow.add_edge('mcp_content', 'llm_decision_hub')
        workflow.add_edge('action', 'llm_decision_hub')  # L and N feed into J

        workflow.add_edge('llm_decision_hub', 'response_generator')
        workflow.add_conditional_edges(
            'llm_decision_hub',
            self._route_high_risk,
            {'high_risk': 'high_risk_intervention', 'normal': 'response_generator'},
        )
        workflow.add_edge('response_generator', END)
        workflow.add_edge('high_risk_intervention', END)

        # Stub for dialect (called in API or before graph)
        # TODO: integrate dialect_normalizer as entry or after ASR in future

        return workflow.compile()

    def _emotion_node(self, state: ChatState) -> ChatState:
        """写入 state['emotion']：仅使用语音链路的 SenseVoice 预设；纯文本无预设时为 neutral。"""
        preset = (state.get('emotion_preset') or '').strip()
        if preset in ('neutral', 'negative', 'positive', 'curious'):
            state['emotion'] = preset
        else:
            state['emotion'] = 'neutral'
        return state

    def _intent_slot_node(self, state: ChatState) -> ChatState:
        """意图 + 槽位：首轮 DashScope 一次结构化；澄清轮 DashScope 槽位补全。"""
        session_id = state.get('session_id', 'default')
        text = state.get('user_text', '')
        pending = self._pending_clarifications.get(session_id)

        if pending:
            raw = text or ''
            t = raw.lower()
            if any(k in t for k in _EMERGENCY_KEYWORDS):
                intent = 'emergency'
                slots: Dict[str, str] = {}
            else:
                intent = pending.get('intent', 'general_chat')
                merged_slots = dict(pending.get('slots', {}))
                new_slots = self._dashscope_intent_slots.extract_clarification_slots(
                    intent, pending.get('missing_slots') or [], text
                )
                for k, v in new_slots.items():
                    if v and str(v).strip():
                        merged_slots[k] = str(v).strip()[:500]
                slots = merged_slots
                slots = _filter_slots_grounded_in_user_text(text, intent, slots)
                if intent == 'weather_query' and 'city' not in slots:
                    city = self._resolve_city_from_followup(session_id, text)
                    if city:
                        slots['city'] = city
        else:
            intent, slots = self._dashscope_intent_slots.extract(text)
            slots = _filter_slots_grounded_in_user_text(text, intent, slots)
            intent, slots = _apply_intent_keyword_rescue(text, intent, slots)
            slots = _filter_slots_grounded_in_user_text(text, intent, slots)

        missing = self._slot.missing_required(intent, slots)
        state['slots'] = slots
        state['intent'] = intent
        state['missing_slots'] = missing
        state['need_clarification'] = len(missing) > 0
        state['clarification_question'] = self._clarification.make_question(intent, missing) if missing else ''
        if missing:
            self._pending_clarifications[session_id] = {
                'intent': intent,
                'slots': dict(slots),
                'missing_slots': list(missing),
            }
        else:
            self._pending_clarifications.pop(session_id, None)
        return state

    def _route_after_slot(self, state: ChatState) -> str:
        """Updated to support target Mermaid: after intent_slot, go to clarify or memory_retriever (for convergence to llm决策中枢)."""
        if state.get('need_clarification', False):
            return 'clarify'
        return 'continue'  # maps to memory_retriever in new graph

    def _route_after_clarify(self, state: ChatState) -> str:
        """Support clarification loop (F --> D): if still missing slots, loop back to intent_slot; else proceed to hub."""
        if state.get('need_clarification', False):
            return 'back_to_intent'
        return 'to_hub'

    def _route_high_risk(self, state: ChatState) -> str:
        """Route from llm决策中枢: high risk to M, else normal to response_generator."""
        if state.get('high_risk_intervention', False) or state.get('risk_level') == 'high':
            return 'high_risk'
        return 'normal'

    def _clarify_node(self, state: ChatState) -> ChatState:
        """澄清分支 (F)：支持回路。如果仍缺失槽位，设置 flag 回 D；否则准备进入 llm决策中枢。"""
        q = state.get('clarification_question', '').strip()
        state['response'] = q or '为了更准确地帮你，我需要补充一点信息。'
        # For loop support in Mermaid (F --> D)
        if state.get('missing_slots'):
            state['need_clarification'] = True
        else:
            state['need_clarification'] = False
        return state

    def _dialect_normalizer_node(self, state: ChatState) -> ChatState:
        """C: 方言归一化 + 口语修正 (called from API or as node)."""
        text = state.get('user_text', '')
        state['normalized_text'] = normalize_asr_text(text)
        return state

    def _memory_retriever_node(self, state: ChatState) -> ChatState:
        """E: 独立 memory_retriever 节点，供 llm决策中枢汇聚。"""
        session_id = state['session_id']
        query = state.get('normalized_text') or state.get('user_text', '')
        short_memory = self._session_memory.get(session_id, [])
        state['memory_retrieved'] = self._compose_memory_window(
            session_id, query, short_memory, trace_phase='memory_retriever'
        )
        state['memory'] = state['memory_retrieved']
        return state

    def _mcp_content_node(self, state: ChatState) -> ChatState:
        """N: MCP内容服务 (当前用 Tavily 模拟，未来可换真实 MCP)。"""
        # Reuse existing tavily for now
        if should_search(state.get('user_text', '')):
            query = state.get('normalized_text') or state.get('user_text', '')
            data = tavily_search(query, state['session_id'], state.get('user_text', ''))
            state['mcp_context'] = build_search_context_from_tavily(data)
        else:
            state['mcp_context'] = ''
        return state

    def _llm_decision_hub_node(self, state: ChatState) -> ChatState:
        """J: llm决策中枢 - 融合 memory, 情绪, Units, MCP, action_result 等 (重构自旧 respond)。"""
        # For now, delegate to old prepare + respond logic; will be fully split in next todo
        prep = self._respond_prepare_before_llm(state)
        if prep[0] == 'memory':
            return {**_strip_node_timings(dict(state)), 'node_timings': prep[1]}
        _, info = prep
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(info['prompt'])
        llm_chunk = timing_chunk('respond.llm', t0)  # keep for timing compatibility
        return self._respond_finalize_after_llm(state, info, answer, llm_meta, llm_chunk)

    def _response_generator_node(self, state: ChatState) -> ChatState:
        """O: 回复生成 (当前与 llm 合并，未来可分离 post-processing)。"""
        # For now, response is already in state from hub; add draft if needed
        if not state.get('response'):
            state['response'] = state.get('response_draft', '已收到您的请求。')
        return state

    def _high_risk_node(self, state: ChatState) -> ChatState:
        """M: 高风险干预 (通知家属/护理中心)。"""
        state['high_risk_intervention'] = True
        if state.get('response'):
            state['response'] += '\n\n【系统高风险干预】已通知护理中心，请保持冷静。'
        return state

    def _resolve_city_from_followup(self, session_id: str, text: str) -> str:
        t = (text or '').strip()
        if not t:
            return ''
        deictic_words = ['我所在地', '我这里', '这边', '本地', '当地', '我这']
        if any(w in t for w in deictic_words):
            city = self._extract_city_from_recent_memory(session_id)
            return city or self._default_city
        return ''

    def _extract_city_from_recent_memory(self, session_id: str) -> str:
        memories = self._mem0.retrieve_memory(session_id, '我住在', limit=12)
        write_memory_retrieval_log(session_id, 'city_slot_hint', '我住在', memories)
        for line in memories:
            for pattern in [r'我住在([A-Za-z\u4e00-\u9fff]{2,12})', r'长期记忆:\s*我住在([A-Za-z\u4e00-\u9fff]{2,12})']:
                m = re.search(pattern, line)
                if m:
                    city = m.group(1).strip()
                    if city:
                        return city

        # 回退：扫描近期用户原文（由本地/官方后端各自提供）。
        for user_text in reversed(self._mem0.get_recent_user_texts(session_id, limit=16)):
            m = re.search(r'我住在([A-Za-z\u4e00-\u9fff]{2,12})', user_text)
            if m:
                city = m.group(1).strip()
                if city:
                    return city
        return ''

    def _units_node(self, state: ChatState) -> ChatState:
        """Units 异常检测节点：写入风险等级与异常列表。"""
        units = state.get('units', {}) or {}
        detected = self._units_detector.detect(units)
        state['units_alerts'] = detected.get('alerts', [])
        state['risk_level'] = detected.get('risk_level', 'low')
        return state

    def _respond_prepare_before_llm(
        self, state: ChatState
    ) -> tuple[str, List[Dict[str, Any]]] | tuple[str, Dict[str, Any]]:
        """返回 ('memory', timings) 或 ('llm', info)；在后者下 state 已写入 memory，尚未写 response。"""
        session_id = state['session_id']
        short_memory = self._session_memory.setdefault(session_id, [])

        user_text = state['user_text']
        intent = state.get('intent', 'general_chat')
        slots = state.get('slots', {})
        effective_user_text = user_text
        if intent == 'weather_query' and slots.get('city') and not any(k in user_text for k in ['天气', '气温', '温度']):
            effective_user_text = f"{slots.get('city')}今天天气怎么样"

        timing_parts: List[Dict[str, Any]] = []

        t_par = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_mem = pool.submit(
                self._compose_memory_window,
                session_id,
                effective_user_text,
                short_memory,
                trace_phase='respond_parallel',
            )
            fut_pref = pool.submit(self._answer_from_memory_if_possible, session_id, user_text)
            mem_win = fut_mem.result()
            memory_answer = fut_pref.result()
        timing_parts.extend(timing_chunk('respond.parallel_prefetch', t_par))
        state['memory'] = mem_win

        if memory_answer:
            state['search_context'] = ''
            state['response'] = memory_answer
            t0 = time.perf_counter()
            self._append_short_memory(session_id, short_memory, user_text, memory_answer)
            self._write_memory_maybe_async(session_id, effective_user_text, memory_answer)
            timing_parts.extend(timing_chunk('respond.persist_shortcut', t0))
            return 'memory', timing_parts

        search_attempted = should_search(effective_user_text)
        search_context = ''
        tavily_data: Dict[str, Any] = {}

        clock = format_clock_context()
        if search_attempted:
            t0 = time.perf_counter()
            tavily_query = f"{effective_user_text}\n（时间上下文：{clock}）"
            tavily_data = tavily_search(tavily_query, session_id=session_id, user_text=effective_user_text)
            search_context = build_search_context_from_tavily(tavily_data)
            if not search_context:
                err = tavily_data.get('error') or 'no snippets'
                search_context = f'联网检索(Tavily)未得到有效摘要或结果。原因: {err}'
            timing_parts.extend(timing_chunk('respond.tavily', t0))

        prompt = self._build_prompt(state, clock, search_context, user_text, effective_user_text)
        info: Dict[str, Any] = {
            'prompt': prompt,
            'search_attempted': search_attempted,
            'tavily_data': tavily_data,
            'clock': clock,
            'effective_user_text': effective_user_text,
            'user_text': user_text,
            'timing_parts': timing_parts,
            'search_context': search_context,
        }
        return 'llm', info

    def _respond_finalize_after_llm(
        self,
        state: ChatState,
        info: Dict[str, Any],
        answer: str,
        llm_meta: str,
        llm_timing_parts: List[Dict[str, Any]],
    ) -> ChatState:
        """检索审计、写回 state、短期记忆与 mem0。"""
        session_id = state['session_id']
        user_text = info['user_text']
        effective_user_text = info['effective_user_text']
        short_memory = self._session_memory.setdefault(session_id, [])
        search_attempted = info['search_attempted']
        tavily_data = info['tavily_data']
        prompt = info['prompt']
        search_context = info['search_context']
        timing_parts = list(info['timing_parts']) + list(llm_timing_parts)

        if search_attempted:
            prompt_snip = prompt[:6000] + ('\n...[prompt truncated]' if len(prompt) > 6000 else '')
            write_search_trace(
                f"[session] {session_id}\n[user] {user_text}\n"
                f"[effective_user] {effective_user_text}\n"
                f"[LLM] {llm_meta}\n"
                f"[LLM PROMPT]\n{prompt_snip}\n"
                f"[LLM RESPONSE]\n{answer[:4000]}{'...[truncated]' if len(answer)>4000 else ''}\n"
            )

        state['search_context'] = search_context
        state['response'] = answer
        t0 = time.perf_counter()
        self._append_short_memory(session_id, short_memory, user_text, answer)
        self._write_memory_maybe_async(session_id, effective_user_text, answer)
        timing_parts.extend(timing_chunk('respond.persist', t0))
        logger.info(
            'chat done session=%s emotion=%s search_attempted=%s tavily_hits=%s',
            session_id,
            state['emotion'],
            search_attempted,
            len(tavily_data.get('results') or []),
        )
        return {**_strip_node_timings(dict(state)), 'node_timings': timing_parts}

    def _respond_node(self, state: ChatState) -> ChatState:
        """可选 Tavily、组装 prompt、调用 LLM、写检索审计日志、更新 memory 与 response。"""
        prep = self._respond_prepare_before_llm(state)
        if prep[0] == 'memory':
            return {**_strip_node_timings(dict(state)), 'node_timings': prep[1]}
        _, info = prep
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(info['prompt'])
        llm_chunk = timing_chunk('respond.llm', t0)
        return self._respond_finalize_after_llm(state, info, answer, llm_meta, llm_chunk)

    def _compose_memory_window(
        self,
        session_id: str,
        query_text: str,
        short_memory: List[str],
        *,
        trace_phase: str = 'compose',
    ) -> List[str]:
        """组合长期记忆 + 短期记忆窗口，统一长度限制。"""
        long_memory = self._mem0.retrieve_memory(session_id, query_text, limit=4)
        recent_memory = short_memory[-4:]
        merged = (long_memory + recent_memory)[-6:]
        write_memory_retrieval_log(session_id, trace_phase, query_text, long_memory, merged)
        return merged

    def _append_short_memory(self, session_id: str, short_memory: List[str], user_text: str, assistant_text: str) -> None:
        """统一维护会话短期记忆，避免重复代码。"""
        short_memory.extend([f"用户: {user_text}", f"助手: {assistant_text}"])
        self._session_memory[session_id] = short_memory[-20:]

    @staticmethod
    def _emotion_support_instructions(emotion: str) -> str:
        """按粗粒度情绪给出「有温度」的回复风格约束（不显式输出情绪名）。"""
        if emotion == 'negative':
            return (
                '用户语气可能偏低落或不适。请先简短共情（不必复述对方原话），避免说教、指责或轻描淡写；'
                '语气柔和、句子偏短；可给出一两条力所能及的小建议；不要用「你应该开心」类否定感受的表述。'
            )
        if emotion == 'positive':
            return '用户语气较积极。可自然呼应这份积极，保持亲切，但不要夸张奉承。'
        if emotion == 'curious':
            return '用户像在提问或探索。先直接回应问题核心，再视需要补充一两句引导。'
        return '保持耐心、尊重，用语简单清楚。'

    def _build_prompt(
        self,
        state: ChatState,
        clock: str,
        search_context: str,
        user_text: str,
        effective_user_text: str,
    ) -> str:
        """Updated to truly fuse all upstream per target Mermaid: normalized_text (C), memory_retrieved (E), mcp_context (N), units, emotion (G), action_result (L), high_risk (M). llm决策中枢 now has complete context."""
        emo = state.get('emotion', 'neutral')
        style = self._emotion_support_instructions(emo)
        normalized = state.get('normalized_text', user_text)
        memory_str = ' | '.join(state.get('memory_retrieved', state.get('memory', []))[:6])
        mcp_str = state.get('mcp_context', search_context) or '无'
        return (
            f"当前系统时间：{clock}\n"
            '你是一个面向老年用户的耐心、共情助手（四川方言用户）。\n'
            '请给出简洁、温和、可执行的建议，优先使用 normalized_text 和检索/MCP 结果。\n'
            '融合所有上游：memory_retriever、情绪识别、Units异常、action_result、MCP内容服务。\n'
            '若有高风险，优先干预文案。\n'
            f"方言归一化后文本 (C): {normalized}\n"
            f"用户情绪(内部参考，不要直接说出): {emo}\n"
            f"回复风格与情感支持: {style}\n"
            f"当前意图: {state.get('intent', 'general_chat')}\n"
            f"已提取槽位: {json.dumps(state.get('slots', {}), ensure_ascii=False)}\n"
            f"Units风险等级: {state.get('risk_level', 'low')}，异常: {', '.join(state.get('units_alerts', []) or ['无'])}\n"
            f"记忆检索 (E): {memory_str or '无'}\n"
            f"MCP/检索参考 (N): {mcp_str}\n"
            f"Action result (L): {state.get('action_result', '无')}\n"
            f"用户原始输入: {user_text}\n"
            f"系统补全任务: {effective_user_text}\n"
            '请直接回复用户；体现关心；如果高风险，在回复中包含干预说明。不要输出标签。'
        )

    def _answer_from_memory_if_possible(self, session_id: str, user_text: str) -> str:
        t = (user_text or '').strip()
        if not t:
            return ''
        ask_like = any(k in t for k in ['我喜欢什么', '我最喜欢什么', '我的喜好', '我喜欢吃什么'])
        if not ask_like:
            return ''

        memories = self._mem0.retrieve_memory(session_id, '喜欢 讨厌 不喜欢', limit=12)
        write_memory_retrieval_log(session_id, 'preference_shortcut', '喜欢 讨厌 不喜欢', memories)
        likes: List[str] = []
        dislikes: List[str] = []
        for line in memories:
            txt = line.replace('长期记忆:', '').replace('对话记忆:', '').strip()
            m_like = re.search(r'(?:我最喜欢吃|我最喜欢|我喜欢吃|我喜欢)([^，。；,.!?！？\n]{1,20})', txt)
            if m_like:
                v = m_like.group(1).replace('的水果是', '').replace('是', '').strip()
                if v and v not in likes:
                    likes.append(v)
            m_dislike = re.search(r'(?:我不喜欢吃|我不喜欢|我讨厌吃|我讨厌|很讨厌吃|很讨厌)([^，。；,.!?！？\n]{1,20})', txt)
            if m_dislike:
                v = m_dislike.group(1).replace('的水果是', '').replace('是', '').strip()
                if v and v not in dislikes:
                    dislikes.append(v)

        if not likes and not dislikes:
            return ''

        if likes and dislikes:
            return f"根据我记住的信息，你喜欢{likes[0]}，不喜欢{dislikes[0]}。"
        if likes:
            return f"根据我记住的信息，你喜欢{likes[0]}。"
        return f"根据我记住的信息，你不喜欢{dislikes[0]}。"

    def _action_node(self, state: ChatState) -> ChatState:
        """动作执行节点：普通动作 / 高风险干预。"""
        plan = self._action_executor.execute(state)
        state['action_plan'] = plan
        state['action_result'] = plan.get('result', '')

        if plan.get('action_type') == 'high_risk_intervention':
            state['response'] = (
                f"{state.get('response', '')}\n\n"
                f"【系统干预】{plan.get('result', '')}"
            ).strip()
        logger.info(
            'action done session=%s action_type=%s severity=%s risk_level=%s',
            state.get('session_id'),
            plan.get('action_type'),
            plan.get('severity'),
            state.get('risk_level'),
        )
        return state

    def _init_run_state(self, session_id: str, user_text: str, units: Optional[Dict[str, Any]]) -> ChatState:
        return {
            'session_id': session_id,
            'user_text': user_text,
            'emotion_preset': '',
            'emotion': 'neutral',
            'intent': 'general_chat',
            'slots': {},
            'missing_slots': [],
            'need_clarification': False,
            'clarification_question': '',
            'units': units or {},
            'units_alerts': [],
            'risk_level': 'low',
            'action_plan': {},
            'action_result': '',
            'memory': [],
            'search_context': '',
            'response': '',
            'node_timings': [],
        }

    def _stream_response_payload(
        self, session_id: str, user_text: str, state: ChatState, pipeline_wall_ms: float
    ) -> dict:
        """与 run() 返回字段对齐（供流式 done 事件）；node_timings 由 _stream_emit_done 覆盖。"""
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': state.get('response', ''),
            'risk_level': state.get('risk_level', 'low'),
            'units_alerts': state.get('units_alerts', []),
            'action_result': state.get('action_result', ''),
            'action_plan': state.get('action_plan', {}),
            'node_timings': list(state.get('node_timings') or []),
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }

    def _stream_emit_done(
        self,
        session_id: str,
        user_text: str,
        state: ChatState,
        pipeline_wall_ms: float,
        trace_source: str,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]],
    ) -> dict:
        merged = list(extra_node_timings_prefix or []) + list(state.get('node_timings') or [])
        timing_md = build_timing_markdown(merged, pipeline_wall_ms)
        write_node_timing_trace(trace_source, session_id, user_text, pipeline_wall_ms, timing_md)
        body = self._stream_response_payload(session_id, user_text, state, pipeline_wall_ms)
        body['node_timings'] = merged
        return {'type': 'done', **body}

    def iter_stream_events(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]] = None,
        trace_source: str = 'text_stream',
        emotion_preset: Optional[str] = None,
    ) -> Iterator[dict]:
        """NDJSON 流：先 optional token，最后一条 type=done 与 /api/chat/text 对齐。"""
        t_wall = time.perf_counter()
        s = self._init_run_state(session_id, user_text, units)
        if emotion_preset:
            s['emotion_preset'] = emotion_preset
        s = merge_chat_state_timings(s, self._node_timed('emotion', self._emotion_node, s))
        s = merge_chat_state_timings(s, self._node_timed('intent_slot', self._intent_slot_node, s))
        if s.get('need_clarification'):
            s = merge_chat_state_timings(s, self._node_timed('clarify', self._clarify_node, s))
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream clarify session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            return

        s = merge_chat_state_timings(s, self._node_timed('units', self._units_node, s))

        prep = self._respond_prepare_before_llm(s)
        if prep[0] == 'memory':
            s = merge_chat_state_timings(s, {'node_timings': prep[1]})
            s = merge_chat_state_timings(s, self._node_timed('action', self._action_node, s))
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            return

        info = prep[1]
        t_llm = time.perf_counter()
        pieces: List[str] = []
        llm_meta = 'ok stream'
        try:
            for piece in iter_llm_stream_token_text(info['prompt']):
                if piece:
                    pieces.append(piece)
                    yield {'type': 'token', 'text': piece}
            answer = ''.join(pieces).strip() or '我在认真听，请再说一次。'
        except Exception as e:
            logger.warning('llm stream failed session=%s err=%s', session_id, e)
            answer = f'LLM流式异常：{e}'
            llm_meta = f'stream_fail {e}'
        llm_chunk = timing_chunk('respond.llm', t_llm)
        fin = self._respond_finalize_after_llm(s, info, answer, llm_meta, llm_chunk)
        s = merge_chat_state_timings(s, fin)
        s = merge_chat_state_timings(s, self._node_timed('action', self._action_node, s))
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'stream chat done session=%s wall_ms=%.2f',
            session_id,
            pipeline_wall_ms,
        )
        yield self._stream_emit_done(
            session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
        )

    def run(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        emotion_preset: Optional[str] = None,
    ) -> dict:
        """对外入口：执行整图，返回 session_id、user_text、response（不含 emotion）。"""
        init_state = self._init_run_state(session_id, user_text, units)
        if emotion_preset:
            init_state['emotion_preset'] = emotion_preset
        t_wall = time.perf_counter()
        result = self._app.invoke(init_state)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        timings = list(result.get('node_timings') or [])
        timing_md = build_timing_markdown(timings, pipeline_wall_ms)
        write_node_timing_trace('text', session_id, user_text, pipeline_wall_ms, timing_md)
        logger.info(
            'pipeline_wall_ms=%.2f node_timings=%s',
            pipeline_wall_ms,
            json.dumps(timings, ensure_ascii=False),
        )
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': result['response'],
            'risk_level': result.get('risk_level', 'low'),
            'units_alerts': result.get('units_alerts', []),
            'action_result': result.get('action_result', ''),
            'action_plan': result.get('action_plan', {}),
            'node_timings': timings,
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }


app = FastAPI(title='LangGraph ChatRobot')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])
chat_graph = ChatGraph()
frontend_dir = Path(__file__).resolve().parents[1] / 'frontend'
app.mount('/static', StaticFiles(directory=str(frontend_dir)), name='static')


@app.get('/')
def index() -> FileResponse:
    """返回 Web 前端入口页。"""
    return FileResponse(frontend_dir / 'index.html')


@app.get('/health')
def health() -> dict:
    """聚合本服务与 LLM/ASR 探活、检索配置、时钟与日志路径，并刷新 status 文件。"""
    data = {
        'chat_api': {'ok': True},
        'llm': check_service(LLM_URL, 'llm'),
        'asr': check_service(ASR_URL, 'asr'),
        'sensevoice_emotion': check_service(SENSEVOICE_EMOTION_URL, 'sensevoice_emotion'),
        'search': {'provider': 'tavily', 'configured': bool(TAVILY_API_KEY)},
        'clock': {'tz': TZ_NAME, 'now': format_clock_context()},
        'log_files': {
            'chat': str(LOG_PATH),
            'search_pipeline': str(SEARCH_LOG_PATH),
            'memory_retrieval': str(MEMORY_RETRIEVAL_LOG_PATH),
            'node_timing': str(NODE_TIMING_LOG_PATH),
            'llm': '/app/chatrobot_system/logs/llm_service.log',
            'asr': '/app/chatrobot_system/logs/asr_service.log',
            'sensevoice_emotion': '/app/chatrobot_system/logs/sensevoice_emotion.log',
            'status': str(STATUS_PATH),
        },
    }
    write_status(data)
    return data


@app.get('/ops/search-log')
def ops_search_log(lines: int = 80) -> dict:
    """返回 search_pipeline.log 尾部若干行，便于运维抽查。"""
    if not SEARCH_LOG_PATH.exists():
        return {'ok': False, 'error': 'search log not found'}
    raw = SEARCH_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 500)) :]
    return {'ok': True, 'path': str(SEARCH_LOG_PATH), 'tail': tail}


@app.get('/ops/memory-retrieval-log')
def ops_memory_retrieval_log(lines: int = 120) -> dict:
    """返回 memory_retrieval.log 尾部若干行（记忆检索 query + 命中条）。"""
    if not MEMORY_RETRIEVAL_LOG_PATH.exists():
        return {'ok': False, 'error': 'memory retrieval log not found'}
    raw = MEMORY_RETRIEVAL_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 800)) :]
    return {'ok': True, 'path': str(MEMORY_RETRIEVAL_LOG_PATH), 'tail': tail}


@app.get('/ops/status')
def ops_status() -> dict:
    """读取 health 最近一次写入的 JSON 快照。"""
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text(encoding='utf-8'))
    return {'error': 'status_not_ready'}


@app.post('/api/chat/text')
def chat_text(payload: dict):
    """文本对话：body 含 session_id、text。"""
    units = _coerce_units(payload)
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    return chat_graph.run(session_id, payload.get('text', '').strip() or '你好', units=units)


@app.post('/api/chat/text/stream')
def chat_text_stream(payload: dict):
    """文本对话流式：NDJSON。含 type=token 的增量与最后一条 type=done（字段同 chat_text）。"""
    units = _coerce_units(payload)
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    text = payload.get('text', '').strip() or '你好'

    def gen() -> Iterator[str]:
        for evt in chat_graph.iter_stream_events(session_id, text, units=units):
            yield json.dumps(evt, ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


@app.post('/api/chat/audio')
async def chat_audio(file: UploadFile = File(...), session_id: str = Form('default')):
    """上传音频 → ASR 与 SenseVoice 情绪（默认可并行）→ 与文本链路相同的图推理。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes, CHAT_AUDIO_ASR_EMOTION_PARALLEL
    )
    pre_asr.extend(asr_emo_chunks)

    if ok_asr:
        t_norm = time.perf_counter()
        text = normalize_asr_text(raw_text)
        pre_asr.extend(timing_chunk('asr.normalize', t_norm))
        if not text.strip():
            text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
    else:
        text = f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown'

    out = chat_graph.run(resolve_session_id(session_id), text, emotion_preset=emotion_preset)
    pipeline_wall_ms = (time.perf_counter() - t_pipeline) * 1000
    merged = pre_asr + list(out.get('node_timings') or [])
    out['node_timings'] = merged
    timing_md = build_timing_markdown(merged, pipeline_wall_ms)
    write_node_timing_trace('audio', resolve_session_id(session_id), out.get('user_text', ''), pipeline_wall_ms, timing_md)
    out['pipeline_wall_ms'] = round(pipeline_wall_ms, 2)
    return out


@app.post('/api/chat/audio/stream')
async def chat_audio_stream(file: UploadFile = File(...), session_id: str = Form('default')):
    """上传音频 → ASR 与 SenseVoice（默认可并行）→ NDJSON 流；首行可为 transcript。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes, CHAT_AUDIO_ASR_EMOTION_PARALLEL
    )
    pre_asr.extend(asr_emo_chunks)

    if ok_asr:
        t_norm = time.perf_counter()
        text = normalize_asr_text(raw_text)
        pre_asr.extend(timing_chunk('asr.normalize', t_norm))
        if not text.strip():
            text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
    else:
        text = f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown'

    sid = resolve_session_id(session_id)

    def gen() -> Iterator[str]:
        yield json.dumps({'type': 'transcript', 'user_text': text}, ensure_ascii=False) + '\n'
        for evt in chat_graph.iter_stream_events(
            sid,
            text,
            extra_node_timings_prefix=pre_asr,
            trace_source='audio_stream',
            emotion_preset=emotion_preset,
        ):
            if evt.get('type') == 'done':
                wall = (time.perf_counter() - t_pipeline) * 1000
                evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
            yield json.dumps(evt, ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


@app.post('/api/chat/audio/chunk')
async def chat_audio_chunk(
    file: UploadFile = File(...),
    session_id: str = Form('default'),
    chunk_id: int = Form(0),
    is_final: bool = Form(False)
):
    """VAD流式支持：接收前端VAD分片的音频chunk，进行ASR并累积transcript。
    - chunk_id: 分片序号，用于调试
    - is_final: 是否为最后一个chunk（句子结束），触发完整对话流
    返回 NDJSON，支持实时transcript更新。目标单次ASR <800ms。
    """
    t_start = time.perf_counter()
    sid = resolve_session_id(session_id)
    pre_asr: List[Dict[str, Any]] = []
    logger.info('audio_chunk session=%s chunk=%s final=%s', sid, chunk_id, is_final)

    try:
        t_upload = time.perf_counter()
        audio_bytes = await file.read()
        pre_asr.extend(timing_chunk('asr.upload_read', t_upload))

        # 使用现有ASR管道处理分片（优化短音频，目标<800ms）
        ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
            audio_bytes, CHAT_AUDIO_ASR_EMOTION_PARALLEL
        )
        pre_asr.extend(asr_emo_chunks)

        if ok_asr:
            t_norm = time.perf_counter()
            raw_text = normalize_asr_text(raw_text)
            pre_asr.extend(timing_chunk('asr.normalize', t_norm))
            if not raw_text.strip():
                raw_text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
        else:
            raw_text = f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown'

        # 合并到session累积文本
        full_text = merge_incremental_transcript(sid, raw_text, is_final=is_final)

        if is_final:
            clear_audio_session(sid)  # 清理会话状态
            def gen() -> Iterator[str]:
                yield json.dumps({
                    'type': 'transcript',
                    'user_text': full_text,
                    'is_final': True,
                    'chunk_id': chunk_id
                }, ensure_ascii=False) + '\n'

                for evt in chat_graph.iter_stream_events(
                    sid,
                    full_text,
                    extra_node_timings_prefix=pre_asr,
                    trace_source='audio_chunk_final',
                    emotion_preset=emotion_preset,
                ):
                    if evt.get('type') == 'done':
                        wall = (time.perf_counter() - t_start) * 1000
                        evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
                    yield json.dumps(evt, ensure_ascii=False) + '\n'
            return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')
        else:
            # 非final chunk：返回partial更新给前端VAD实时反馈
            return {
                'type': 'partial_transcript',
                'user_text': full_text,
                'chunk_id': chunk_id,
                'is_final': False,
                'asr_ms': round((time.perf_counter() - t_start) * 1000, 2),
                'node_timings': pre_asr
            }

    except Exception as e:
        logger.exception('audio_chunk failed session=%s chunk=%s: %s', sid, chunk_id, e)
        clear_audio_session(sid)
        return {
            'type': 'error',
            'error': str(e),
            'user_text': '语音识别异常，请重试'
        }
