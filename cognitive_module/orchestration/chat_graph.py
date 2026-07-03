"""LangGraph chat orchestration runtime.

The current graph still depends on the established helper functions and service
objects initialized by ``cognitive_module.main``. ``bind_runtime`` injects those
symbols during app startup so moving the class is behavior-preserving while the
node groups are split in later passes.
"""
from __future__ import annotations

import os
import re
import threading
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from memory.query_classifier import classify_memory_query
try:
    from llm_module.provider_config import get_intent_provider_config
except Exception:  # pragma: no cover - optional in script-style imports
    get_intent_provider_config = None  # type: ignore

try:
    from cognitive_module.orchestration.dialogue_policy import (
        apply_critic,
        build_critic_prompt,
        build_policy_prompt,
        json_object_from_text as dialogue_json_object_from_text,
        normalize_critic,
        normalize_policy,
    )
except Exception:
    from orchestration.dialogue_policy import (
        apply_critic,
        build_critic_prompt,
        build_policy_prompt,
        json_object_from_text as dialogue_json_object_from_text,
        normalize_critic,
        normalize_policy,
    )

_RUNTIME: Any = None
_DYNAMIC_RUNTIME_NAMES = {
    'TTS_STREAM_ENABLED',
    'DIGITAL_HUMAN_CLIENT_ENABLED',
    'DIGITAL_HUMAN_STREAM_MODE',
    'DIGITAL_HUMAN_WEBRTC_ICE_SERVERS',
    'TAVILY_API_KEY',
    'SEARXNG_BASE_URL',
    '_generate_digital_human',
    'call_llm_with_retry',
    'iter_llm_stream_token_text',
    '_post_tts_segment_pcm',
    '_iter_tts_segment_stream_events',
    'TTS_REALTIME_STREAM_ENABLED',
    'search_web',
    'tavily_search',
}


def bind_runtime(runtime: Any) -> type:
    """Bind main-module helpers used by ChatGraph methods and return the class."""
    global _RUNTIME
    _RUNTIME = runtime
    for key, value in runtime.__dict__.items():
        if not key.startswith('__'):
            globals()[key] = value
    return ChatGraph


def _sync_runtime_dynamic() -> None:
    """Refresh monkeypatch-sensitive runtime names from cognitive_module.main."""
    if _RUNTIME is None:
        return
    for key in _DYNAMIC_RUNTIME_NAMES:
        if hasattr(_RUNTIME, key):
            globals()[key] = getattr(_RUNTIME, key)
    _sync_tts_streamer_runtime_globals()


def _sync_tts_streamer_runtime_globals() -> None:
    streamer = globals().get('TTSAudioEventStreamer')
    init = getattr(streamer, '__init__', None)
    streamer_globals = getattr(init, '__globals__', None)
    if not isinstance(streamer_globals, dict):
        return
    for key in (
        '_post_tts_segment_pcm',
        '_iter_tts_segment_stream_events',
        'TTS_STREAM_ENABLED',
        'TTS_REALTIME_STREAM_ENABLED',
    ):
        if key in globals():
            streamer_globals[key] = globals()[key]


def _persona_prompt_block(persona: Any) -> str:
    if not isinstance(persona, dict) or not persona:
        return ''
    display_name = str(persona.get('display_name') or persona.get('name') or '家属陪伴').strip() or '家属陪伴'
    relation_type = str(persona.get('relation_type') or 'family').strip() or 'family'
    user_call = str(persona.get('user_call') or '').strip()
    self_call = str(persona.get('self_call') or '我').strip() or '我'
    prompt_style = str(persona.get('prompt_style') or '模拟老人的家属进行陪伴，语气亲近、自然、稳重。').strip() or '模拟老人的家属进行陪伴，语气亲近、自然、稳重。'
    call_line = f"你对用户的称呼是“{user_call}”。\n" if user_call else ''
    return (
        f"当前你需要模拟“{display_name}”这个家属角色与用户交流。\n"
        f"你与用户的关系是“{relation_type}”。\n"
        f"{call_line}"
        f"你的自称是“{self_call}”。\n"
        f"你的说话风格是：“{prompt_style}”。\n"
        "请自然、亲切地回复，但不要声称自己就是现实中的亲属本人。\n"
        "如果出现健康异常、紧急情况或高风险内容，应优先遵循现有安全处理流程。\n"
    )


def _estimate_text_tokens(text: Any) -> int:
    value = str(text or '').strip()
    if not value:
        return 0
    cjk_chars = len(re.findall(r'[\u4e00-\u9fff]', value))
    latin_words = len(re.findall(r'[A-Za-z0-9_]+', value))
    other_chars = len(re.findall(r'[^\s\u4e00-\u9fffA-Za-z0-9_]', value))
    estimate = int(round(cjk_chars / 1.7 + latin_words + other_chars / 3.0))
    return max(1, estimate)


def _conversation_model_name(state: dict[str, Any]) -> str:
    decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
    candidates = (
        state.get('model_name'),
        state.get('llm_model'),
        decision.get('model_name'),
        decision.get('llm_model'),
        os.getenv('CHATROBOT_RESPONSE_MODEL_NAME'),
        os.getenv('DEEPSEEK_LLM_MODEL'),
        os.getenv('DASHSCOPE_LLM_MODEL'),
        os.getenv('LLM_MODEL_ID'),
        os.getenv('INTENT_LLM_MODEL'),
        'unknown',
    )
    for item in candidates:
        value = str(item or '').strip()
        if value:
            return value
    return 'unknown'


def _retrieved_preference_subject(content: str) -> str:
    value = str(content or '').strip()
    value = re.sub(r'^(?:用户|我)(?:最|平时|比较|很|挺|蛮|特别)?(?:不太|不|很不|特别不)?喜欢', '', value)
    value = re.sub(r'^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)', '', value)
    value = re.sub(r'^(?:听|吃|喝|看|用|玩|做)', '', value)
    return value.strip(' ，。；,.!?！？\n')


def _retrieved_preference_polarity(content: str) -> str:
    value = str(content or '')
    if re.search(r'^(?:用户|我)(?:不太|不|很不|特别不)喜欢', value):
        return 'negative'
    if re.search(r'^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)', value):
        return 'negative'
    if '不喜欢' in value or '讨厌' in value:
        return 'negative'
    if '喜欢' in value or '爱' in value:
        return 'positive'
    return 'unknown'


def _mark_retrieved_preference_conflicts(memory_context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_subject: dict[str, dict[str, list[int]]] = {}
    for idx, item in enumerate(memory_context):
        memory_type = str(item.get('type') or (item.get('metadata') or {}).get('memory_type') or '').strip()
        if memory_type != 'preference':
            continue
        text = str(item.get('memory_text') or item.get('text') or '').strip()
        subject = _retrieved_preference_subject(text)
        polarity = _retrieved_preference_polarity(text)
        if not subject or polarity == 'unknown':
            continue
        by_subject.setdefault(subject, {}).setdefault(polarity, []).append(idx)
    conflict_indexes: set[int] = set()
    for subject, groups in by_subject.items():
        if groups.get('positive') and groups.get('negative'):
            conflict_indexes.update(groups['positive'])
            conflict_indexes.update(groups['negative'])
            for idx in groups['positive'] + groups['negative']:
                metadata = dict(memory_context[idx].get('metadata') or {})
                metadata['conflict'] = True
                metadata['conflict_type'] = 'preference_polarity'
                metadata['conflict_subject'] = subject
                memory_context[idx]['metadata'] = metadata
                memory_context[idx]['conflict'] = True
    return [memory_context[idx] for idx in sorted(conflict_indexes)]


class ChatGraph:
    """对齐用户 Mermaid 目标流程图：ASR → 方言归一化 → 意图+槽位 (with clarification回路) → memory_retriever / 情绪 / Units / action / MCP 汇聚到 llm决策中枢 → 回复生成 / 高风险干预 → TTS / 数字人 / memory_writer。"""

    def __init__(self) -> None:
        self._dashscope_intent_slots = DashScopeStructuredIntentSlots()
        self._slot = SlotExtractor()
        intent_provider = get_intent_provider_config() if get_intent_provider_config is not None else None
        intent_key = str(getattr(intent_provider, 'api_key', '') or DASHSCOPE_API_KEY or '').strip()
        intent_backend = str(getattr(intent_provider, 'backend', 'dashscope') or 'dashscope')
        intent_model = str(getattr(intent_provider, 'model', INTENT_LLM_MODEL) or INTENT_LLM_MODEL)
        if not intent_key:
            logger.warning(
                '%s API key is empty; intent+slots will use fixed-schema rule fallback until a key is set',
                intent_backend,
            )
        logger.info('intent+slots backend: %s model=%s', intent_backend, intent_model)
        self._clarification = ClarificationService()
        self._units_detector = SensorUnitsAnomalyDetector() if SensorUnitsAnomalyDetector is not None else UnitsAnomalyDetector()
        self._reminder_tool = ReminderTool() if ReminderTool is not None else None
        self._action_executor = ActionExecutor(reminder_tool=self._reminder_tool)
        self._reminder_startup_checked_sessions: set[str] = set()
        self._reminder_scheduler = None
        if self._reminder_tool is not None and ReminderBackgroundScheduler is not None:
            try:
                interval = int(os.getenv('REMINDER_BACKGROUND_INTERVAL_SECONDS', '60'))
            except ValueError:
                interval = 60
            self._reminder_scheduler = ReminderBackgroundScheduler(self._reminder_tool, interval_seconds=interval)
            if os.getenv('REMINDER_BACKGROUND_TIMER_ENABLED', '1').strip().lower() not in {'0', 'false', 'no', 'off'}:
                self._reminder_scheduler.start()
        self._session_memory: Dict[str, List[str]] = {}
        self._session_working_context: Dict[str, Dict[str, Any]] = {}
        self._memory_cleanup_running: set[str] = set()
        self._memory_cleanup_lock = threading.Lock()
        self._pending_clarifications: Dict[str, Dict[str, Any]] = {}
        self._session_turns: Dict[str, int] = {}
        self._turn_lock = threading.Lock()
        self._active_streams: Dict[str, str] = {}
        self._default_city = os.getenv('DEFAULT_CITY', '上海')
        self._weather_cache = WeatherCache(WEATHER_CACHE_PATH)
        prefetch_cities = WEATHER_PREFETCH_CITIES or [self._default_city]
        if self._default_city and self._default_city not in prefetch_cities:
            prefetch_cities.append(self._default_city)
        self._weather_cache.start_prefetch(prefetch_cities)
        self._memory_top_k = max(1, int(os.getenv('MEMORY_TOP_K', '5')))
        self._memory_min_score = max(0.0, min(1.0, float(os.getenv('MEMORY_MIN_SCORE', '0.3'))))
        self._memory_backend_mode = 'fallback_in_memory'
        self._memory_backend_degraded = True
        self._memory_backend_reason = 'not_initialized'
        try:
            if RedisLocalMem0Service is None:
                raise RuntimeError('RedisLocalMem0Service import failed')
            self._mem0 = RedisLocalMem0Service(user_id=PRIMARY_USER_ID if SINGLE_USER_MODE else 'default')
            health = self._mem0.health_check() if hasattr(self._mem0, 'health_check') else {}
            self._memory_backend_mode = str(health.get('mode') or 'mem0')
            self._memory_backend_degraded = bool(getattr(self._mem0, 'degraded', False))
            self._memory_backend_reason = str(getattr(self._mem0, 'reason', '') or '')
            logger.info(
                'memory backend: %s degraded=%s reason=%s mem0_write_async=%s',
                self._memory_backend_mode,
                self._memory_backend_degraded,
                self._memory_backend_reason or 'ok',
                MEM0_WRITE_ASYNC,
            )
        except Exception as e:
            memory_backend = os.getenv('MEMORY_BACKEND', 'scopemem').strip().lower()
            scopemem_profile = os.getenv('SCOPEMEM_PROFILE', 'full').strip().replace('-', '_').lower()
            if memory_backend == 'scopemem' and scopemem_profile == 'full':
                logger.exception('ScopeMem full profile init failed; refusing fallback: %s', e)
                raise
            logger.exception('local Mem0 init failed; falling back to in-process memory: %s', e)
            self._mem0 = FallbackMemoryService()
            self._memory_backend_mode = 'fallback_in_memory'
            self._memory_backend_degraded = True
            self._memory_backend_reason = str(e)
        self._app = self._build_graph()

    def _memory_backend_health(self) -> Dict[str, Any]:
        if hasattr(self._mem0, 'health_check'):
            try:
                health = dict(self._mem0.health_check())
                health.setdefault('mode', self._memory_backend_mode)
                health.setdefault('degraded', self._memory_backend_degraded)
                health.setdefault('reason', self._memory_backend_reason)
                health.setdefault('last_error', self._memory_backend_reason)
                health.setdefault('single_user_mode', SINGLE_USER_MODE)
                health.setdefault('primary_user_id', PRIMARY_USER_ID)
                health.setdefault('user_id_strategy', 'single_user_mode' if SINGLE_USER_MODE else 'session_based')
                health.setdefault('write_enabled', not bool(health.get('degraded', False)))
                health.setdefault('retrieve_enabled', True)
                health.setdefault('redis', {})
                health.setdefault('embedding', {})
                return health
            except Exception as exc:
                logger.exception('memory health check failed: %s', exc)
        return {
            'ok': False,
            'mode': self._memory_backend_mode,
            'degraded': True,
            'reason': self._memory_backend_reason,
            'last_error': self._memory_backend_reason,
            'single_user_mode': SINGLE_USER_MODE,
            'primary_user_id': PRIMARY_USER_ID,
            'user_id_strategy': 'single_user_mode' if SINGLE_USER_MODE else 'session_based',
            'write_enabled': False,
            'retrieve_enabled': False,
            'redis': {},
            'embedding': {},
        }

    def memory_health(self) -> Dict[str, Any]:
        return self._memory_backend_health()

    def weather_cache_status(self) -> Dict[str, Any]:
        return self._weather_cache.status()

    def begin_turn_context(
        self,
        session_id: str,
        *,
        client_turn_id: int | None = None,
        input_stream_id: str = '',
        device_sn: str = '',
        digital_human_transport: str = '',
    ) -> Dict[str, Any]:
        sid = str(session_id or 'default')
        with self._turn_lock:
            turn_id = int(self._session_turns.get(sid, 0)) + 1
            self._session_turns[sid] = turn_id
            stream_id = f'stream_{uuid4().hex}'
            self._active_streams[sid] = stream_id
        return {
            'session_id': sid,
            'turn_id': turn_id,
            'stream_id': stream_id,
            'client_turn_id': client_turn_id,
            'input_stream_id': str(input_stream_id or '').strip(),
            'device_sn': str(device_sn or '').strip(),
            'digital_human_transport': str(digital_human_transport or '').strip(),
        }

    def is_turn_current(self, session_id: str, turn_id: int, stream_id: str) -> bool:
        sid = str(session_id or 'default')
        current_stream = str(self._active_streams.get(sid) or '')
        if not current_stream:
            return True
        return current_stream == str(stream_id or '') and int(self._session_turns.get(sid, 0) or 0) == int(turn_id or 0)

    def _register_reminder_session(self, session_id: str) -> str:
        resolved_session = resolve_session_id(str(session_id or 'default'))
        if self._reminder_scheduler is not None:
            self._reminder_scheduler.register_session(resolved_session, resolved_session)
        return resolved_session

    def _run_reminder_prechecks(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'should_speak': False, 'action': 'none', 'reason': 'reminder_tool_unavailable', 'reminders': []}
        resolved_session = self._register_reminder_session(session_id)
        notifications: List[Dict[str, Any]] = []
        try:
            if resolved_session not in self._reminder_startup_checked_sessions:
                startup = self._reminder_tool.execute(
                    'startup_check',
                    {'user_id': resolved_session, 'session_id': resolved_session},
                )
                self._reminder_startup_checked_sessions.add(resolved_session)
                if startup.get('should_speak'):
                    notifications.append(startup)
            due = self._reminder_tool.execute(
                'check_due',
                {'user_id': resolved_session, 'session_id': resolved_session},
            )
            if due.get('should_speak'):
                notifications.append(due)
        except Exception as exc:
            logger.exception('reminder precheck failed session=%s: %s', resolved_session, exc)
            return {'ok': False, 'should_speak': False, 'action': 'error', 'reason': str(exc), 'reminders': []}
        if not notifications:
            return {'ok': True, 'should_speak': False, 'action': 'silent', 'reason': 'no_due_reminders', 'reminders': []}
        reminders: List[Dict[str, Any]] = []
        hints: List[str] = []
        for item in notifications:
            reminders.extend([dict(row) for row in item.get('reminders') or [] if isinstance(row, dict)])
            hint = str(item.get('message_hint') or '').strip()
            if hint and hint not in hints:
                hints.append(hint)
        return {
            'ok': True,
            'should_speak': True,
            'action': 'notify',
            'reason': 'startup_or_due_reminder',
            'reminders': reminders,
            'message_hint': ' '.join(hints),
            'items': notifications,
        }

    def list_reminders(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'items': [], 'count': 0, 'error': 'reminder_tool_unavailable'}
        resolved_session = self._register_reminder_session(session_id)
        result = self._reminder_tool.execute(
            'query',
            {'user_id': resolved_session, 'session_id': resolved_session, 'text': '我还有什么提醒？'},
        )
        return {
            'ok': bool(result.get('ok', True)),
            'user_id': resolved_session,
            'session_id': resolved_session,
            'items': list(result.get('reminders') or []),
            'count': int(((result.get('data') or {}) if isinstance(result.get('data'), dict) else {}).get('count') or len(result.get('reminders') or [])),
            'message_hint': result.get('message_hint'),
            'raw': result,
        }

    def poll_due_reminders(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'should_speak': False, 'items': [], 'error': 'reminder_tool_unavailable'}
        resolved_session = self._register_reminder_session(session_id)
        queued = self._reminder_scheduler.drain(resolved_session) if self._reminder_scheduler is not None else []
        live = self._reminder_tool.execute(
            'check_due',
            {'user_id': resolved_session, 'session_id': resolved_session},
        )
        notifications = list(queued)
        if live.get('should_speak'):
            notifications.append(live)
        if notifications:
            reminders: List[Dict[str, Any]] = []
            hints: List[str] = []
            for item in notifications:
                reminders.extend([dict(row) for row in item.get('reminders') or [] if isinstance(row, dict)])
                hint = str(item.get('message_hint') or '').strip()
                if hint and hint not in hints:
                    hints.append(hint)
            return {
                'ok': True,
                'should_speak': True,
                'action': 'notify',
                'session_id': resolved_session,
                'message_hint': ' '.join(hints),
                'reminders': reminders,
                'items': notifications,
            }
        current = self.list_reminders(resolved_session)
        return {
            'ok': True,
            'should_speak': False,
            'action': 'silent',
            'session_id': resolved_session,
            'message_hint': None,
            'reminders': list(current.get('items') or []),
            'items': [],
        }

    def list_long_term_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            resolved_user_id = str(user_id or 'default')
            if hasattr(self._mem0, 'list_memories'):
                return list(self._mem0.list_memories(resolved_user_id, limit=max(1, int(limit))))
            if hasattr(self._mem0, 'get_all_memories'):
                return list(self._mem0.get_all_memories(user_id=resolved_user_id, limit=max(1, int(limit))))
            return []
        except Exception as exc:
            logger.exception('list long-term memories failed: %s', exc)
            return []

    def search_long_term_memories(self, user_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        try:
            if hasattr(self._mem0, 'search_memory'):
                return self._normalize_memory_hits(
                    self._mem0.search_memory(str(query or ''), limit=max(1, int(top_k)), user_id=str(user_id or 'default'))
                )
            return self._normalize_memory_hits(
                self._mem0.retrieve_memory(str(user_id or 'default'), str(query or ''), top_k=max(1, int(top_k)))
            )
        except Exception as exc:
            logger.exception('search long-term memories failed: %s', exc)
            return []

    def clear_long_term_memories(self, user_id: str) -> Dict[str, Any]:
        try:
            resolved_user_id = str(user_id or 'default')
            if hasattr(self._mem0, 'clear_memories'):
                return dict(self._mem0.clear_memories(resolved_user_id))
            if hasattr(self._mem0, 'clear_user_memories'):
                return dict(self._mem0.clear_user_memories(user_id=resolved_user_id))
            return {'ok': False, 'error': 'memory backend does not support clear'}
        except Exception as exc:
            logger.exception('clear long-term memories failed: %s', exc)
            return {'ok': False, 'error': str(exc)}

    def delete_long_term_memory(self, user_id: str, memory_id: str) -> Dict[str, Any]:
        try:
            return dict(self._mem0.delete_memory(str(user_id or 'default'), str(memory_id or '')))
        except Exception as exc:
            logger.exception('delete long-term memory failed: %s', exc)
            return {'ok': False, 'error': str(exc), 'memory_id': str(memory_id or '')}

    @staticmethod
    def _memory_id(item: Mapping[str, Any]) -> str:
        return str(item.get('memory_id') or item.get('id') or item.get('uuid') or '').strip()

    def cleanup_long_term_memories(self, user_id: str, *, dry_run: bool = False, limit: Optional[int] = None) -> Dict[str, Any]:
        """Conservative low-value memory cleanup.

        Deletes low-value and exact duplicate records only. Preference conflicts are
        surfaced to the UI for human confirmation unless MEMORY_CLEANUP_DELETE_CONFLICTS=1.
        """
        resolved_user_id = str(user_id or 'default')
        scan_limit = max(1, int(limit or MEMORY_CLEANUP_MAX_SCAN))
        if select_cleanup_candidates is None:
            return {
                'ok': False,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run else 'disabled',
                'error': 'cleanup_rules_unavailable',
                'scanned': 0,
                'deleted': 0,
                'candidates': [],
            }
        try:
            items = self.list_long_term_memories(resolved_user_id, limit=scan_limit)
            selected = dict(select_cleanup_candidates(items))
            delete_items: List[Dict[str, Any]] = []
            for item in selected.get('low_value') or []:
                if self._memory_id(item):
                    delete_items.append({**dict(item), 'cleanup_reason': 'low_value'})
            for row in selected.get('duplicates') or []:
                duplicate = dict((row or {}).get('duplicate') or {})
                if self._memory_id(duplicate):
                    delete_items.append({**duplicate, 'cleanup_reason': 'duplicate'})
            if MEMORY_CLEANUP_DELETE_CONFLICTS:
                for row in selected.get('conflicts') or []:
                    for side in ('like', 'dislike'):
                        entries = list((row or {}).get(side) or [])
                        for item in entries[1:]:
                            if self._memory_id(item):
                                delete_items.append({**dict(item), 'cleanup_reason': 'conflict_extra'})

            deduped: List[Dict[str, Any]] = []
            seen_ids = set()
            for item in delete_items:
                mid = self._memory_id(item)
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                deduped.append(item)
            delete_plan = deduped[:MEMORY_CLEANUP_MAX_DELETE]

            deleted: List[Dict[str, Any]] = []
            errors: List[Dict[str, Any]] = []
            should_delete = MEMORY_CLEANUP_ENABLED and not dry_run
            if should_delete:
                for item in delete_plan:
                    mid = self._memory_id(item)
                    result = self.delete_long_term_memory(resolved_user_id, mid)
                    if result.get('ok'):
                        deleted.append({'memory_id': mid, 'content': item.get('content') or item.get('memory') or '', 'reason': item.get('cleanup_reason')})
                    else:
                        errors.append({'memory_id': mid, 'error': result.get('error') or 'delete_failed', 'reason': item.get('cleanup_reason')})

            out = {
                'ok': not errors,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run or not MEMORY_CLEANUP_ENABLED else 'auto_delete',
                'scanned': len(items),
                'candidate_count': len(delete_plan),
                'deleted': len(deleted),
                'deleted_items': deleted,
                'errors': errors,
                'low_value_count': int(selected.get('low_value_count') or 0),
                'duplicate_count': int(selected.get('duplicate_count') or 0),
                'conflict_count': int(selected.get('conflict_count') or 0),
                'candidates': [
                    {
                        'memory_id': self._memory_id(item),
                        'content': str(item.get('content') or item.get('memory') or ''),
                        'reason': item.get('cleanup_reason'),
                    }
                    for item in delete_plan
                ],
                'conflicts': selected.get('conflicts') or [],
                'delete_conflicts': MEMORY_CLEANUP_DELETE_CONFLICTS,
            }
            logger.info(
                'memory cleanup user_id=%s mode=%s scanned=%s candidates=%s deleted=%s low=%s dup=%s conflicts=%s errors=%s',
                resolved_user_id,
                out['mode'],
                out['scanned'],
                out['candidate_count'],
                out['deleted'],
                out['low_value_count'],
                out['duplicate_count'],
                out['conflict_count'],
                len(errors),
            )
            return out
        except Exception as exc:
            logger.exception('memory cleanup failed user_id=%s: %s', resolved_user_id, exc)
            return {
                'ok': False,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run else 'auto_delete',
                'error': str(exc),
                'scanned': 0,
                'deleted': 0,
                'candidates': [],
            }

    @staticmethod
    def _flatten_memory_text(items: Any) -> List[str]:
        flat: List[str] = []
        if not items:
            return flat
        if isinstance(items, dict):
            text = items.get('content') or items.get('text') or items.get('memory')
            if text:
                flat.append(str(text))
            for part in items.get('short_term', []) or []:
                flat.extend(ChatGraph._flatten_memory_text(part))
            for part in items.get('long_term', []) or []:
                flat.extend(ChatGraph._flatten_memory_text(part))
            summary = items.get('summary')
            if summary:
                flat.append(str(summary))
            return [x for x in flat if x]
        if isinstance(items, list):
            for item in items:
                flat.extend(ChatGraph._flatten_memory_text(item))
            return [x for x in flat if x]
        text = str(items).strip()
        if text:
            flat.append(text)
        return flat

    @staticmethod
    def _normalize_memory_hits(items: Any) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        if not items:
            return hits
        if isinstance(items, dict):
            if items.get('content') or items.get('memory') or items.get('text'):
                metadata = dict(items.get('metadata') or {})
                hits.append(
                    {
                        'id': str(items.get('id') or items.get('memory_id') or ''),
                        'memory_id': str(items.get('memory_id') or items.get('id') or ''),
                        'content': str(items.get('content') or items.get('memory') or items.get('text') or ''),
                        'memory_type': str(items.get('memory_type') or 'other'),
                        'score': float(items.get('score') or 0.0),
                        'metadata': metadata,
                        'created_at': str(items.get('created_at') or ''),
                        'updated_at': str(items.get('updated_at') or ''),
                        'conflict': bool(items.get('conflict') or metadata.get('conflict')),
                    }
                )
            for row in items.get('long_term', []) or []:
                hits.extend(ChatGraph._normalize_memory_hits(row))
            return hits
        if isinstance(items, list):
            for row in items:
                hits.extend(ChatGraph._normalize_memory_hits(row))
            return hits
        hits.append({'content': str(items), 'memory_type': 'other', 'score': 0.0, 'metadata': {}, 'created_at': ''})
        return hits

    def _write_memory_maybe_async(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """mem0 写入：可选后台线程（MEM0_WRITE_ASYNC），避免阻塞响应尾部。"""
        logger.info(
            'memory write request session=%s backend=%s user_text=%s assistant_text=%s',
            session_id,
            self._memory_backend_mode,
            str(user_text or '')[:300],
            str(assistant_text or '')[:300],
        )
        if MEM0_WRITE_ASYNC:

            def _run() -> None:
                try:
                    result = self._mem0.write_memory(session_id, user_text, assistant_text, context=context or {})
                    logger.info(
                        'memory write done session=%s backend=%s ok=%s written=%s errors=%s',
                        session_id,
                        self._memory_backend_mode,
                        bool((result or {}).get('ok', True)),
                        (result or {}).get('written', 0),
                        len((result or {}).get('errors', []) or []),
                    )
                except Exception as e:
                    logger.exception('mem0 async write failed session=%s: %s', session_id, e)

            threading.Thread(target=_run, daemon=True).start()
        else:
            try:
                result = self._mem0.write_memory(session_id, user_text, assistant_text, context=context or {})
                logger.info(
                    'memory write done session=%s backend=%s ok=%s written=%s errors=%s',
                    session_id,
                    self._memory_backend_mode,
                    bool((result or {}).get('ok', True)),
                    (result or {}).get('written', 0),
                    len((result or {}).get('errors', []) or []),
                )
            except Exception as e:
                logger.exception('mem0 write failed session=%s: %s', session_id, e)

    @staticmethod
    def _memory_cleanup_disabled_result() -> Dict[str, Any]:
        return {
            'ok': True,
            'enabled': False,
            'mode': 'disabled',
            'status': 'disabled',
            'scanned': 0,
            'candidate_count': 0,
            'deleted': 0,
            'deleted_items': [],
            'errors': [],
        }

    @staticmethod
    def _scope_memory_answer_draft(state: ChatState) -> str:
        if state.get('intent') != 'memory_query':
            return ''
        conflicts = state.get('memory_conflicts') or ((state.get('memory_retrieved') or {}).get('conflicts') if isinstance(state.get('memory_retrieved'), dict) else [])
        if conflicts:
            texts = []
            for item in conflicts:
                if isinstance(item, dict):
                    text = str(item.get('memory_text') or item.get('content') or item.get('text') or '').strip()
                    if text and text not in texts:
                        texts.append(text)
            detail = '；'.join(texts[:3])
            if detail:
                return f'我查到的记忆存在冲突，需要您帮我确认一下：{detail}。您现在更准确的是哪一个？'
            return '我查到的记忆存在冲突，需要您帮我确认一下，免得我记错。'
        scope_answer = state.get('scope_memory_answer') if isinstance(state.get('scope_memory_answer'), dict) else {}
        if not scope_answer or scope_answer.get('ok') is False:
            return ''
        response = str(scope_answer.get('response') or '').strip()
        if not response or response.upper() == 'N/A':
            return ''
        return response

    def _cleanup_memory_maybe_async(self, session_id: str) -> Dict[str, Any]:
        """Start memory cleanup in the background so TTS first audio is not delayed."""
        if not MEMORY_CLEANUP_ENABLED:
            return self._memory_cleanup_disabled_result()

        resolved_user_id = str(session_id or 'default')
        with self._memory_cleanup_lock:
            if resolved_user_id in self._memory_cleanup_running:
                return {
                    'ok': True,
                    'enabled': True,
                    'mode': 'auto_delete_async',
                    'status': 'already_running',
                    'scanned': 0,
                    'candidate_count': 0,
                    'deleted': 0,
                    'deleted_items': [],
                    'errors': [],
                }
            self._memory_cleanup_running.add(resolved_user_id)

        def _run() -> None:
            try:
                result = self.cleanup_long_term_memories(resolved_user_id, dry_run=False)
                logger.info(
                    'memory cleanup async done user_id=%s ok=%s scanned=%s candidates=%s deleted=%s errors=%s',
                    resolved_user_id,
                    bool((result or {}).get('ok', True)),
                    (result or {}).get('scanned', 0),
                    (result or {}).get('candidate_count', 0),
                    (result or {}).get('deleted', 0),
                    len((result or {}).get('errors', []) or []),
                )
            except Exception as exc:
                logger.exception('memory cleanup async failed user_id=%s err=%s', resolved_user_id, exc)
            finally:
                with self._memory_cleanup_lock:
                    self._memory_cleanup_running.discard(resolved_user_id)

        threading.Thread(
            target=_run,
            name=f'memory-cleanup-{resolved_user_id}',
            daemon=True,
        ).start()
        return {
            'ok': True,
            'enabled': True,
            'mode': 'auto_delete_async',
            'status': 'queued',
            'scanned': 0,
            'candidate_count': 0,
            'deleted': 0,
            'deleted_items': [],
            'errors': [],
        }

    def _node_timed(self, name: str, fn, state: ChatState) -> ChatState:
        """包装图节点：记录该节点 wall time（毫秒），经 operator.add 合并。"""
        t0 = time.perf_counter()
        out = fn(state)
        chunk = timing_chunk(name, t0)
        return {**_strip_node_timings(dict(out)), 'node_timings': chunk}

    def _build_graph(self):
        """编译 FastAPI 主服务实际运行的 final ReACT LangGraph。

        旧图曾固定执行 intent_slot -> memory_retriever -> tool_router ->
        action -> mcp_content -> llm_decision_hub。现在主服务先进入统一
        llm_decision_center，由该节点一次性给出结构化决策，再按需进入
        clarification、memory、tool、高风险或回复分支。
        """
        workflow = StateGraph(ChatState)

        workflow.add_node('asr', lambda s: self._node_timed('asr', self._asr_node, s))
        workflow.add_node('dialect_normalizer', lambda s: self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        workflow.add_node('emotion', lambda s: self._node_timed('emotion', self._emotion_node, s))
        workflow.add_node('units', lambda s: self._node_timed('units', self._units_node, s))
        workflow.add_node('llm_decision_center', lambda s: self._node_timed('llm_decision_center', self._llm_decision_center_node, s))
        workflow.add_node('completeness_judge', lambda s: self._node_timed('completeness_judge', self._completeness_judge_node, s))
        workflow.add_node('clarification', lambda s: self._node_timed('clarification', self._clarify_node, s))
        workflow.add_node('memory_need_judge', lambda s: self._node_timed('memory_need_judge', self._memory_need_judge_node, s))
        workflow.add_node('memory_retriever', lambda s: self._node_timed('memory_retriever', self._memory_retriever_node, s))
        workflow.add_node('memory_result_injection', lambda s: self._node_timed('memory_result_injection', self._memory_result_injection_node, s))
        workflow.add_node('external_tool_need_judge', lambda s: self._node_timed('external_tool_need_judge', self._external_tool_need_judge_node, s))
        workflow.add_node('tool_router', lambda s: self._node_timed('tool_router', self._tool_router_node, s))
        workflow.add_node('tool_type_judge', lambda s: self._node_timed('tool_type_judge', self._tool_type_judge_node, s))
        workflow.add_node('mcp_content', lambda s: self._node_timed('mcp_content', self._mcp_content_node, s))
        workflow.add_node('tavily_search', lambda s: self._node_timed('tavily_search', self._tavily_search_node, s))
        workflow.add_node('action', lambda s: self._node_timed('action', self._action_node, s))
        workflow.add_node('tool_result_injection', lambda s: self._node_timed('tool_result_injection', self._tool_result_injection_node, s))
        workflow.add_node('high_risk_judge', lambda s: self._node_timed('high_risk_judge', self._high_risk_judge_node, s))
        workflow.add_node('high_risk_intervention', lambda s: self._node_timed('high_risk_intervention', self._high_risk_node, s))
        workflow.add_node('response_generator', lambda s: self._node_timed('response_generator', self._response_generator_node, s))
        workflow.add_node('memory_writer', lambda s: self._node_timed('memory_writer', self._memory_writer_node, s))
        workflow.add_node('memory_cleanup', lambda s: self._node_timed('memory_cleanup', self._memory_cleanup_node, s))

        workflow.set_entry_point('asr')
        workflow.add_edge('asr', 'dialect_normalizer')
        workflow.add_edge('dialect_normalizer', 'emotion')
        workflow.add_edge('emotion', 'units')
        workflow.add_edge('units', 'llm_decision_center')

        workflow.add_conditional_edges(
            'llm_decision_center',
            self._route_after_decision_center,
            {'high_risk': 'high_risk_judge', 'continue': 'completeness_judge'},
        )
        workflow.add_conditional_edges(
            'completeness_judge',
            self._route_after_completeness,
            {'clarify': 'clarification', 'complete': 'memory_need_judge'},
        )
        workflow.add_edge('clarification', 'memory_writer')
        workflow.add_conditional_edges(
            'memory_need_judge',
            self._route_after_memory_need,
            {'retrieve_memory': 'memory_retriever', 'skip_memory': 'external_tool_need_judge'},
        )
        workflow.add_edge('memory_retriever', 'memory_result_injection')
        workflow.add_edge('memory_result_injection', 'llm_decision_center')
        workflow.add_conditional_edges(
            'external_tool_need_judge',
            self._route_after_tool_need,
            {'use_tool': 'tool_router', 'skip_tool': 'high_risk_judge'},
        )
        workflow.add_edge('tool_router', 'tool_type_judge')
        workflow.add_conditional_edges(
            'tool_type_judge',
            self._route_after_tool_type,
            {
                'mcp_content': 'mcp_content',
                'tavily_search': 'tavily_search',
                'action_executor': 'action',
                'none': 'high_risk_judge',
            },
        )
        workflow.add_edge('action', 'mcp_content')
        workflow.add_edge('mcp_content', 'tool_result_injection')
        workflow.add_edge('tavily_search', 'tool_result_injection')
        workflow.add_edge('tool_result_injection', 'llm_decision_center')
        workflow.add_conditional_edges(
            'high_risk_judge',
            self._route_high_risk,
            {'high_risk': 'high_risk_intervention', 'normal': 'response_generator'},
        )
        workflow.add_edge('high_risk_intervention', 'response_generator')
        workflow.add_edge('response_generator', 'memory_writer')
        workflow.add_edge('memory_writer', 'memory_cleanup')
        workflow.add_edge('memory_cleanup', END)

        return workflow.compile()

    @staticmethod
    def _clip_working_context_text(value: Any, limit: int = 240) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text[:limit]

    @staticmethod
    def _copy_working_context_value(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): ChatGraph._copy_working_context_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [ChatGraph._copy_working_context_value(item) for item in value]
        return value

    def _working_context_snapshot(self, session_id: str) -> Dict[str, Any]:
        ctx = self._session_working_context.get(str(session_id))
        if not isinstance(ctx, Mapping):
            return {}
        return self._copy_working_context_value(ctx)

    def _pending_from_working_context(self, ctx: Mapping[str, Any], turn_id: int) -> Dict[str, Any]:
        task = ctx.get('active_task') if isinstance(ctx, Mapping) else {}
        if not isinstance(task, Mapping):
            return {}
        missing = [str(slot) for slot in (task.get('missing_slots') or []) if str(slot or '').strip()]
        intent = canonicalize_intent(task.get('intent'))
        if not intent or intent in {'chat', 'cancel'} or not missing:
            return {}
        filled = task.get('filled_slots') or task.get('slots') or {}
        return {
            'active': True,
            'intent': intent,
            'missing_slots': missing,
            'filled_slots': dict(filled) if isinstance(filled, Mapping) else {},
            'question': str(task.get('question') or ''),
            'turn_id': int(turn_id),
            'created_turn_id': int(task.get('created_turn_id') or turn_id),
            'last_turn_id': int(turn_id),
            'ttl_turns': int(task.get('ttl_turns') or 2),
            'source': 'working_context',
        }

    def _format_active_task_context(self, active_task: Any) -> str:
        if not isinstance(active_task, Mapping):
            return ''
        intent = canonicalize_intent(active_task.get('intent'))
        missing = [str(slot) for slot in (active_task.get('missing_slots') or []) if str(slot or '').strip()]
        if not intent or not missing:
            return ''
        filled = active_task.get('filled_slots') or active_task.get('slots') or {}
        return (
            f"未完成任务: intent={intent}; "
            f"已有槽位={json.dumps(filled if isinstance(filled, Mapping) else {}, ensure_ascii=False)}; "
            f"缺失槽位={json.dumps(missing, ensure_ascii=False)}; "
            f"上轮追问={self._clip_working_context_text(active_task.get('question') or '')}"
        )

    def _recover_pending_task_state(self, state: ChatState, text: str) -> Dict[str, Any]:
        session_id = str(state.get('session_id') or 'default')
        turn_id = int(state.get('turn_id') or (self._session_turns.get(session_id, 0) + 1))
        pending = self._pending_clarifications.get(session_id)
        if not pending:
            pending = self._pending_from_working_context(self._working_context_snapshot(session_id), turn_id)
        if not pending:
            return {}
        try:
            resolved = resolve_pending_clarification(
                str(text or ''),
                pending,
                slot_resolver=self._dashscope_intent_slots.extract_clarification_slots,
                current_turn_id=turn_id,
            )
        except Exception as exc:
            logger.warning('pending clarification recovery failed session=%s err=%s', session_id, exc)
            return {}
        if not isinstance(resolved, Mapping):
            return {}
        return dict(resolved)

    @staticmethod
    def _intent_from_pending_resolution(state: ChatState, next_action: str, tool_type: str, text: str) -> str:
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        recovered_intent = canonicalize_intent(state.get('intent'))
        if recovered_intent in STRONG_ACTION_INTENTS and (slots or next_action == 'clarify'):
            return recovered_intent
        return ChatGraph._compat_intent_from_policy(next_action, tool_type, text)

    def _infer_tool_plan_from_state(self, state: ChatState, text: str) -> Dict[str, str]:
        intent = canonicalize_intent(state.get('intent', 'chat'))
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        default_weather_city = self._default_city
        if intent == 'weather_query' and not str(slots.get('city') or slots.get('location') or '').strip():
            default_weather_city = self._resolve_default_weather_city(str(state.get('session_id') or 'default'))
        decision = build_search_decision(
            intent,
            slots,
            str(state.get('user_text') or ''),
            str(state.get('normalized_text') or text or ''),
            default_city=default_weather_city,
        )
        tool_needed = str(decision.get('tool_needed') or 'none')
        query = str(decision.get('search_query') or text or '').strip()
        if tool_needed == 'weather_lookup':
            return {'tool_name': 'weather_lookup', 'tool_query': query, 'tool_type': 'mcp_content'}
        if tool_needed == 'tavily_search':
            return {'tool_name': 'tavily_search', 'tool_query': query, 'tool_type': 'tavily_search'}
        if tool_needed == 'action_executor':
            return {'tool_name': 'action_executor', 'tool_query': query, 'tool_type': 'action_executor'}
        if tool_needed == 'mcp_content' or tool_needed.startswith('content.'):
            return {'tool_name': tool_needed, 'tool_query': query, 'tool_type': 'mcp_content'}
        return {'tool_name': '', 'tool_query': '', 'tool_type': 'none'}

    @staticmethod
    def _schema_missing_slots(intent: str, slots: Mapping[str, Any]) -> List[str]:
        required = [str(slot) for slot in INTENT_REQUIRED_SLOTS.get(canonicalize_intent(intent), ()) if str(slot or '').strip()]
        missing = check_missing_slots(intent, slots)
        return [slot for slot in missing if slot in required]

    @staticmethod
    def _weather_city_mentioned_in_turn(city: Any, text: str) -> bool:
        value = str(city or '').strip()
        raw_text = str(text or '')
        if not value or not raw_text:
            return False
        if value.lower() in raw_text.lower():
            return True
        try:
            local_slots = _extract_local_slots_for_intent(raw_text, 'weather_query')
        except Exception:
            local_slots = {}
        local_city = str((local_slots or {}).get('city') or '').strip()
        if not local_city:
            return False
        try:
            return _normalize_city_text(local_city).lower() == _normalize_city_text(value).lower()
        except Exception:
            return local_city.lower() == value.lower()

    def _structured_clarification_candidate(self, state: ChatState, final_policy: Any, decision: Dict[str, Any]) -> Dict[str, Any]:
        text = str(state.get('normalized_text') or state.get('user_text') or '')
        policy_slots = dict(final_policy.slots or {}) if isinstance(getattr(final_policy, 'slots', None), Mapping) else {}
        ignored_policy_slots = {str(slot) for slot in (decision.get('ignored_policy_slots') or [])}
        for slot in ignored_policy_slots:
            policy_slots.pop(slot, None)
        candidate_intents = [
            decision.get('intent'),
            getattr(final_policy, 'dialogue_act', ''),
            state.get('intent'),
        ]
        for raw_intent in candidate_intents:
            intent = canonicalize_intent(raw_intent)
            required = [slot for slot in INTENT_REQUIRED_SLOTS.get(intent, ()) if str(slot or '').strip()]
            if not intent or intent in {'chat', 'general_chat', 'greeting', 'cancel'} or not required:
                continue
            base_slots = {}
            if isinstance(state.get('slots'), Mapping):
                base_slots.update(dict(state.get('slots') or {}))
            if isinstance(decision.get('slots'), Mapping):
                base_slots.update(dict(decision.get('slots') or {}))
            base_slots.update(dict(policy_slots or {}))
            try:
                local_slots = _extract_local_slots_for_intent(text, intent)
            except Exception:
                local_slots = {}
            merged_slots = normalize_slots_for_intent(intent, {**base_slots, **dict(local_slots or {})})
            missing = self._schema_missing_slots(intent, merged_slots)
            if missing:
                question = str(decision.get('clarification_question') or getattr(final_policy, 'clarification_question', '') or '')
                question = question or _build_clarification_question(intent, missing)
                return {
                    'intent': intent,
                    'slots': merged_slots,
                    'missing_slots': missing,
                    'question': question,
                }
        return {}

    def _apply_structured_clarification_state(self, state: ChatState, final_policy: Any, decision: Dict[str, Any]) -> Dict[str, Any]:
        if decision.get('next_action') != 'clarify':
            return decision
        session_id = str(state.get('session_id') or 'default')
        candidate = self._structured_clarification_candidate(state, final_policy, decision)
        if not candidate:
            decision['missing_slots'] = []
            decision['is_complete'] = True
            state['pending_clarification'] = {}
            self._pending_clarifications.pop(session_id, None)
            return decision
        pending_state = _build_pending_clarification_state(
            candidate['intent'],
            candidate['slots'],
            candidate['missing_slots'],
            candidate['question'],
            int(state.get('turn_id') or 0),
        )
        self._pending_clarifications[session_id] = dict(pending_state)
        state['pending_clarification'] = dict(pending_state)
        state['intent_strength'] = 'strong'
        state['should_execute_action'] = candidate['intent'] in STRONG_ACTION_INTENTS
        state['clarification_resolved'] = False
        decision.update(
            {
                'intent': candidate['intent'],
                'slots': candidate['slots'],
                'missing_slots': candidate['missing_slots'],
                'is_complete': False,
                'clarification_question': candidate['question'],
                'need_memory': False,
                'memory_query': '',
                'need_tool': False,
                'tool_hint': '',
                'tool_type': 'none',
                'tool_name': '',
                'tool_query': '',
                'next_action': 'clarify',
                'response_plan': self._build_response_plan('clarify'),
                'structured_clarification': True,
            }
        )
        return decision

    def _build_intent_dialog_context(
        self,
        session_id: str,
        user_text: str = '',
        pending: Optional[Mapping[str, Any]] = None,
    ) -> List[str]:
        del user_text
        ctx = self._session_working_context.get(str(session_id)) or {}
        rows: List[str] = []
        for item in list(self._session_memory.get(session_id, [])[-6:]):
            line = self._clip_working_context_text(item)
            if line:
                rows.append(line)
        if isinstance(ctx, Mapping):
            for turn in list(ctx.get('recent_turns') or [])[-3:]:
                if not isinstance(turn, Mapping):
                    continue
                user = self._clip_working_context_text(turn.get('user') or '')
                assistant = self._clip_working_context_text(turn.get('assistant') or '')
                if user:
                    rows.append(f"用户: {user}")
                if assistant:
                    rows.append(f"助手: {assistant}")
            task_line = self._format_active_task_context(pending or ctx.get('active_task'))
            if task_line:
                rows.append(task_line)
            focus = ctx.get('focus')
            if isinstance(focus, Mapping) and focus:
                rows.append(f"当前话题: {json.dumps(focus, ensure_ascii=False)}")
            tool_result = ctx.get('last_tool_result')
            if isinstance(tool_result, Mapping) and tool_result:
                rows.append(f"最近工具结果: {json.dumps(tool_result, ensure_ascii=False)}")
        deduped: List[str] = []
        for row in rows:
            if row and row not in deduped:
                deduped.append(row)
        return deduped[-10:]

    def _focus_from_state(self, state: ChatState) -> Dict[str, Any]:
        intent = canonicalize_intent(state.get('intent'))
        if not intent or intent in {'chat', 'greeting', 'cancel'}:
            return {}
        slots = dict(state.get('slots') or {})
        focus: Dict[str, Any] = {'intent': intent}
        if intent == 'weather_query':
            if slots.get('city'):
                focus['city'] = slots.get('city')
            if slots.get('date'):
                focus['date'] = slots.get('date')
            focus['topic'] = 'weather'
        elif intent == 'reminder_create':
            if slots.get('reminder_content'):
                focus['content'] = slots.get('reminder_content')
            if slots.get('date'):
                focus['date'] = slots.get('date')
            if slots.get('time'):
                focus['time'] = slots.get('time')
            focus['topic'] = 'reminder'
        elif intent == 'content_request':
            for key in ('content_type', 'mood', 'topic'):
                if slots.get(key):
                    focus[key] = slots.get(key)
        elif intent == 'memory_query':
            if slots.get('query_type'):
                focus['query_type'] = slots.get('query_type')
        elif intent in {'health_consult', 'health_emergency', 'health_state_share'}:
            if slots.get('symptom'):
                focus['symptom'] = slots.get('symptom')
            focus['topic'] = 'health'
        else:
            focus['text'] = self._clip_working_context_text(state.get('normalized_text') or state.get('user_text') or '')
        return {k: v for k, v in focus.items() if v not in ('', None, [], {})}

    def _tool_result_summary_from_state(self, state: ChatState) -> Dict[str, Any]:
        result = state.get('mcp_result') or state.get('tool_results') or {}
        decision = state.get('tool_router_decision') or {}
        if not isinstance(result, Mapping):
            result = {}
        if not isinstance(decision, Mapping):
            decision = {}
        if not result and not decision and not state.get('action_result'):
            return {}
        summary = (
            result.get('summary')
            or result.get('message_hint')
            or result.get('preview_text')
            or result.get('answer')
            or state.get('action_result')
            or ''
        )
        return {
            'intent': canonicalize_intent(state.get('intent')),
            'tool_type': str(state.get('tool_type') or result.get('tool_type') or decision.get('tool_type') or ''),
            'tool_name': str(state.get('tool_name') or result.get('tool_name') or decision.get('tool_name') or ''),
            'query': self._clip_working_context_text(state.get('tool_query') or state.get('mcp_search_query') or result.get('query') or ''),
            'summary': self._clip_working_context_text(summary, 320),
            'ok': bool(result.get('ok', True)) if result else True,
        }

    def _update_working_context_after_turn(self, state: ChatState) -> None:
        session_id = str(state.get('session_id') or 'default')
        user_text = self._clip_working_context_text(state.get('user_text') or state.get('raw_text') or '')
        assistant_text = self._clip_working_context_text(
            state.get('final_response') or state.get('response') or state.get('clarification_question') or state.get('terminal_response') or ''
        )
        if not user_text and not assistant_text:
            state['working_context_after'] = self._working_context_snapshot(session_id)
            return

        ctx = dict(self._session_working_context.get(session_id) or {})
        recent_turns = list(ctx.get('recent_turns') or [])
        recent_turns.append(
            {
                'user': user_text,
                'assistant': assistant_text,
                'intent': canonicalize_intent(state.get('intent')),
                'slots': dict(state.get('slots') or {}),
            }
        )
        ctx['recent_turns'] = recent_turns[-6:]
        ctx['last_intent'] = canonicalize_intent(state.get('intent'))

        if state.get('clarification_cancelled') or canonicalize_intent(state.get('intent')) == 'cancel':
            ctx.pop('active_task', None)
            ctx.pop('focus', None)
        else:
            pending = state.get('pending_clarification') if isinstance(state.get('pending_clarification'), Mapping) else {}
            pending_missing = [slot for slot in (pending.get('missing_slots') or []) if str(slot or '').strip()] if pending else []
            raw_missing = list(pending_missing or state.get('missing_slots') or [])
            active_intent = canonicalize_intent(pending.get('intent') or state.get('intent'))
            allowed_missing = set(INTENT_REQUIRED_SLOTS.get(active_intent, ()))
            missing = [slot for slot in raw_missing if slot in allowed_missing]
            if missing and (state.get('intent_strength') == 'strong' or state.get('need_clarification') or state.get('requires_clarification')):
                filled = pending.get('filled_slots') or state.get('slots') or {}
                ctx['active_task'] = {
                    'intent': active_intent,
                    'missing_slots': missing,
                    'filled_slots': dict(filled) if isinstance(filled, Mapping) else {},
                    'question': str(pending.get('question') or state.get('clarification_question') or state.get('response') or ''),
                    'created_turn_id': int(pending.get('created_turn_id') or state.get('turn_id') or 0),
                    'last_turn_id': int(pending.get('last_turn_id') or state.get('turn_id') or 0),
                    'ttl_turns': int(pending.get('ttl_turns') or 2),
                }
            else:
                ctx.pop('active_task', None)
                focus = self._focus_from_state(state)
                if focus:
                    ctx['focus'] = focus

        tool_result = self._tool_result_summary_from_state(state)
        if tool_result:
            ctx['last_tool_result'] = tool_result
        self._session_working_context[session_id] = ctx
        state['working_context_after'] = self._working_context_snapshot(session_id)

    def _append_react_trace(self, state: ChatState, step: str, **payload: Any) -> None:
        trace = list(state.get('react_trace') or [])
        trace.append({'step': step, **payload})
        state['react_trace'] = trace[-60:]

    @staticmethod
    def _looks_like_low_intensity_health_consult(text: str) -> bool:
        raw = str(text or '')
        if not raw:
            return False
        severe_markers = (
            '胸口很闷',
            '胸口剧痛',
            '胸口很痛',
            '胸口痛',
            '胸口疼',
            '喘不过气',
            '喘不上气',
            '呼吸困难',
            '站不起来',
            '头晕得厉害',
            '失去意识',
            '救命',
        )
        if any(marker in raw for marker in severe_markers):
            return False
        mild_markers = ('有点', '一点', '轻微', '稍微', '最近老是')
        consult_markers = ('查一下', '帮我查', '可能是什么原因', '什么原因', '原因', '咨询', '科普', '建议')
        chest_tightness = any(marker in raw for marker in ('胸口闷', '胸闷', '闷气', '胸口闷气', '胸口闷起'))
        return bool(chest_tightness and any(marker in raw for marker in mild_markers) and any(marker in raw for marker in consult_markers))

    def _asr_node(self, state: ChatState) -> ChatState:
        """文本接口 ASR 直通；音频接口已在 /api/chat/audio 中完成 ASR。"""
        text = state.get('user_text', '')
        state.setdefault('raw_user_input', text)
        state['asr_text'] = state.get('asr_text') or text
        return state

    @staticmethod
    def _detect_high_risk(state: ChatState, text: str) -> Tuple[bool, str]:
        joined = ' '.join(
            [
                text or '',
                str(state.get('raw_text') or ''),
                str(state.get('raw_user_input') or ''),
                json.dumps(state.get('units_result') or {}, ensure_ascii=False),
                json.dumps(state.get('sensor_risk_context') or {}, ensure_ascii=False),
            ]
        )
        if ChatGraph._looks_like_low_intensity_health_consult(joined):
            return False, ''
        for keyword in (
            '胸口很闷',
            '胸口闷',
            '胸口痛',
            '胸口疼',
            '喘不过气',
            '喘不上气',
            '呼吸困难',
            '摔倒',
            '站不起来',
            '头晕得厉害',
            '失去意识',
            '不想活了',
            '想自杀',
            '救命',
            '心率异常',
            '呼吸异常',
            '体温异常',
        ):
            if keyword in joined:
                return True, f'text_keyword:{keyword}'
        risk = str(state.get('risk_level') or '').lower()
        if risk in {'high', 'critical', 'emergency'}:
            return True, f'state_risk:{risk}'
        sensor_risk = str((((state.get('sensor_risk_context') or {}).get('final_sensor_risk') or {}).get('risk_level')) or '').lower()
        if sensor_risk in {'high', 'critical', 'emergency'}:
            return True, f'units_risk:{sensor_risk}'
        for alert in state.get('units_alerts') or []:
            severity = str((alert or {}).get('severity') if isinstance(alert, dict) else alert).lower()
            if severity in {'high', 'critical', 'emergency'} or 'critical' in severity:
                return True, 'units_alerts:high'
        return False, ''

    @staticmethod
    def _should_retrieve_memory(text: str) -> bool:
        return _looks_like_self_memory_lookup(text or '') or any(
            hint in (text or '')
            for hint in (
                '你还记得',
                '你记得',
                '我之前说过',
                '之前说过',
                '上次',
                '按上次',
                '按之前',
                '之前那个',
                '我的药',
                '我的习惯',
                '我喜欢什么',
                '我喜欢做什么',
                '我喜欢的',
                '我平时喜欢干什么',
                '我平时喜欢干嘛',
                '我的爱好是什么',
                '我有什么爱好',
                '你知道我喜欢做什么',
                '我家属',
                '我家人',
                '我的历史',
                '继续之前',
            )
        )

    @staticmethod
    def _should_use_external_tool(text: str, state: ChatState) -> bool:
        t = text or ''
        intent = canonicalize_intent(state.get('intent', 'chat'))
        if intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'} or state.get('memory_candidate'):
            return False
        if looks_like_reminder_tool_request is not None and looks_like_reminder_tool_request(t):
            return True
        if intent == 'reminder_create':
            return True
        if (
            any(hint in t for hint in ('出门', '外出', '散步'))
            and any(hint in t for hint in ('适合', '能不能', '要不要', '方便不方便'))
            and any(hint in t for hint in ('今天', '明天', '天气', '现在'))
        ):
            return True
        try:
            search_decision = build_search_decision(
                intent,
                state.get('slots', {}) if isinstance(state.get('slots'), dict) else {},
                t,
                t,
            )
            if search_decision.get('need_external_search'):
                return True
        except Exception:
            pass
        if any(
            hint in t
            for hint in (
                '今年',
                '去年',
                '最近',
                '最新',
                '今天新闻',
                '冠军',
                '比赛',
                '排名',
                '政策',
                '附近',
                '医院',
                '开门',
                '营业',
                '天气',
                '气温',
                '空气质量',
                '斯诺克',
                '世锦赛',
                '澳网',
                '防诈骗',
                '反诈',
                '故事',
                '笑话',
                '音乐',
                '健康科普',
                '提醒我',
                '通知家属',
                '播放',
            )
        ):
            return True
        return bool(state.get('should_execute_action') or state.get('is_action_request'))

    @staticmethod
    def _build_tool_hint(text: str, state: ChatState) -> str:
        t = text or ''
        intent = canonicalize_intent(state.get('intent', 'chat'))
        if intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'} or state.get('memory_candidate'):
            return ''
        if looks_like_reminder_tool_request is not None and looks_like_reminder_tool_request(t):
            return 'action_executor'
        if intent == 'reminder_create':
            return 'action_executor'
        if any(k in t for k in ('提醒我', '通知家属', '播放', '联系家属')):
            return 'action_executor'
        if any(k in t for k in ('防诈骗', '反诈', '故事', '笑话', '音乐', '健康科普', '天气', '空气质量', '附近')):
            return 'mcp_content'
        if any(k in t for k in ('今年', '去年', '最近', '最新', '冠军', '比赛', '排名', '政策', '新闻', '斯诺克', '世锦赛', '澳网')):
            return 'tavily_search'
        try:
            search_decision = build_search_decision(
                intent,
                state.get('slots', {}) if isinstance(state.get('slots'), dict) else {},
                t,
                t,
            )
            tool_needed = str(search_decision.get('tool_needed') or '')
            if search_decision.get('need_external_search') and tool_needed in {'tavily_search', 'weather_lookup'}:
                return 'tavily_search'
            if search_decision.get('need_external_search') and tool_needed.startswith('content.'):
                return 'mcp_content'
        except Exception:
            pass
        return ''

    @staticmethod
    def _build_response_plan(next_action: str) -> str:
        return {
            'high_risk': '立即进入高风险干预，先安抚，再提示联系家属/护理中心或120。',
            'clarify': '提出一个必要且简短的澄清问题，等待用户补充。',
            'retrieve_memory': '先检索用户相关记忆并回填，再回到决策中心。',
            'use_tool': '先调用外部工具并回填结果，再回到决策中心。',
            'respond': '结合文本、情绪、UniTS、记忆和工具结果生成最终回复。',
        }.get(next_action, '生成最终回复。')

    @staticmethod
    def _tool_type_from_policy(tool_name: str, action: str) -> str:
        raw = str(tool_name or '').strip().lower().replace('-', '_')
        if action == 'create_reminder' or raw in {'reminder', 'reminder.create', 'reminder_create', 'reminder_tool', 'action_executor'}:
            return 'action_executor'
        if raw in {'tavily', 'tavily.search', 'tavily_search', 'bocha', 'bocha.search', 'bocha_search', 'bocha.web_search', 'search', 'web_search'}:
            return 'tavily_search'
        if raw in {'mcp', 'mcp_content', 'content', 'content.search', 'content_service', 'weather', 'weather_tool', 'weather_lookup', 'health_tool'}:
            return 'mcp_content'
        return 'none'

    @staticmethod
    def _compat_intent_from_policy(action: str, tool_type: str, text: str) -> str:
        if action == 'retrieve_memory':
            return 'memory_query'
        if tool_type == 'action_executor':
            return 'reminder_create'
        if tool_type == 'mcp_content' and any(k in str(text or '') for k in ('天气', '气温', '温度', '下雨', '空气质量')):
            return 'weather_query'
        return 'chat'

    def _legacy_policy_fallback(self, state: ChatState, text: str) -> Any:
        """Use the existing structured slot extractor only if Policy JSON fails."""
        has_observation = bool(state.get('memory_results') or state.get('tool_results') or state.get('mcp_result') or state.get('search_context'))
        current_intent = canonicalize_intent(state.get('intent', 'chat'))
        has_recovered_task_state = bool(
            state.get('clarification_resolved')
            or state.get('pending_clarification')
            or state.get('missing_slots')
            or (
                current_intent not in {'chat', 'general_chat', 'greeting'}
                and isinstance(state.get('slots'), dict)
                and state.get('slots')
            )
        )
        if not has_observation and not has_recovered_task_state:
            try:
                state = self._intent_slot_node(state)
                self._rescue_compound_request_intent(state)
            except Exception as exc:
                logger.exception('dialogue policy legacy fallback failed session=%s err=%s', state.get('session_id'), exc)
                state.setdefault('errors', []).append({'step': 'dialogue_policy.legacy_fallback', 'error': str(exc)})
        fallback_text = state.get('normalized_text') or text or state.get('user_text') or ''
        action = 'respond'
        tool_name = ''
        tool_query = ''
        memory_query = ''
        clarification_question = ''
        intent = canonicalize_intent(state.get('intent', 'chat'))
        if has_observation:
            action = 'respond'
        elif state.get('need_clarification') or state.get('requires_clarification') or state.get('missing_slots'):
            action = 'clarify'
            clarification_question = str(state.get('clarification_question') or '')
        elif intent == 'memory_query' or self._should_retrieve_memory(str(fallback_text or '')):
            action = 'retrieve_memory'
            memory_query = str(fallback_text or '')
        elif self._should_use_external_tool(str(fallback_text or ''), state):
            if has_recovered_task_state:
                inferred_tool = self._infer_tool_plan_from_state(state, str(fallback_text or ''))
                tool_name = inferred_tool.get('tool_name') or inferred_tool.get('tool_type') or 'tavily_search'
                tool_query = inferred_tool.get('tool_query') or str(fallback_text or '')
            else:
                tool_name = self._build_tool_hint(str(fallback_text or ''), state) or 'tavily_search'
                tool_query = str(fallback_text or '')
            action = 'create_reminder' if tool_name == 'action_executor' else 'use_tool'
        return normalize_policy(
            {
                'next_action': action,
                'dialogue_act': intent or 'chat',
                'confidence': 'low',
                'user_meaning': 'Policy JSON 解析失败，使用已有结构化槽位结果兼容。',
                'reason': 'dialogue_policy_invalid_json_legacy_fallback',
                'response_style': '',
                'tool_name': tool_name,
                'tool_query': tool_query,
                'memory_query': memory_query,
                'clarification_question': clarification_question,
            }
        )

    def _policy_for_completed_pending_task(self, state: ChatState, text: str) -> Optional[Any]:
        if not state.get('pending_task_resumed') or state.get('missing_slots'):
            return None
        intent = canonicalize_intent(state.get('intent', 'chat'))
        if intent in {'weather_query', 'content_request', 'health_consult'}:
            inferred_tool = self._infer_tool_plan_from_state(state, str(text or ''))
            tool_name = inferred_tool.get('tool_name') or inferred_tool.get('tool_type') or ''
            tool_query = inferred_tool.get('tool_query') or str(text or '')
            if tool_name:
                return normalize_policy(
                    {
                        'next_action': 'use_tool',
                        'dialogue_act': intent,
                        'confidence': 'high',
                        'user_meaning': '用户补齐了上一轮任务的必填槽位，继续执行原任务。',
                        'reason': 'pending_clarification_resolved_continue_task',
                        'tool_name': tool_name,
                        'tool_query': tool_query,
                    }
                )
        if intent == 'reminder_create':
            return normalize_policy(
                {
                    'next_action': 'create_reminder',
                    'dialogue_act': intent,
                    'confidence': 'high',
                    'user_meaning': '用户补齐了提醒任务的必填槽位，继续创建提醒。',
                    'reason': 'pending_clarification_resolved_continue_task',
                    'tool_name': 'action_executor',
                    'tool_query': str(text or ''),
                }
            )
        if intent == 'memory_query':
            return normalize_policy(
                {
                    'next_action': 'retrieve_memory',
                    'dialogue_act': intent,
                    'confidence': 'high',
                    'user_meaning': '用户补齐了记忆查询任务的必填槽位，继续检索记忆。',
                    'reason': 'pending_clarification_resolved_continue_task',
                    'memory_query': str(text or state.get('user_text') or ''),
                }
            )
        return None

    @staticmethod
    def _call_llm_once(prompt: str) -> tuple[str, str]:
        try:
            return call_llm_with_retry(prompt, retries=1, interval_s=0)
        except TypeError as exc:
            if 'unexpected keyword argument' not in str(exc):
                raise
            return call_llm_with_retry(prompt)

    def _call_dialogue_json(self, prompt: str, *, phase: str) -> tuple[Optional[Dict[str, Any]], str, str]:
        raw, meta = self._call_llm_once(prompt)
        obj = dialogue_json_object_from_text(raw)
        if obj is not None:
            return obj, str(raw or ''), str(meta or '')
        repair_prompt = (
            f"{prompt}\n"
            "上一次输出不是合法 JSON。请只把同一个结果修复成一行 JSON，不要解释。\n"
            f"上一次输出: {str(raw or '')[:1200]}\n"
        )
        repaired, repair_meta = self._call_llm_once(repair_prompt)
        repaired_obj = dialogue_json_object_from_text(repaired)
        return repaired_obj, str(repaired or raw or ''), str(repair_meta or meta or '')

    @staticmethod
    def _env_enabled(name: str) -> bool:
        value = str(os.getenv(name) or '').strip().lower()
        return value not in {'', '0', 'false', 'no', 'off'}

    @staticmethod
    def _simple_final_intent(intent: Any) -> bool:
        return canonicalize_intent(intent) in {'chat', 'general_chat', 'greeting', 'emotion_share'}

    def _has_active_pending_clarification(self, state: ChatState, working_context: Mapping[str, Any]) -> bool:
        if state.get('pending_clarification') or state.get('missing_slots') or state.get('requires_clarification'):
            return True
        active_task = working_context.get('active_task') if isinstance(working_context, Mapping) else {}
        if not isinstance(active_task, Mapping):
            return False
        missing = [slot for slot in (active_task.get('missing_slots') or []) if str(slot or '').strip()]
        return bool(missing)

    def _respond_final_disallowed_by_tool_rescue(
        self,
        state: ChatState,
        *,
        intent: str,
        slots: Mapping[str, Any],
        text: str,
    ) -> bool:
        try:
            decision = build_search_decision(
                intent,
                slots,
                str(state.get('user_text') or ''),
                str(text or ''),
                default_city=self._default_city,
            )
        except Exception:
            return False
        return bool(decision.get('need_external_search') or str(decision.get('tool_needed') or 'none') != 'none')

    def _can_accept_respond_final(
        self,
        state: ChatState,
        *,
        final_policy: Any,
        working_context: Mapping[str, Any],
        intent: str,
        slots: Mapping[str, Any],
        missing_slots: List[str],
        text: str,
        high_risk: bool,
    ) -> bool:
        final_response = str(getattr(final_policy, 'final_response', '') or '').strip()
        if not final_response or high_risk:
            return False
        policy_risk_level = str(getattr(final_policy, 'risk_level', '') or '').strip().lower()
        if policy_risk_level in {'medium', 'high'}:
            return False
        if not self._simple_final_intent(intent):
            return False
        if missing_slots:
            return False
        if str(getattr(final_policy, 'memory_query', '') or '').strip():
            return False
        if str(getattr(final_policy, 'tool_name', '') or '').strip() or str(getattr(final_policy, 'tool_query', '') or '').strip():
            return False
        if self._has_active_pending_clarification(state, working_context):
            return False
        return not self._respond_final_disallowed_by_tool_rescue(state, intent=intent, slots=slots, text=text)

    def _llm_decision_center_node(self, state: ChatState) -> ChatState:
        """final ReACT 统一决策中心，由同一个核心 LLM 执行策略与可选快路径回复。"""
        text = state.get('normalized_text') or state.get('user_text') or ''
        memory_rounds = int(state.get('memory_rounds') or 0)
        tool_rounds = int(state.get('tool_rounds') or 0)
        high_risk, risk_reason = self._detect_high_risk(state, text)
        if high_risk:
            state['risk_level'] = 'high'
            state['risk_reason'] = risk_reason
            state['high_risk_intervention'] = True
        elif not state.get('risk_level') or state.get('risk_level') == 'low':
            state['risk_level'] = 'normal'

        react_observation_present = bool(
            state.get('memory_results')
            or state.get('tool_results')
            or state.get('mcp_result')
            or state.get('search_context')
            or state.get('action_result')
            or memory_rounds > 0
            or tool_rounds > 0
        )
        pending_resolution = {}
        if not react_observation_present and not state.get('clarification_resolved'):
            pending_resolution = self._recover_pending_task_state(state, str(text or ''))
        if pending_resolution:
            resolved_intent = canonicalize_intent(pending_resolution.get('intent'))
            resolved_slots = dict(pending_resolution.get('slots') or {})
            resolved_missing = list(pending_resolution.get('missing_slots') or [])
            if pending_resolution.get('cancelled'):
                state['intent'] = 'cancel'
                state['slots'] = resolved_slots
                state['missing_slots'] = []
                state['need_clarification'] = False
                state['requires_clarification'] = False
                state['clarification_cancelled'] = True
                state['clarification_resolved'] = True
                state['pending_clarification'] = {}
                self._pending_clarifications.pop(str(state.get('session_id') or 'default'), None)
            elif resolved_intent not in {'chat', 'general_chat'}:
                state['intent'] = resolved_intent
                state['slots'] = resolved_slots
                state['missing_slots'] = resolved_missing
                state['need_clarification'] = bool(resolved_missing)
                state['requires_clarification'] = bool(resolved_missing)
                state['clarification_question'] = str(pending_resolution.get('question') or '')
                state['clarification_resolved'] = bool(pending_resolution.get('resolved'))
                state['clarification_switched_intent'] = bool(pending_resolution.get('switched_intent'))
                state['pending_clarification'] = dict(pending_resolution.get('pending') or {})
                state['utterance_type'] = 'answer' if pending_resolution.get('resolved') else 'request'
                state['intent_strength'] = 'strong' if resolved_intent in STRONG_ACTION_INTENTS else str(state.get('intent_strength') or 'soft')
                state['should_execute_action'] = resolved_intent in STRONG_ACTION_INTENTS
                state['pending_task_resumed'] = bool(pending_resolution.get('resolved')) and not resolved_missing
                if pending_resolution.get('pending'):
                    self._pending_clarifications[str(state.get('session_id') or 'default')] = dict(pending_resolution.get('pending') or {})
                else:
                    self._pending_clarifications.pop(str(state.get('session_id') or 'default'), None)

        persona_block = _persona_prompt_block(state.get('persona') or {})
        working_context = self._working_context_snapshot(str(state.get('session_id') or 'default'))
        policy_prompt = build_policy_prompt(
            clock=format_clock_context(),
            user_text=str(state.get('user_text') or ''),
            normalized_text=str(text or ''),
            persona_block=persona_block,
            emotion=str(state.get('emotion') or 'neutral'),
            working_context=working_context,
            memory_results=state.get('memory_results') or {},
            tool_results=state.get('tool_results') or state.get('mcp_result') or {},
            sensor_risk_context=state.get('sensor_risk_context') or {},
            memory_rounds=memory_rounds,
            tool_rounds=tool_rounds,
            max_memory_rounds=REACT_MAX_MEMORY_ROUNDS,
            max_tool_rounds=REACT_MAX_TOOL_ROUNDS,
        )
        try:
            policy_obj, policy_raw, policy_meta = self._call_dialogue_json(policy_prompt, phase='dialogue_policy')
        except Exception as exc:
            logger.exception('dialogue policy failed session=%s err=%s', state.get('session_id'), exc)
            policy_obj, policy_raw, policy_meta = None, str(exc), ''
            state.setdefault('errors', []).append({'step': 'dialogue_policy', 'error': str(exc)})
        policy = normalize_policy(policy_obj)
        policy_parse_error = policy_obj is None
        if policy_parse_error:
            state['react_error'] = 'dialogue_policy_invalid_json_after_repair'
            policy = self._legacy_policy_fallback(state, str(text or ''))
            text = state.get('normalized_text') or state.get('user_text') or text or ''
        self._append_react_trace(
            state,
            'dialogue_policy',
            status='ok' if not policy_parse_error else 'legacy_fallback',
            next_action=policy.next_action,
            dialogue_act=policy.dialogue_act,
            confidence=policy.confidence,
        )

        critic_obj, critic_raw, critic_meta = None, '', ''
        critic = normalize_critic({'verdict': 'approve', 'reason': 'dialogue_critic_disabled'})
        final_policy, decision_source = policy, 'legacy_compat' if policy_parse_error else 'policy'
        critic_enabled = (not policy_parse_error) and self._env_enabled('CHATROBOT_DIALOGUE_CRITIC_ENABLED')
        if critic_enabled:
            critic_prompt = build_critic_prompt(
                user_text=str(state.get('user_text') or ''),
                normalized_text=str(text or ''),
                persona_block=persona_block,
                policy_decision=policy.to_dict(),
                working_context=working_context,
            )
            try:
                critic_obj, critic_raw, critic_meta = self._call_dialogue_json(critic_prompt, phase='dialogue_critic')
            except Exception as exc:
                logger.exception('dialogue critic failed session=%s err=%s', state.get('session_id'), exc)
                critic_obj, critic_raw, critic_meta = None, str(exc), ''
                state.setdefault('errors', []).append({'step': 'dialogue_critic', 'error': str(exc)})
            critic = normalize_critic(critic_obj)
            final_policy, decision_source = apply_critic(policy, critic)
        if high_risk:
            final_policy = normalize_policy({'next_action': 'high_risk', 'dialogue_act': 'health_emergency', 'reason': risk_reason})
            decision_source = 'safety_override'
        elif not state.get('clarification_switched_intent'):
            resumed_policy = self._policy_for_completed_pending_task(state, str(text or ''))
            if resumed_policy is not None:
                final_policy = resumed_policy
                decision_source = 'pending_clarification_resume'
        policy_risk_level = str(getattr(final_policy, 'risk_level', '') or '').strip().lower()
        policy_risk_reason = str(getattr(final_policy, 'risk_reason', '') or '').strip()
        if not high_risk and (final_policy.next_action == 'high_risk' or policy_risk_level == 'high'):
            high_risk = True
            state['risk_level'] = 'high'
            state['risk_reason'] = policy_risk_reason or final_policy.reason or 'policy_high_risk'
            state['high_risk_intervention'] = True
        if critic_enabled:
            self._append_react_trace(
                state,
                'dialogue_critic',
                status='ok' if critic_obj is not None else 'fallback',
                verdict=critic.verdict,
                final_decision_source=decision_source,
                next_action=final_policy.next_action,
            )

        action = final_policy.next_action
        tool_name = str(final_policy.tool_name or '').strip()
        tool_query = str(final_policy.tool_query or '').strip()
        tool_type = self._tool_type_from_policy(tool_name, action)
        if action == 'use_tool' and tool_type == 'none':
            inferred_tool = self._infer_tool_plan_from_state(state, str(text or ''))
            tool_name = inferred_tool.get('tool_name', '')
            tool_query = inferred_tool.get('tool_query', '')
            tool_type = inferred_tool.get('tool_type', 'none')
        policy_slots = dict(final_policy.slots or {}) if isinstance(getattr(final_policy, 'slots', None), Mapping) else {}
        decision_slots = dict(state.get('slots') or {}) if isinstance(state.get('slots'), dict) else {}
        decision_slots.update({k: v for k, v in policy_slots.items() if v not in (None, '')})
        policy_missing_slots = [str(slot) for slot in (getattr(final_policy, 'missing_slots', None) or []) if str(slot or '').strip()]
        is_complete = action != 'clarify' and not policy_missing_slots
        retrieved_state = state.get('memory_retrieved')
        memory_already_injected = bool(
            state.get('memory_results')
            or (isinstance(retrieved_state, dict) and bool(retrieved_state) and not retrieved_state.get('skipped'))
        )
        tool_payload = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        tool_already_injected = bool(tool_payload or state.get('mcp_result') or state.get('search_context'))
        observed_tool_type = str(tool_payload.get('tool_type') or state.get('tool_type') or 'none')
        stopped_by_round_limit = ''
        need_memory = action == 'retrieve_memory'
        need_tool = action in {'use_tool', 'create_reminder'} and tool_type != 'none'
        if not high_risk and is_complete and need_memory:
            if memory_rounds < REACT_MAX_MEMORY_ROUNDS and not memory_already_injected:
                need_memory = True
            elif not memory_already_injected:
                stopped_by_round_limit = 'memory'
                need_memory = False
            else:
                need_memory = False
        if not high_risk and is_complete and need_tool:
            if tool_rounds < REACT_MAX_TOOL_ROUNDS and not tool_already_injected:
                need_tool = True
            elif not tool_already_injected:
                stopped_by_round_limit = 'tool'
                need_tool = False
            else:
                need_tool = False
        if high_risk:
            next_action = 'high_risk'
        elif action == 'clarify' or policy_missing_slots:
            next_action = 'clarify'
        elif need_memory:
            next_action = 'retrieve_memory'
        elif need_tool:
            next_action = 'use_tool'
        elif action == 'respond_final':
            next_action = 'respond_final'
        else:
            next_action = 'respond'

        compat_intent = self._intent_from_pending_resolution(state, next_action, tool_type, str(text or ''))
        if final_policy.dialogue_act:
            policy_intent = canonicalize_intent(final_policy.dialogue_act)
            simple_policy_intent = policy_intent in {'chat', 'general_chat', 'greeting', 'emotion_share'}
            simple_current_intent = compat_intent in {'chat', 'general_chat', 'greeting', 'emotion_share'}
            if (not simple_policy_intent) or simple_current_intent:
                compat_intent = policy_intent
        if decision_source == 'legacy_compat' and state.get('intent'):
            compat_intent = canonicalize_intent(state.get('intent', compat_intent))
        schema_enforced_intents = {'weather_query', 'reminder_create', 'health_consult'}
        ignored_policy_slots: List[str] = []
        if compat_intent == 'weather_query' and not state.get('pending_task_resumed'):
            city_value = str(decision_slots.get('city') or decision_slots.get('location') or '').strip()
            current_turn_text = f"{state.get('user_text') or ''}\n{text or ''}"
            if city_value and not self._weather_city_mentioned_in_turn(city_value, current_turn_text):
                residence_city = self._extract_city_from_recent_memory(str(state.get('session_id') or 'default'))
                try:
                    city_matches_memory = bool(
                        residence_city
                        and _normalize_city_text(residence_city).lower() == _normalize_city_text(city_value).lower()
                    )
                except Exception:
                    city_matches_memory = bool(residence_city and str(residence_city).lower() == city_value.lower())
                if city_matches_memory:
                    state['weather_city_source'] = 'memory_residence'
                else:
                    decision_slots.pop('city', None)
                    decision_slots.pop('location', None)
                    ignored_policy_slots.extend(['city', 'location'])
        schema_missing = self._schema_missing_slots(compat_intent, decision_slots) if compat_intent in schema_enforced_intents else []
        policy_missing_slots = schema_missing or policy_missing_slots
        if policy_missing_slots and not high_risk:
            is_complete = False
            need_memory = False
            need_tool = False
            next_action = 'clarify'
            if not str(final_policy.clarification_question or '').strip():
                clarification_question = _build_clarification_question(compat_intent, list(policy_missing_slots))
            else:
                clarification_question = final_policy.clarification_question
        else:
            clarification_question = final_policy.clarification_question if next_action == 'clarify' else ''
        final_response = str(getattr(final_policy, 'final_response', '') or '').strip()
        respond_final_allowed = bool(
            next_action == 'respond_final'
            and self._can_accept_respond_final(
                state,
                final_policy=final_policy,
                working_context=working_context,
                intent=compat_intent,
                slots=decision_slots,
                missing_slots=policy_missing_slots,
                text=str(text or ''),
                high_risk=high_risk,
            )
        )
        if next_action == 'respond_final' and not respond_final_allowed:
            next_action = 'respond'
            final_response = ''
        decision = {
            'normalized_text': text,
            'intent': compat_intent,
            'slots': decision_slots,
            'missing_slots': list(policy_missing_slots),
            'is_complete': is_complete,
            'clarification_question': clarification_question,
            'need_memory': need_memory,
            'memory_query': final_policy.memory_query or str(text or '') if need_memory else '',
            'need_tool': need_tool,
            'tool_hint': tool_type if need_tool else '',
            'tool_type': tool_type if need_tool else (observed_tool_type if tool_already_injected else 'none'),
            'tool_name': tool_name if need_tool else '',
            'tool_query': tool_query or str(text or '') if need_tool else '',
            'risk_level': state.get('risk_level', 'normal'),
            'risk_reason': state.get('risk_reason', ''),
            'next_action': next_action,
            'response_plan': self._build_response_plan(next_action),
            'final_response': final_response if respond_final_allowed else '',
            'respond_final_allowed': respond_final_allowed,
            'ignored_policy_slots': ignored_policy_slots,
            'memory_rounds': memory_rounds,
            'tool_rounds': tool_rounds,
            'policy_decision': policy.to_dict(),
            'critic_decision': critic.to_dict(),
            'final_decision_source': decision_source,
            'dialogue_act': final_policy.dialogue_act,
            'response_style': final_policy.response_style,
            'policy_raw': policy_raw[:1200],
            'critic_raw': critic_raw[:1200],
            'policy_meta': policy_meta,
            'critic_meta': critic_meta,
        }
        if (
            not high_risk
            and not tool_already_injected
            and decision['intent'] in {'chat', 'greeting', 'general_chat'}
        ):
            rescue_state: ChatState = {
                'intent': decision['intent'],
                'slots': dict(decision.get('slots') or {}),
                'user_text': str(state.get('user_text') or ''),
                'normalized_text': str(text or ''),
                'schema_validation': dict(state.get('schema_validation') or {}),
            }
            self._rescue_compound_request_intent(rescue_state)
            if rescue_state.get('intent') == 'weather_query':
                rescue_slots = dict(rescue_state.get('slots') or {})
                missing = list(rescue_state.get('missing_slots') or [])
                is_complete = not bool(missing)
                need_memory = False
                need_tool = is_complete
                tool_type = 'mcp_content' if need_tool else 'none'
                next_action = 'use_tool' if need_tool else 'clarify'
                query = self._weather_query_from_state({'intent': 'weather_query', 'slots': rescue_slots}) or str(text or '')
                decision.update(
                    {
                        'intent': 'weather_query',
                        'slots': rescue_slots,
                        'missing_slots': list(missing),
                        'is_complete': is_complete,
                        'clarification_question': str(rescue_state.get('clarification_question') or ''),
                        'need_memory': False,
                        'memory_query': '',
                        'need_tool': need_tool,
                        'tool_hint': 'weather_lookup' if need_tool else '',
                        'tool_type': tool_type,
                        'tool_name': 'weather_lookup' if need_tool else '',
                        'tool_query': query if need_tool else '',
                        'next_action': next_action,
                        'response_plan': self._build_response_plan(next_action),
                        'final_decision_source': 'deterministic_weather_rescue',
                        'dialogue_act': 'weather_query',
                        'weather_policy_rescue': True,
                    }
                )
                state['schema_validation'] = dict(rescue_state.get('schema_validation') or {})
        if stopped_by_round_limit:
            decision['stopped_by_round_limit'] = stopped_by_round_limit
        decision = self._apply_structured_clarification_state(state, final_policy, decision)
        is_complete = bool(decision.get('is_complete'))
        need_memory = bool(decision.get('need_memory'))
        need_tool = bool(decision.get('need_tool'))
        tool_type = str(decision.get('tool_type') or tool_type or 'none')
        next_action = str(decision.get('next_action') or next_action)
        state['intent'] = decision['intent']
        state['slots'] = decision['slots']
        if is_complete:
            state['missing_slots'] = []
        elif decision.get('missing_slots'):
            state['missing_slots'] = list(decision.get('missing_slots') or [])
        elif state.get('missing_slots'):
            state['missing_slots'] = self._schema_missing_slots(decision['intent'], decision['slots'])
        else:
            state['missing_slots'] = []
        state['need_clarification'] = not is_complete
        state['requires_clarification'] = not is_complete
        state['clarification_question'] = decision['clarification_question']
        state['decision_result'] = decision
        state['is_complete'] = is_complete
        state['need_memory'] = need_memory
        state['memory_query'] = decision['memory_query']
        state['need_tool'] = need_tool
        state['need_external_search'] = need_tool
        state['tool_hint'] = decision['tool_hint']
        state['tool_type'] = decision['tool_type']
        state['tool_name'] = decision.get('tool_name', '')
        state['tool_needed'] = decision['tool_type'] if (need_tool or tool_already_injected) else 'none'
        state['tool_query'] = decision['tool_query']
        state['response_plan'] = decision['response_plan']
        state['dialogue_act'] = decision.get('dialogue_act') or final_policy.dialogue_act
        state['response_style'] = final_policy.response_style
        state['policy_decision'] = policy.to_dict()
        state['critic_decision'] = critic.to_dict()
        if next_action == 'respond_final' and decision.get('final_response'):
            answer = str(decision.get('final_response') or '').strip()
            state['response'] = answer
            state['final_response'] = answer
            state['response_draft'] = answer
            state['final_prompt_skip_reason'] = 'respond_final_from_decision_center'
            state['need_memory'] = False
            state['need_tool'] = False
            state['need_external_search'] = False
            state['tool_hint'] = ''
            state['tool_type'] = 'none'
            state['tool_name'] = ''
            state['tool_needed'] = 'none'
            state['tool_query'] = ''
        state['flow_version'] = 'final_react'
        state['final_react_enabled'] = True
        state['graph_source'] = 'cognitive_module.main.ChatGraph'
        self._append_react_trace(
            state,
            'llm_decision_center',
            next_action=next_action,
            is_complete=is_complete,
            need_memory=need_memory,
            need_tool=need_tool,
            risk_level=state.get('risk_level', 'normal'),
            stopped_by_round_limit=stopped_by_round_limit,
        )
        logger.info(
            'final_react llm_decision_center session=%s graph=%s decision=%s',
            state.get('session_id'),
            state.get('graph_source'),
            json.dumps(decision, ensure_ascii=False),
        )
        return state

    @staticmethod
    def _rescue_compound_request_intent(state: ChatState) -> None:
        intent = canonicalize_intent(state.get('intent', 'chat'))
        if intent not in {'greeting', 'chat', 'general_chat'}:
            return
        text = str(state.get('user_text') or state.get('normalized_text') or '')
        if not text or not any(k in text for k in ('天气', '气温', '温度', '下雨', '下雪', '空气质量', '冷不冷', '热不热', '多少度')):
            return
        slots = dict(state.get('slots') or {}) if isinstance(state.get('slots'), dict) else {}
        try:
            rescued_slots = _extract_local_slots_for_intent(text, 'weather_query')
        except Exception:
            rescued_slots = {}
        slots.update({k: v for k, v in dict(rescued_slots or {}).items() if v not in (None, '')})
        missing = check_missing_slots('weather_query', slots)
        state['intent'] = 'weather_query'
        state['slots'] = slots
        state['missing_slots'] = list(missing)
        state['requires_clarification'] = bool(missing)
        state['need_clarification'] = bool(missing)
        state['should_execute_action'] = True
        state['intent_strength'] = 'strong'
        state['is_action_request'] = True
        if missing:
            state['clarification_question'] = _build_clarification_question('weather_query', list(missing))
        validation = dict(state.get('schema_validation') or {})
        validation['compound_request_rescue'] = True
        validation['compound_request_rescue_from'] = intent
        state['schema_validation'] = validation

    def _completeness_judge_node(self, state: ChatState) -> ChatState:
        decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
        missing = [str(slot) for slot in (decision.get('missing_slots') or state.get('missing_slots') or []) if str(slot or '').strip()]
        requires = bool(
            decision.get('requires_clarification')
            or state.get('requires_clarification')
            or state.get('need_clarification')
        )
        complete = bool(decision.get('is_complete', state.get('is_complete', True))) and not missing and not requires
        state['is_complete'] = complete
        state['need_clarification'] = not complete
        state['requires_clarification'] = not complete
        if missing:
            state['missing_slots'] = missing
        self._append_react_trace(state, 'completeness_judge', is_complete=state['is_complete'], missing_slots=missing)
        return state

    def _memory_need_judge_node(self, state: ChatState) -> ChatState:
        need = bool((state.get('decision_result') or {}).get('need_memory') and int(state.get('memory_rounds') or 0) < REACT_MAX_MEMORY_ROUNDS)
        state['need_memory'] = need
        if not need and (state.get('decision_result') or {}).get('need_memory'):
            self._append_react_trace(state, 'memory_need_judge', need_memory=False, stopped_by_round_limit=True)
        else:
            self._append_react_trace(state, 'memory_need_judge', need_memory=need, memory_query=state.get('memory_query', ''))
        return state

    def _memory_result_injection_node(self, state: ChatState) -> ChatState:
        retrieved = state.get('memory_retrieved') if isinstance(state.get('memory_retrieved'), dict) else {}
        results = state.get('memory_results') or {
            'ok': True,
            'items': retrieved.get('memory_context') or retrieved.get('long_term') or [],
            'summary': retrieved.get('summary') or '',
        }
        state['memory_results'] = results
        state['need_memory'] = False
        self._append_react_trace(
            state,
            'memory_result_injection',
            status='ok' if results.get('ok', True) else 'failed',
            result_count=len(results.get('items') or []),
        )
        return state

    def _external_tool_need_judge_node(self, state: ChatState) -> ChatState:
        need = bool((state.get('decision_result') or {}).get('need_tool') and int(state.get('tool_rounds') or 0) < REACT_MAX_TOOL_ROUNDS)
        decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
        if (
            not need
            and not state.get('response_draft')
            and not state.get('need_clarification')
            and not state.get('requires_clarification')
            and not state.get('high_risk_intervention')
            and not (state.get('tool_results') or state.get('mcp_result') or state.get('search_context'))
            and int(state.get('tool_rounds') or 0) < REACT_MAX_TOOL_ROUNDS
        ):
            text = str(state.get('normalized_text') or state.get('user_text') or '')
            slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
            try:
                rescue = build_search_decision(
                    canonicalize_intent(state.get('intent', 'chat')),
                    slots,
                    str(state.get('user_text') or ''),
                    text,
                    default_city=self._default_city,
                )
            except Exception:
                rescue = {}
            if rescue.get('need_external_search') or str(rescue.get('tool_needed') or 'none') != 'none':
                plan = self._infer_tool_plan_from_state(state, text)
                tool_type = str(plan.get('tool_type') or 'none')
                if tool_type != 'none':
                    need = True
                    state['tool_type'] = tool_type
                    state['tool_hint'] = tool_type
                    state['tool_name'] = str(plan.get('tool_name') or '')
                    state['tool_query'] = str(plan.get('tool_query') or text or '')
                    state['tool_needed'] = tool_type
                    decision = {
                        **decision,
                        'need_tool': True,
                        'tool_hint': tool_type,
                        'tool_type': tool_type,
                        'tool_name': state['tool_name'],
                        'tool_query': state['tool_query'],
                        'next_action': 'use_tool',
                        'response_plan': self._build_response_plan('use_tool'),
                        'final_decision_source': 'deterministic_tool_rescue',
                        'tool_rescue_decision': dict(rescue),
                        'final_response': '',
                        'respond_final_allowed': False,
                    }
                    state['decision_result'] = decision
        state['need_tool'] = need
        state['need_external_search'] = need
        if not need and (state.get('decision_result') or {}).get('need_tool'):
            self._append_react_trace(state, 'external_tool_need_judge', need_tool=False, stopped_by_round_limit=True)
        else:
            self._append_react_trace(state, 'external_tool_need_judge', need_tool=need, tool_type=state.get('tool_type', 'none'))
        return state

    def _tool_type_judge_node(self, state: ChatState) -> ChatState:
        self._append_react_trace(state, 'tool_type_judge', tool_type=state.get('tool_type', 'none'))
        return state

    def _llm_research_decision(
        self,
        question: str,
        facts: Mapping[str, Any],
        evidence_items: List[Mapping[str, Any]],
        step_index: int,
        previous_queries: List[str],
    ) -> Dict[str, Any]:
        evidence = _evidence_text(evidence_items, max_chars=5000)
        prompt = (
            '你是检索代理的证据判断器。只能依据 evidence 判断，不要使用外部常识。\n'
            '请只输出一行 JSON，不要 Markdown。\n'
            '字段：can_answer(bool), answer(str), resolved_facts(object), missing_facts(array), next_query(str), confidence(high|medium|low)。\n'
            '如果证据不足以回答，can_answer=false，并给出下一条最有价值的搜索 query。\n'
            f'用户问题: {question}\n'
            f'已解析事实: {json.dumps(dict(facts or {}), ensure_ascii=False)}\n'
            f'已搜索 query: {json.dumps(previous_queries, ensure_ascii=False)}\n'
            f'当前步数: {step_index}/{REACT_MAX_RESEARCH_STEPS}\n'
            f'evidence:\n{evidence or "无"}\n'
        )
        try:
            raw, _meta = call_llm_with_retry(prompt, retries=1, interval_s=0)
        except Exception as exc:
            return {'error': str(exc)}
        obj = _json_object_from_llm_text(raw)
        return obj or {'raw': raw[:300]}

    def _run_iterative_research(self, state: ChatState, query: str) -> Dict[str, Any]:
        weather_query = self._weather_query_from_state(state)
        if weather_query:
            query = weather_query
            question = weather_query
        else:
            query = _expand_relative_search_dates(str(query or '').strip())
            question = str(state.get('user_text') or query or '').strip()
        required_facts = _infer_required_facts(question)
        max_research_steps = max(int(REACT_MAX_RESEARCH_STEPS or 1), min(6, len(required_facts)))
        session_id = state.get('session_id', '')
        research_trace: List[Dict[str, Any]] = []
        evidence_items: List[Dict[str, Any]] = []
        resolved_facts: Dict[str, Any] = {}
        previous_queries: List[str] = []
        merged_payload: Dict[str, Any] = {
            'ok': False,
            'provider': 'bocha',
            'query': query,
            'queries': [],
            'answer': '',
            'results': [],
            'error': None,
            'elapsed_ms': 0,
        }
        if weather_query or (query and query != question):
            next_query = query
        else:
            next_query = _next_research_query(question, resolved_facts, _missing_required_facts(question, resolved_facts), []) or query
        stopped_by = ''
        answerability: Dict[str, Any] = {}

        for step_index in range(1, max_research_steps + 1):
            next_query = str(next_query or '').strip()
            if not next_query:
                stopped_by = 'no_next_query'
                break
            if next_query in previous_queries:
                next_query = _next_research_query(question, resolved_facts, _missing_required_facts(question, resolved_facts), previous_queries)
                if not next_query:
                    stopped_by = 'duplicate_query'
                    break
            previous_queries.append(next_query)
            result = tavily_search(next_query, session_id, question, max_results=TAVILY_MAX_RESULTS)
            if step_index == 1:
                merged_payload = dict(result or {})
                merged_payload['queries'] = list(previous_queries)
            else:
                merged_payload = self._merge_research_payload(merged_payload, result, previous_queries)
            step_evidence = _research_evidence_items(result, next_query, limit=TAVILY_MAX_RESULTS)
            evidence_items.extend(step_evidence)
            resolved_facts = _extract_research_facts(question, evidence_items, resolved_facts)
            answerability = _research_answerability(question, resolved_facts, evidence_items)

            llm_decision = self._llm_research_decision(question, resolved_facts, evidence_items, step_index, previous_queries)
            llm_facts = llm_decision.get('resolved_facts') if isinstance(llm_decision.get('resolved_facts'), dict) else {}
            for k, v in llm_facts.items():
                if v and k not in resolved_facts and _is_supported_value(v, evidence_items):
                    resolved_facts[k] = v
            missing_after_llm = _missing_required_facts(question, resolved_facts)
            if isinstance(llm_decision.get('answer'), str) and llm_decision.get('can_answer') is True and not missing_after_llm:
                resolved_facts['final_answer'] = str(llm_decision.get('answer') or '').strip()
                answerability = _research_answerability(question, resolved_facts, evidence_items)
                answerability['can_answer'] = True
                answerability['answer'] = resolved_facts['final_answer']
                answerability['confidence'] = str(llm_decision.get('confidence') or answerability.get('confidence') or 'medium')
                answerability['missing_facts'] = []
            missing = list(answerability.get('missing_facts') or _missing_required_facts(question, resolved_facts))
            research_trace.append(
                {
                    'step_index': step_index,
                    'query': next_query,
                    'status': 'ok' if result.get('ok') else 'failed',
                    'result_count': len(result.get('results') or []),
                    'evidence_count': len(step_evidence),
                    'resolved_facts': dict(resolved_facts),
                    'missing_facts': missing,
                    'can_answer': bool(answerability.get('can_answer')),
                    'next_query': str(llm_decision.get('next_query') or ''),
                    'error': result.get('error') or '',
                }
            )
            if answerability.get('can_answer'):
                stopped_by = 'answerable'
                break
            if not result.get('ok') and not step_evidence:
                stopped_by = 'search_failed'
                break
            llm_next = str(llm_decision.get('next_query') or '').strip()
            next_query = llm_next or _next_research_query(question, resolved_facts, missing, previous_queries)
            if step_index >= max_research_steps:
                stopped_by = 'max_research_steps'

        if not answerability:
            answerability = _research_answerability(question, resolved_facts, evidence_items, stopped_by=stopped_by)
        answerability['stopped_by'] = stopped_by or answerability.get('stopped_by') or ''
        merged_payload['queries'] = list(previous_queries)
        merged_payload['ok'] = bool((merged_payload.get('ok') and (merged_payload.get('answer') or merged_payload.get('results'))) or evidence_items)
        return {
            'payload': merged_payload,
            'research_trace': research_trace,
            'evidence_items': evidence_items,
            'resolved_facts': resolved_facts,
            'answerability': answerability,
            'missing_facts': list(answerability.get('missing_facts') or _missing_required_facts(question, resolved_facts)),
        }

    def _weather_query_from_state(self, state: ChatState) -> str:
        if canonicalize_intent(state.get('intent', 'chat')) != 'weather_query':
            return ''
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        city = str(slots.get('city') or slots.get('location') or '').strip()
        if not city:
            return ''
        date = str(slots.get('date') or 'today').strip()
        date_text = _weather_date_label(date)
        return f'{city}{date_text}天气预报'

    @staticmethod
    def _merge_research_payload(base: Mapping[str, Any], extra: Mapping[str, Any], queries: List[str]) -> Dict[str, Any]:
        merged = dict(base or {})
        answers = [str(merged.get('answer') or '').strip(), str(extra.get('answer') or '').strip()]
        merged['answer'] = '\n'.join([a for a in answers if a])
        seen: set = set()
        rows: List[Dict[str, Any]] = []
        for item in list(merged.get('results') or []) + list(extra.get('results') or []):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get('url') or item.get('title') or item.get('content') or '')[:180]
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(item))
        merged['results'] = rows[: max(TAVILY_MAX_RESULTS * REACT_MAX_RESEARCH_STEPS, TAVILY_MAX_RESULTS)]
        merged['ok'] = bool(
            (merged.get('ok') and (merged.get('answer') or merged.get('results')))
            or (extra.get('ok') and (extra.get('answer') or extra.get('results')))
        )
        merged['elapsed_ms'] = int(merged.get('elapsed_ms') or 0) + int(extra.get('elapsed_ms') or 0)
        merged['queries'] = list(queries)
        errors = [str(merged.get('error') or '').strip(), str(extra.get('error') or '').strip()]
        merged['error'] = '; '.join([e for e in errors if e]) or None
        return merged

    def _tavily_search_node(self, state: ChatState) -> ChatState:
        query = str(state.get('tool_query') or state.get('normalized_text') or state.get('user_text') or '').strip()
        weather_query = self._weather_query_from_state(state)
        if weather_query:
            query = weather_query
            state['tool_query'] = query
        state['mcp_search_query'] = query
        research = self._run_iterative_research(state, query)
        result = research['payload']
        context = build_search_context_from_tavily(result)
        answerability = research.get('answerability') or {}
        fact_answer = str(answerability.get('answer') or '').strip() if answerability.get('can_answer') else ''
        structured = {
            'ok': bool(result.get('ok') and (result.get('answer') or result.get('results'))),
            'provider': result.get('provider') or 'bocha',
            'tool_type': 'tavily_search',
            'tool_name': result.get('tool_name') or 'bocha.web_search',
            'query': query,
            'queries': result.get('queries') or [query],
            'answer': str(result.get('answer') or ''),
            'fact_answer': fact_answer,
            'results': _tavily_result_items(result, limit=TAVILY_MAX_RESULTS),
            'preview_text': _search_preview_text(result, limit=2),
            'summary': context,
            'research_trace': research.get('research_trace') or [],
            'evidence_items': research.get('evidence_items') or [],
            'resolved_facts': research.get('resolved_facts') or {},
            'missing_facts': research.get('missing_facts') or [],
            'answerability': answerability,
            'error': result.get('error'),
            'http_status': result.get('http_status'),
            'elapsed_ms': result.get('elapsed_ms', 0),
        }
        if canonicalize_intent(state.get('intent', 'chat')) == 'weather_query' and structured['ok'] and not self._weather_result_has_weather_semantics(structured):
            self._mark_weather_result_not_relevant(state, structured, query)
        state['search_context'] = context
        state['mcp_result'] = structured
        state['tool_results'] = structured
        state['research_trace'] = structured['research_trace']
        state['evidence_items'] = structured['evidence_items']
        state['resolved_facts'] = structured['resolved_facts']
        state['missing_facts'] = structured['missing_facts']
        state['answerability'] = structured['answerability']
        state['external_search_failed'] = not structured['ok']
        self._append_react_trace(
            state,
            'tavily_search',
            status='ok' if structured['ok'] else 'failed',
            query=query,
            queries=structured.get('queries', []),
            result_count=len(structured['results']),
            research_steps=len(structured['research_trace']),
            answerability=answerability.get('stopped_by', ''),
            can_answer=bool(answerability.get('can_answer')),
            error=structured.get('error') or '',
        )
        return state

    def _tool_result_injection_node(self, state: ChatState) -> ChatState:
        state['tool_rounds'] = int(state.get('tool_rounds') or 0) + 1
        state['need_tool'] = False
        state['need_external_search'] = True
        result = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if result.get('summary'):
            if result.get('tool_type') == 'mcp_content':
                state['mcp_context'] = str(result.get('summary') or '')
            else:
                state['search_context'] = str(result.get('summary') or '')
        self._append_react_trace(
            state,
            'tool_result_injection',
            status='ok' if result.get('ok') else 'failed',
            tool_type=result.get('tool_type', state.get('tool_type', 'none')),
        )
        return state

    def _high_risk_judge_node(self, state: ChatState) -> ChatState:
        high_risk, reason = self._detect_high_risk(state, state.get('normalized_text') or state.get('user_text') or '')
        if high_risk:
            state['risk_level'] = 'high'
            state['risk_reason'] = reason or state.get('risk_reason', '')
            state['high_risk_intervention'] = True
        self._append_react_trace(state, 'high_risk_judge', risk_level=state.get('risk_level', 'normal'), reason=state.get('risk_reason', ''))
        return state

    def _route_after_decision_center(self, state: ChatState) -> str:
        return 'high_risk' if (state.get('decision_result') or {}).get('next_action') == 'high_risk' else 'continue'

    def _route_after_completeness(self, state: ChatState) -> str:
        return 'complete' if state.get('is_complete', True) else 'clarify'

    def _route_after_memory_need(self, state: ChatState) -> str:
        return 'retrieve_memory' if state.get('need_memory') else 'skip_memory'

    def _route_after_tool_need(self, state: ChatState) -> str:
        return 'use_tool' if state.get('need_tool') else 'skip_tool'

    def _route_after_tool_type(self, state: ChatState) -> str:
        tool_type = str(state.get('tool_type') or 'none')
        if tool_type in {'mcp_content', 'tavily_search'}:
            return tool_type
        if tool_type == 'action_executor':
            return 'action_executor'
        return 'none'

    def _emotion_node(self, state: ChatState) -> ChatState:
        """写入 state['emotion']：优先使用语音 SenseVoice；纯文本走轻量规则兜底。"""
        preset = (state.get('emotion_preset') or '').strip()
        if preset in ('neutral', 'negative', 'positive', 'curious'):
            state['emotion'] = preset
        else:
            state['emotion'] = _rule_emotion_from_text(state.get('user_text', ''))
        return state

    def _intent_slot_node(self, state: ChatState) -> ChatState:
        """意图 + 槽位：首轮 DashScope 一次结构化；澄清轮 DashScope 槽位补全。"""
        session_id = state.get('session_id', 'default')
        text = state.get('user_text', '')
        turn_id = int(state.get('turn_id') or 0)
        if turn_id <= 0:
            turn_context = self.begin_turn_context(session_id)
            turn_id = int(turn_context.get('turn_id') or 0)
            state['turn_id'] = turn_id
            state['stream_id'] = str(turn_context.get('stream_id') or '')
            state['client_turn_id'] = turn_context.get('client_turn_id')
        working_context_before = self._working_context_snapshot(session_id)
        pending = self._pending_clarifications.get(session_id)
        if not pending:
            pending = self._pending_from_working_context(working_context_before, turn_id)
        dialog_context = self._build_intent_dialog_context(session_id, text, pending)
        extractor_dialog_context = [] if pending else dialog_context

        state['raw_text'] = text
        state['pending_before'] = dict(pending or {})
        state['working_context_before'] = working_context_before
        state['intent_dialog_context'] = dialog_context
        state['llm_prompt_summary'] = build_prompt_summary(pending, dialog_context)
        state['llm_raw_output'] = ''
        state['intent_result_before_validation'] = {}
        state['intent_result_after_validation'] = {}
        state['schema_validation'] = {}
        state['turn_id'] = turn_id
        state['pending_clarification'] = {}
        state['clarification_debug'] = {}
        state['clarification_resolved'] = False
        state['clarification_cancelled'] = False
        state['clarification_switched_intent'] = False
        state['terminal_response'] = ''
        state['next_node'] = 'memory_retriever'
        state['utterance_type'] = 'unknown'
        state['should_write_memory'] = False
        state['should_execute_action'] = False
        state['requires_clarification'] = False
        state['memory_candidates'] = []

        extracted = None
        try:
            extracted = self._dashscope_intent_slots.extract(
                text,
                raw_user_text=text,
                pending_state=pending,
                dialog_context=extractor_dialog_context,
            )
        except TypeError:
            extracted = self._dashscope_intent_slots.extract(text)
        except Exception as exc:
            logger.warning('intent_slot extractor failed session=%s err=%s', session_id, exc)
            extracted = _dashscope_fallback_intent_slots(text)

        result = coerce_intent_detection_result(extracted, text, pending_state=pending, source='dashscope')
        state['llm_raw_output'] = str(result.raw_output or '')
        state['intent_result_before_validation'] = dict(result.before_validation or {})
        state['intent_result_after_validation'] = dict(result.after_validation or result.to_dict())
        state['schema_validation'] = dict(result.schema_validation or {})
        state['clarification_debug'] = dict(result.schema_validation or {})
        if result.normalized_text:
            state['normalized_text'] = result.normalized_text
        state['utterance_type'] = str(result.utterance_type or 'unknown')
        state['intent'] = canonicalize_intent(result.intent)
        state['slots'] = dict(result.slots or {})
        state['missing_slots'] = list(result.missing_slots or [])
        state['memory_candidates'] = list(result.memory_candidates or [])
        state['should_write_memory'] = bool(result.should_write_memory)
        state['should_execute_action'] = bool(result.should_execute_action)
        state['requires_clarification'] = bool(result.requires_clarification)
        state['intent_strength'] = str(getattr(result, 'intent_strength', '') or ('strong' if state['should_execute_action'] else 'soft'))
        state['is_action_request'] = bool(getattr(result, 'is_action_request', state['should_execute_action']))
        state['memory_candidate'] = bool(getattr(result, 'memory_candidate', False))
        state['clarification_question'] = str(result.clarification_question or '')
        state['clarification_resolved'] = not bool(result.missing_slots)
        state['clarification_cancelled'] = state['intent'] == 'cancel'
        state['clarification_switched_intent'] = bool(
            pending
            and state['intent'] != canonicalize_intent(pending.get('intent'))
            and state['utterance_type'] != 'answer'
        )
        state['response'] = state.get('response', '')
        state['pending_clarification'] = {}

        if state['intent'] == 'weather_query' and not state['slots'].get('city') and 'city' in state['missing_slots']:
            residence_city = self._extract_city_from_recent_memory(session_id)
            if residence_city:
                state['slots']['city'] = residence_city
                state['missing_slots'] = [slot for slot in state['missing_slots'] if slot != 'city']
                state['weather_city_source'] = 'memory_residence'
                state['clarification_question'] = ''
                state['clarification_resolved'] = not bool(state['missing_slots'])
                state['intent_result_after_validation']['slots'] = dict(state['slots'])
                state['intent_result_after_validation']['missing_slots'] = list(state['missing_slots'])
        elif state['intent'] == 'weather_query' and state['slots'].get('city') and not state.get('weather_city_source'):
            slot_city = str(state['slots'].get('city') or '').strip()
            if slot_city and slot_city not in str(text or ''):
                residence_city = self._extract_city_from_recent_memory(session_id)
                if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(slot_city):
                    state['weather_city_source'] = 'memory_residence'

        if state['intent'] == 'cancel':
            self._pending_clarifications.pop(session_id, None)
            self._session_turns.pop(session_id, None)
            state['need_clarification'] = False
            state['requires_clarification'] = False
            state['missing_slots'] = []
            state['should_execute_action'] = False
            state['next_node'] = 'memory_retriever'
            state['route'] = ['dialect_normalizer', 'intent_slot', 'memory_retriever', 'tool_router', 'units', 'action_executor', 'mcp_content', 'llm_decision_hub', 'response_generator', 'memory_writer']
            return state

        if state['missing_slots'] and state['intent_strength'] == 'strong':
            question = state['clarification_question'] or self._clarification.make_question(state['intent'], state['missing_slots'])
            state['clarification_question'] = question
            pending_state = _build_pending_clarification_state(
                state['intent'],
                state['slots'],
                state['missing_slots'],
                question,
                turn_id,
            )
            self._pending_clarifications[session_id] = pending_state
            state['pending_clarification'] = dict(pending_state)
            state['next_node'] = 'clarify'
            state['need_clarification'] = True
            state['clarification_debug'] = {
                **state['clarification_debug'],
                'reason': 'missing_required_slots',
                'intent': canonicalize_intent(state['intent']),
                'missing_slots': list(state['missing_slots']),
            }
            state['route'] = ['dialect_normalizer', 'intent_slot', 'clarify']
        else:
            self._pending_clarifications.pop(session_id, None)
            self._session_turns.pop(session_id, None)
            state['next_node'] = 'memory_retriever'
            state['need_clarification'] = False
            state['requires_clarification'] = False
            state['missing_slots'] = []
            state['route'] = ['dialect_normalizer', 'intent_slot', 'memory_retriever', 'tool_router', 'units', 'action_executor', 'mcp_content', 'llm_decision_hub', 'response_generator', 'memory_writer']
        state['clarification_cancelled'] = False
        state['requires_clarification'] = bool(state['missing_slots'])
        return state

    def _route_after_slot(self, state: ChatState) -> str:
        """Updated to support target Mermaid: after intent_slot, go to clarify or memory_retriever (for convergence to llm决策中枢)."""
        if state.get('terminal_response'):
            return 'terminate'
        if state.get('need_clarification', False):
            return 'clarify'
        return 'continue'  # maps to memory_retriever in new graph

    def _route_after_clarify(self, state: ChatState) -> str:
        """End this turn after asking for missing info; the next user reply re-enters intent_slot."""
        if state.get('need_clarification', False):
            return 'wait_user'
        return 'to_hub'

    def _route_high_risk(self, state: ChatState) -> str:
        """Route from llm决策中枢: high risk to M, else normal to response_generator."""
        if state.get('high_risk_intervention', False) or state.get('risk_level') == 'high':
            return 'high_risk'
        return 'normal'

    def _clarify_node(self, state: ChatState) -> ChatState:
        """澄清分支 (F)：支持回路。如果仍缺失槽位，设置 flag 回 D；否则准备进入 llm决策中枢。"""
        q = state.get('clarification_question', '').strip()
        state['response'] = _to_simplified_chinese(q or '为了更准确地帮你，我需要补充一点信息。')
        state['next_node'] = 'END'
        # For loop support in Mermaid (F --> D)
        if state.get('missing_slots'):
            state['need_clarification'] = True
        else:
            state['need_clarification'] = False
        self._append_react_trace(
            state,
            'clarification',
            missing_slots=list(state.get('missing_slots') or []),
            question=state.get('response', ''),
        )
        return state

    def _dialect_normalizer_node(self, state: ChatState) -> ChatState:
        """C: 方言归一化 + 口语修正 (called from API or as node)."""
        text = state.get('user_text', '')
        state['normalized_text'] = normalize_asr_text(text)
        return state

    def _memory_retriever_node(self, state: ChatState) -> ChatState:
        """E: memory_retriever as an optional ReACT capability.

        The old graph always retrieved memory after slot completion. The final
        ReACT flow keeps the node in the graph but makes it a no-op unless the
        decision signals a personal/history dependent turn.
        """
        session_id = str(state.get('session_id') or state.get('person_id') or 'default')
        state['session_id'] = session_id
        raw_query = state.get('normalized_text') or state.get('user_text', '')
        classifier_text = state.get('user_text') if state.get('intent') == 'memory_query' else raw_query
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        query_spec = classify_memory_query(str(classifier_text or raw_query or ''), intent=str(state.get('intent') or ''), slots=slots)
        query = query_spec.expanded_query or str(raw_query or '')
        short_memory = self._session_memory.get(session_id, [])
        high_risk_words = ['救命', '胸口剧痛', '胸口很痛', '胸口闷', '呼吸困难', '喘不过气', '喘不上气', '晕倒', '摔倒', '失去意识', '不想活了', '想自杀']
        need_memory = bool(
            state.get('need_memory')
            or state.get('intent') == 'memory_query'
            or _looks_like_self_memory_lookup(raw_query)
            or any(k in str(raw_query or '') for k in ('你还记得', '你记得', '我之前说过', '上次', '按之前', '之前那个', '我的药', '我的习惯', '我喜欢什么音乐'))
        )
        if any(k in str(raw_query or '') for k in high_risk_words):
            need_memory = False
        state['need_memory'] = need_memory
        state['memory_query'] = query if need_memory else ''
        state['memory_query_spec'] = {
            'original_query': query_spec.original_query,
            'query_type': query_spec.query_type,
            'domains': list(query_spec.domains),
            'target_memory_types': list(query_spec.target_memory_types),
            'expanded_query': query_spec.expanded_query,
            'strict_domain': bool(query_spec.strict_domain),
        } if need_memory else {}
        if not need_memory:
            state['memory_retrieved'] = {
                'long_term': [],
                'short_term': [],
                'memory_context': [],
                'conflicts': [],
                'summary': '本轮 ReACT 决策不需要记忆检索。',
                'skipped': True,
            }
            state['memory_context'] = []
            state['memory'] = []
            logger.info('memory retrieve skipped by ReACT session=%s query=%s', session_id, str(raw_query or '')[:200])
            return state
        logger.info(
            'memory retrieve request session=%s backend=%s query=%s type=%s domains=%s short_term=%s',
            session_id,
            self._memory_backend_mode,
            str(query or '')[:300],
            query_spec.query_type,
            ','.join(query_spec.domains),
            len(short_memory),
        )
        try:
            if hasattr(self._mem0, 'search_memory'):
                long_term = self._normalize_memory_hits(
                    self._mem0.search_memory(query, limit=self._memory_top_k, user_id=session_id)
                )
            else:
                long_term = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, query, top_k=self._memory_top_k))
        except Exception as exc:
            logger.exception('memory retrieve failed session=%s query=%s err=%s', session_id, query, exc)
            state['memory_rounds'] = int(state.get('memory_rounds') or 0) + 1
            state['memory_retrieved'] = {
                'long_term': [],
                'short_term': list(short_memory[-6:]),
                'memory_context': [],
                'conflicts': [],
                'summary': '记忆检索暂时不可用。',
                'error': str(exc),
            }
            state['memory_context'] = []
            state['memory'] = []
            state['memory_results'] = {'ok': False, 'query': query, 'items': [], 'summary': '', 'error': str(exc)}
            state.setdefault('errors', []).append({'step': 'memory_retriever', 'error': str(exc)})
            self._append_react_trace(state, 'memory_retriever', query=query, status='failed')
            return state
        memory_context = []
        for item in long_term:
            metadata = dict(item.get('metadata') or {})
            context_item = {
                'memory_id': str(item.get('memory_id') or item.get('id') or ''),
                'memory_text': str(item.get('content') or ''),
                'text': str(item.get('content') or ''),
                'type': str(item.get('memory_type') or metadata.get('memory_type') or 'other'),
                'score': float(item.get('score') or 0.0),
                'metadata': metadata,
                'created_at': str(item.get('created_at') or ''),
                'updated_at': str(item.get('updated_at') or ''),
                'conflict': bool(item.get('conflict') or metadata.get('conflict')),
            }
            memory_context.append(context_item)
        conflicts = [item for item in memory_context if item.get('conflict')]
        detected_conflicts = _mark_retrieved_preference_conflicts(memory_context)
        for item in detected_conflicts:
            if item not in conflicts:
                conflicts.append(item)
        short_term = list(short_memory[-6:])
        summary_bits = [item['content'] for item in long_term[:3] if item.get('content')]
        if conflicts:
            summary_bits.insert(0, f"检测到{len(conflicts)}条可能冲突记忆。")
        if short_term:
            summary_bits.append(f"最近对话共有{len(short_term)}条短期记忆。")
        summary = '；'.join(summary_bits) if summary_bits else '暂无长期记忆命中。'
        scope_memory_answer = {}
        if state.get('intent') == 'memory_query' and hasattr(self._mem0, 'answer_memory_query'):
            answer_question = str(classifier_text or raw_query or query or '').strip()
            try:
                scope_memory_answer = dict(self._mem0.answer_memory_query(session_id, answer_question))
            except Exception as exc:
                logger.exception('scope memory answer failed session=%s query=%s err=%s', session_id, answer_question, exc)
                scope_memory_answer = {'ok': False, 'response': 'N/A', 'error': str(exc), 'retrieval_debug': {}}
                state.setdefault('errors', []).append({'step': 'scope_memory_answer', 'error': str(exc)})
        memory_retrieved = {
            'long_term': long_term,
            'short_term': short_term,
            'memory_context': memory_context,
            'conflicts': conflicts,
            'summary': summary,
            'scope_memory_answer': scope_memory_answer,
        }
        state['memory_retrieved'] = memory_retrieved
        state['scope_memory_answer'] = scope_memory_answer
        state['memory_context'] = memory_context
        state['memory_conflicts'] = conflicts
        state['memory'] = self._flatten_memory_text(memory_retrieved)
        write_memory_retrieval_log(
            session_id,
            'memory_retriever',
            query,
            [item.get('memory_text') or item.get('content') or '' for item in memory_context],
            short_term,
        )
        logger.info(
            'memory retrieve done session=%s backend=%s long_term=%s summary=%s memory_retrieved=%s',
            session_id,
            self._memory_backend_mode,
            len(long_term),
            summary,
            json.dumps(memory_retrieved, ensure_ascii=False),
        )
        state['memory_rounds'] = int(state.get('memory_rounds') or 0) + 1
        state['memory_results'] = {
            'ok': True,
            'query': query,
            'items': memory_context,
            'summary': summary,
            'conflicts': conflicts,
        }
        self._append_react_trace(state, 'memory_retriever', query=query, result_count=len(long_term), status='ok')
        return state

    def _tool_router_node(self, state: ChatState) -> ChatState:
        """final ReACT 工具路由：只在决策中心要求 use_tool 后执行。"""
        text_for_risk = state.get('normalized_text') or state.get('user_text', '')
        high_risk_words = ['救命', '胸口剧痛', '胸口很痛', '胸口闷', '呼吸困难', '喘不过气', '喘不上气', '晕倒', '摔倒', '失去意识', '不想活了', '想自杀']
        sensor_risk = str((((state.get('sensor_risk_context') or {}).get('final_sensor_risk') or {}).get('risk_level')) or '').lower()
        units_high = sensor_risk in {'high', 'critical', 'emergency'} or any(
            str((item or {}).get('severity', '')).lower() in {'high', 'critical'} if isinstance(item, dict) else 'critical' in str(item).lower()
            for item in (state.get('units_alerts') or [])
        )
        text_high_risk = any(k in text_for_risk for k in high_risk_words) and not self._looks_like_low_intensity_health_consult(text_for_risk)
        if text_high_risk or units_high:
            decision = {
                'need_external_search': False,
                'tool_needed': 'none',
                'search_query': '',
                'reason': 'high_risk_priority_skip_tools',
                'append_time_context': False,
                'max_results': TAVILY_MAX_RESULTS,
                'intent': canonicalize_intent(state.get('intent', 'chat')),
            }
            state['high_risk_intervention'] = True
            state['risk_level'] = 'high'
        else:
            react_decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
            hint = str(react_decision.get('tool_hint') or self._build_tool_hint(text_for_risk, state))
            react_tool_query = str(react_decision.get('tool_query') or '').strip()
            tool_slots = state.get('slots', {}) if isinstance(state.get('slots'), dict) else {}
            default_weather_city = self._default_city
            if canonicalize_intent(state.get('intent', 'chat')) == 'weather_query':
                session_id = str(state.get('session_id') or 'default')
                slot_city = str(tool_slots.get('city') or tool_slots.get('location') or '').strip()
                if not slot_city:
                    default_weather_city = self._resolve_default_weather_city(session_id)
                elif not state.get('weather_city_source') and slot_city not in str(state.get('user_text') or ''):
                    residence_city = self._extract_city_from_recent_memory(session_id)
                    if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(slot_city):
                        state['weather_city_source'] = 'memory_residence'
            decision = build_search_decision(
                state.get('intent', 'chat'),
                tool_slots,
                state.get('user_text', ''),
                state.get('normalized_text', ''),
                default_city=default_weather_city,
            )
            weather_search_query = self._weather_query_from_state(state)
            if hint == 'action_executor':
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'action_executor',
                        'search_query': text_for_risk,
                        'reason': 'react_action_request',
                        'append_time_context': False,
                    }
                )
            elif hint == 'mcp_content':
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'mcp_content',
                        'search_query': weather_search_query or text_for_risk,
                        'reason': 'react_mcp_content_request',
                        'append_time_context': False,
                    }
                )
            elif hint == 'tavily_search':
                generic_react_query = react_tool_query in {
                    '',
                    '查询内容',
                    '查询新闻内容',
                    '搜索内容',
                    '搜索新闻',
                }
                preferred_query = weather_search_query or ('' if generic_react_query else react_tool_query) or str(decision.get('search_query') or text_for_risk).strip()
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'tavily_search',
                        'search_query': _expand_relative_search_dates(preferred_query),
                        'reason': 'react_tavily_request',
                        'append_time_context': True,
                    }
                )
            if weather_search_query and decision.get('tool_needed') in {'tavily_search', 'mcp_content', 'weather_lookup', 'content.weather.search'}:
                decision['search_query'] = weather_search_query
        state['tool_router_decision'] = decision
        state['need_external_search'] = bool(decision.get('need_external_search'))
        state['need_tool'] = bool(decision.get('need_external_search'))
        state['tool_needed'] = str(decision.get('tool_needed') or 'none')
        state['tool_type'] = 'tavily_search' if state['tool_needed'] == 'tavily_search' else ('mcp_content' if state['tool_needed'] in {'mcp_content', 'weather_lookup'} or state['tool_needed'].startswith('content.') else ('action_executor' if state['tool_needed'] == 'action_executor' else 'none'))
        state['tool_name'] = state['tool_needed']
        state['tool_query'] = str(decision.get('search_query') or '')
        state['external_search_failed'] = False
        self._append_react_trace(state, 'tool_router', tool_type=state.get('tool_type'), query=state.get('tool_query'), reason=decision.get('reason'))
        route = list(state.get('route') or [])
        if 'tool_router' not in route:
            insert_at = route.index('memory_retriever') + 1 if 'memory_retriever' in route else len(route)
            route.insert(insert_at, 'tool_router')
            state['route'] = route
        return state

    def _memory_writer_node(self, state: ChatState) -> ChatState:
        """显式长期记忆写入节点：只在最终回复生成后写入候选记忆，不再生成最终回复。"""
        session_id = state['session_id']
        user_text = state.get('user_text', '')
        short_memory = self._session_memory.setdefault(session_id, [])
        if 'memory_writer' not in list(state.get('route') or []):
            state['route'] = list(state.get('route') or []) + ['memory_writer']
        candidates = list(state.get('memory_candidates') or [])
        logger.info(
            'memory writer session=%s backend=%s user_text=%s memory_candidates=%s',
            session_id,
            self._memory_backend_mode,
            str(user_text or '')[:300],
            json.dumps(candidates, ensure_ascii=False),
        )
        assistant_text = state.get('response', '') or state.get('response_draft', '')
        if not assistant_text:
            assistant_text = '我在呢。'
            state['response'] = assistant_text
        if not (state.get('requires_clarification') or state.get('missing_slots')):
            state['clarification_question'] = ''
            state['need_clarification'] = False
            state['pending_clarification'] = {}
        should_write = bool(state.get('should_write_memory') or candidates or state.get('memory_candidate'))
        if state.get('intent') == 'memory_query':
            should_write = False
        try:
            if user_text and assistant_text and not state.get('memory_written'):
                memory_assistant_text = assistant_text
                if state.get('intent') == 'content_request' and _looks_like_story_request_text(user_text):
                    memory_assistant_text = '已按用户要求讲过一个故事；下次讲故事时需要重新创作，不要复述上一版。'
                self._append_short_memory(session_id, short_memory, user_text, memory_assistant_text)
                if should_write:
                    self._write_memory_maybe_async(
                        session_id,
                        user_text,
                        assistant_text,
                        context={
                            'intent': state.get('intent', ''),
                            'memory_candidate': bool(state.get('memory_candidate')),
                            'memory_candidates': candidates,
                            'created_from': 'original_user_text',
                        },
                    )
                state['memory_written'] = True
        except Exception as exc:
            logger.exception('memory writer failed session=%s err=%s', session_id, exc)
        try:
            self._update_working_context_after_turn(state)
        except Exception as exc:
            logger.exception('working context update failed session=%s err=%s', session_id, exc)
            state['working_context_after'] = self._working_context_snapshot(session_id)
        return state

    def _memory_cleanup_node(self, state: ChatState) -> ChatState:
        """Conservative automatic cleanup after memory_writer."""
        session_id = state.get('session_id', 'default')
        if 'memory_cleanup' not in list(state.get('route') or []):
            state['route'] = list(state.get('route') or []) + ['memory_cleanup']
        if not MEMORY_CLEANUP_ENABLED:
            state['memory_cleanup'] = self._memory_cleanup_disabled_result()
            return state
        state['memory_cleanup'] = self._cleanup_memory_maybe_async(session_id)
        return state

    def _mcp_content_node(self, state: ChatState) -> ChatState:
        """N: MCP内容服务：根据 action/intent 构建 Bocha 搜索请求，并把结果汇入 llm 决策中枢。"""
        request = self._build_mcp_content_request(state)
        state['mcp_request'] = request
        state['mcp_search_query'] = request.get('query', '')
        state['mcp_tool_name'] = request.get('tool_name', '')
        state['mcp_result'] = {}
        state['search_context'] = ''
        if not request.get('should_call'):
            state['mcp_context'] = ''
            logger.info(
                'mcp content skipped session=%s reason=%s intent=%s action_type=%s',
                state.get('session_id'),
                request.get('reason', ''),
                state.get('intent'),
                (state.get('action_plan') or {}).get('action_type'),
            )
            return state

        query = str(request.get('query') or '').strip()
        if request.get('tool_name') == 'mcp_content' and any(k in query for k in ('防诈骗', '反诈', '故事', '龙门阵', '笑话', '健康科普', '音乐')):
            result = {
                'ok': True,
                'provider': 'local_mcp_content',
                'query': query,
                'answer': _local_react_content_answer(query),
                'results': [{'title': '本地内容服务', 'url': '', 'content': _local_react_content_answer(query)}],
            }
        elif not MCP_CONTENT_SEARCH_ENABLED:
            result = {
                'ok': False,
                'provider': 'bocha',
                'query': query,
                'answer': '',
                'results': [],
                'error': 'MCP_CONTENT_SEARCH_ENABLED disabled',
            }
        elif canonicalize_intent(state.get('intent')) == 'weather_query':
            slots = state.get('slots', {}) or {}
            city = str(slots.get('city') or slots.get('location') or self._resolve_default_weather_city(str(state.get('session_id') or 'default')) or '').strip()
            if city and not state.get('weather_city_source') and city not in str(state.get('user_text') or ''):
                residence_city = self._extract_city_from_recent_memory(str(state.get('session_id') or 'default'))
                if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(city):
                    state['weather_city_source'] = 'memory_residence'
            raw_date = str(slots.get('date') or 'today')
            date_key = _weather_date_key(raw_date)
            result = None
            if _weather_date_is_local_cache_candidate(raw_date):
                result = self._weather_cache.lookup(city, date_key=date_key)
            result = result or tavily_search(
                query,
                state.get('session_id', ''),
                state.get('user_text', ''),
                max_results=1,
            )
        else:
            result = tavily_search(
                query,
                state.get('session_id', ''),
                state.get('user_text', ''),
                max_results=int(request.get('max_results') or TAVILY_MAX_RESULTS),
            )
        context = build_search_context_from_tavily(result)
        structured = {
            'ok': bool(result.get('ok') or result.get('results') or result.get('answer')),
            'provider': result.get('provider') or 'bocha',
            'tool_type': 'mcp_content',
            'tool_name': request.get('tool_name') or 'content.search',
            'query': query,
            'answer': str(result.get('answer') or ''),
            'results': _tavily_result_items(result, limit=int(request.get('max_results') or TAVILY_MAX_RESULTS)),
            'preview_text': _search_preview_text(result, limit=2),
            'error': result.get('error'),
            'http_status': result.get('http_status'),
            'elapsed_ms': result.get('elapsed_ms', 0),
            'cache': result.get('cache'),
            'request': request,
        }
        if canonicalize_intent(state.get('intent', 'chat')) == 'weather_query' and structured['ok'] and not self._weather_result_has_weather_semantics(structured):
            self._mark_weather_result_not_relevant(state, structured, query)
        state['mcp_result'] = structured
        state['tool_results'] = structured
        state['mcp_context'] = context
        state['search_context'] = context
        state['external_search_failed'] = not structured['ok']
        self._append_react_trace(
            state,
            'mcp_content',
            status='ok' if structured['ok'] else 'failed',
            tool_name=structured['tool_name'],
            query=query,
        )
        trace = list(state.get('react_trace') or [])
        trace.append({'step': 'tool_result_injection', 'status': 'ok' if structured['ok'] else 'failed', 'tool_type': state.get('tool_type', '')})
        state['react_trace'] = trace[-40:]
        logger.info(
            'mcp content bocha session=%s tool=%s query=%s ok=%s hits=%s error=%s',
            state.get('session_id'),
            structured['tool_name'],
            query[:300],
            structured['ok'],
            len(structured['results']),
            structured.get('error') or '',
        )
        return state

    def _build_mcp_content_request(self, state: ChatState) -> Dict[str, Any]:
        intent = canonicalize_intent(state.get('intent'))
        action_type = str((state.get('action_plan') or {}).get('action_type') or '')
        slots = state.get('slots', {}) or {}
        user_text = state.get('user_text', '')
        normalized = state.get('normalized_text') or user_text
        query = normalized
        tool_name = 'content.search'
        max_results = TAVILY_MAX_RESULTS
        tool_decision = state.get('tool_router_decision') if isinstance(state.get('tool_router_decision'), dict) else {}
        if tool_decision.get('need_external_search'):
            query = str(tool_decision.get('search_query') or normalized or user_text).strip()
            tool_name = str(tool_decision.get('tool_needed') or 'content.search')
            max_results = int(tool_decision.get('max_results') or TAVILY_MAX_RESULTS)
        raw_for_content = ' '.join(str(state.get(k) or '') for k in ('user_text', 'raw_text', 'raw_user_input', 'asr_text'))
        if any(k in raw_for_content for k in ('防诈骗', '反诈')):
            query = raw_for_content.strip() or user_text
            tool_name = 'mcp_content'

        if intent == 'weather_query':
            city = str(slots.get('city') or slots.get('location') or self._resolve_default_weather_city(str(state.get('session_id') or 'default')) or '').strip()
            date = str(slots.get('date') or '').strip()
            date_text = _weather_date_label(date)
            query = f"{city}{date_text}天气预报"
            tool_name = str(tool_decision.get('tool_needed') or 'content.weather.search')
        elif intent == 'content_request':
            content_type = str(slots.get('content_type') or '').strip()
            topic = str(slots.get('topic') or '').strip()
            mood = str(slots.get('mood') or '').strip()
            if content_type == 'news':
                query = f"{topic or normalized} 最新新闻"
                tool_name = 'content.news.search'
                max_results = max(3, TAVILY_MAX_RESULTS)
            elif content_type == 'story':
                query = f"{topic or mood or '适合老年人听'} 故事 素材"
                tool_name = 'content.story.search'
            elif content_type == 'music':
                query = f"{mood or topic or '舒缓'} 音乐 推荐"
                tool_name = 'content.music.search'
            elif content_type == 'joke':
                query = f"{topic or '适合老年人的'} 笑话"
                tool_name = 'content.joke.search'
            else:
                query = ' '.join(str(v) for v in [content_type, topic, mood] if v).strip() or normalized
        elif intent == 'health_consult' and not tool_decision.get('need_external_search'):
            symptom = str(slots.get('symptom') or '').strip()
            query = f"{symptom or normalized} 权威健康科普 注意事项"
            tool_name = 'content.health.search'
        if any(k in raw_for_content for k in ('防诈骗', '反诈')):
            query = raw_for_content.strip() or user_text
            tool_name = 'mcp_content'

        explicit_action = bool(state.get('should_execute_action') or state.get('is_action_request'))
        if intent == 'weather_query':
            explicit_action = True
        if intent == 'content_request' and not explicit_action and not tool_decision.get('need_external_search'):
            action_type = ''
        should_call = bool(
            tool_decision.get('need_external_search')
            or (action_type == 'mcp_content_service' and explicit_action)
            or (intent == 'weather_query')
        )
        reason = str(tool_decision.get('reason') or ('content_service_required' if should_call else 'not_content_search_turn'))
        return {
            'should_call': should_call,
            'reason': reason,
            'provider': 'bocha',
            'tool_name': tool_name,
            'query': query,
            'max_results': max_results,
            'intent': intent,
            'action_type': action_type,
            'slots': dict(slots),
            'need_external_search': bool(tool_decision.get('need_external_search')),
        }

    def _llm_decision_hub_node(self, state: ChatState) -> ChatState:
        """J: llm决策中枢 - 融合 memory, 情绪, Units, MCP, action_result 等 (重构自旧 respond)。"""
        # For now, delegate to old prepare + respond logic; will be fully split in next todo
        prep = self._respond_prepare_before_llm(state)
        _, info = prep
        write_final_prompt_trace(state=state, phase='llm_decision_hub', mode='llm', prompt=info['prompt'])
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(info['prompt'])
        llm_chunk = timing_chunk('respond.llm', t0)  # keep for timing compatibility
        return self._respond_finalize_after_llm(state, info, answer, llm_meta, llm_chunk)

    def _response_generator_node(self, state: ChatState) -> ChatState:
        """O: final ReACT 回复生成。

        只有在决策中心判定 respond 或高风险干预后才生成回复；不会在这里再
        触发记忆检索或 Bocha 搜索。
        """
        if not state.get('response_draft'):
            tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
            tavily_has_usable_evidence = self._tavily_result_has_usable_evidence(tool_results)
            skipped_reason = ''
            reminder_hint = ''
            if tool_results.get('action_type') == 'mcp_reminder':
                reminder_hint = str(tool_results.get('message_hint') or tool_results.get('result') or '').strip()
            if reminder_hint:
                state['response_draft'] = reminder_hint
                skipped_reason = 'reminder_fixed_response'
            if state.get('high_risk_intervention') or state.get('risk_level') == 'high':
                state['response_draft'] = (
                    state.get('response')
                    or '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心，情况紧急就拨打120。'
                )
                skipped_reason = 'high_risk_fixed_response'
            elif tool_results.get('ok') is False:
                state['response_draft'] = '我这边暂时没拿到可靠的最新信息，先不乱说。你可以稍后再问我一次，或者把问题说得更具体一点。'
                skipped_reason = 'tool_failure_fixed_response'
            elif (
                tool_results.get('tool_type') == 'tavily_search'
                and (tool_results.get('answerability') or {}).get('can_answer') is False
                and not tavily_has_usable_evidence
            ):
                missing = '、'.join(str(x) for x in ((tool_results.get('answerability') or {}).get('missing_facts') or []))
                state['response_draft'] = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
                skipped_reason = 'tavily_unanswerable_fixed_response'
            elif state.get('memory_results') and (state.get('memory_results') or {}).get('ok') is False:
                state['response_draft'] = '我这边暂时没法读取之前的记忆，所以不能乱猜你以前说过什么。你可以再告诉我一次，我会继续陪你聊。'
                skipped_reason = 'memory_failure_fixed_response'
            elif state.get('memory_results') and not (state.get('memory_results') or {}).get('items') and (
                state.get('intent') == 'memory_query'
                or self._should_retrieve_memory(state.get('normalized_text') or state.get('user_text') or '')
            ):
                state['response_draft'] = '我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。'
                skipped_reason = 'memory_empty_fixed_response'
            if skipped_reason:
                state['final_prompt_skip_reason'] = skipped_reason
        if not state.get('response_draft'):
            clock = format_clock_context()
            prompt = self._build_prompt(
                state,
                clock,
                state.get('search_context', '') or state.get('mcp_context', ''),
                state.get('user_text', ''),
                state.get('normalized_text') or state.get('user_text', ''),
            )
            if (state.get('tool_results') or {}).get('ok') is False:
                prompt += '\n外部工具失败或没有可靠结果，请诚实说明暂时无法获取最新信息，不要编造。'
            try:
                write_final_prompt_trace(state=state, phase='response_generator', mode='llm', prompt=prompt)
                t0 = time.perf_counter()
                answer, llm_meta = call_llm_with_retry(prompt)
                state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk('response_generator.llm', t0)
                if answer.startswith('LLM接口异常'):
                    raise RuntimeError(answer)
                if (
                    tool_results.get('tool_type') == 'tavily_search'
                    and tool_results.get('ok')
                    and any(k in answer for k in ('等会儿', '稍后帮你查', '暂时没查到', '没有查到'))
                    and (tool_results.get('answer') or tool_results.get('results'))
                    and not tavily_has_usable_evidence
                ):
                    missing = '、'.join(str(x) for x in ((tool_results.get('answerability') or {}).get('missing_facts') or []))
                    answer = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
                missing_for_guard = [
                    str(x)
                    for x in (
                        (tool_results.get('answerability') or {}).get('missing_facts')
                        or tool_results.get('missing_facts')
                        or []
                    )
                    if str(x or '').strip() and str(x or '').strip() != 'answer'
                ]
                if (
                    tool_results.get('tool_type') == 'tavily_search'
                    and tool_results.get('ok')
                    and (tool_results.get('answerability') or {}).get('can_answer') is False
                    and (missing_for_guard or not tavily_has_usable_evidence)
                    and not any(k in answer for k in ('不能确定', '不确定', '缺少', '证据不足', '没法确认'))
                ):
                    missing = '、'.join(missing_for_guard)
                    answer = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
                state['response_draft'] = answer
                state['decision_result'] = {
                    **dict(state.get('decision_result') or {}),
                    'llm_meta': llm_meta,
                    'response_draft': answer,
                }
            except Exception as exc:
                logger.warning('response_generator fallback session=%s err=%s', state.get('session_id'), exc)
                state.setdefault('errors', []).append({'step': 'response_generator', 'error': str(exc)})
                if (state.get('tool_results') or {}).get('ok') is False:
                    state['response_draft'] = '我这边暂时没拿到可靠的最新信息，先不乱说。你可以稍后再问我一次。'
                else:
                    state['response_draft'] = self._fallback_response_text(state)
        reminder_precheck = state.get('reminder_precheck') if isinstance(state.get('reminder_precheck'), dict) else {}
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if (
            reminder_precheck.get('should_speak')
            and reminder_precheck.get('message_hint')
            and tool_results.get('action_type') != 'mcp_reminder'
        ):
            prefix = str(reminder_precheck.get('message_hint') or '').strip()
            draft = str(state.get('response_draft') or '').strip()
            if prefix and draft and not draft.startswith(prefix):
                state['response_draft'] = f"{prefix} {draft}"
            elif prefix and not draft:
                state['response_draft'] = prefix
        state['response_draft'] = _ensure_assistant_output_style(
            state.get('response_draft', ''),
            state,
            str(state.get('user_text') or ''),
        )
        if state.get('response'):
            state['response'] = _ensure_assistant_output_style(
                state.get('response', ''),
                state,
                str(state.get('user_text') or ''),
            )
        if not state.get('response'):
            state['response'] = state.get('response_draft', '已收到您的请求。')
        state['response'] = _ensure_assistant_output_style(
            state.get('response', ''),
            state,
            str(state.get('user_text') or ''),
        )
        state['final_response'] = state.get('response', '')
        if state.get('final_prompt_skip_reason'):
            write_final_prompt_trace(
                state=state,
                phase='response_generator',
                mode='skipped',
                reason=str(state.get('final_prompt_skip_reason') or ''),
            )
        self._append_react_trace(state, 'response_generator', status='ok')
        return state

    @staticmethod
    def _response_generation_failed(state: ChatState) -> bool:
        for item in state.get('errors') or []:
            if not isinstance(item, Mapping):
                continue
            step = str(item.get('step') or '')
            if step.startswith('response_generator'):
                return True
        return False

    @staticmethod
    def _tavily_result_has_usable_evidence(tool_results: Mapping[str, Any]) -> bool:
        if not isinstance(tool_results, Mapping) or not tool_results.get('ok'):
            return False
        for key in ('fact_answer', 'answer', 'preview_text', 'summary'):
            if str(tool_results.get(key) or '').strip():
                return True
        for collection_key in ('results', 'evidence_items'):
            for item in tool_results.get(collection_key) or []:
                if not isinstance(item, Mapping):
                    continue
                if any(str(item.get(key) or '').strip() for key in ('content', 'snippet', 'title')):
                    return True
        return False

    @staticmethod
    def _weather_result_text(tool_results: Mapping[str, Any]) -> str:
        pieces: List[str] = []
        answerability = tool_results.get('answerability') if isinstance(tool_results.get('answerability'), Mapping) else {}
        for key in ('fact_answer', 'answer', 'preview_text', 'summary'):
            value = str(tool_results.get(key) or '').strip()
            if value:
                pieces.append(value)
        answerability_answer = str(answerability.get('answer') or '').strip()
        if answerability_answer:
            pieces.append(answerability_answer)
        for item in tool_results.get('results') or []:
            if not isinstance(item, Mapping):
                continue
            for key in ('content', 'snippet', 'title'):
                value = str(item.get(key) or '').strip()
                if value:
                    pieces.append(value)
        return '\n'.join(pieces)

    @staticmethod
    def _weather_result_has_weather_semantics(tool_results: Mapping[str, Any]) -> bool:
        text = ChatGraph._weather_result_text(tool_results)
        if not text:
            return False
        weather_pattern = (
            r'天气|气温|温度|最高|最低|℃|°C|°|降雨|降水|下雨|多云|晴|阴|'
            r'阵雨|小雨|中雨|大雨|雷阵雨|雨夹雪|小雪|中雪|大雪|湿度|风力|风向|'
            r'\d{1,2}\s*(?:到|-|~|至)\s*\d{1,2}\s*度|\d{1,2}\s*℃|'
            r'weather|temperature|rain|wind'
        )
        return bool(re.search(weather_pattern, text, flags=re.IGNORECASE))

    @staticmethod
    def _best_weather_tool_answer(tool_results: Mapping[str, Any]) -> str:
        candidates: List[str] = []
        for key in ('fact_answer', 'answer', 'preview_text', 'summary'):
            value = str(tool_results.get(key) or '').strip()
            if value:
                candidates.append(value)
        for item in tool_results.get('results') or []:
            if not isinstance(item, Mapping):
                continue
            for key in ('content', 'snippet', 'title'):
                value = str(item.get(key) or '').strip()
                if value:
                    candidates.append(value)
        for value in candidates:
            if not ChatGraph._weather_result_has_weather_semantics({'answer': value}):
                continue
            compact = re.sub(r'\s+', ' ', value).strip()
            if not compact:
                continue
            sentence = re.match(r'^(.{1,180}?[。！？.!?])', compact)
            if sentence:
                return sentence.group(1).strip()
            return compact[:180].strip()
        return ''

    def _mark_weather_result_not_relevant(self, state: ChatState, structured: Dict[str, Any], query: str) -> None:
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        city = str(slots.get('city') or slots.get('location') or '').strip()
        date = str(slots.get('date') or '').strip()
        answerability = dict(structured.get('answerability') or {})
        missing = list(answerability.get('missing_facts') or structured.get('missing_facts') or [])
        if 'weather_result' not in missing:
            missing.append('weather_result')
        answerability.update(
            {
                'can_answer': False,
                'answer': '',
                'missing_facts': missing,
                'stopped_by': 'weather_result_not_relevant',
            }
        )
        structured['ok'] = False
        structured['error'] = 'weather_result_not_relevant'
        structured['answerability'] = answerability
        structured['missing_facts'] = missing
        logger.info(
            'weather result not relevant query=%s city=%s date=%s provider=%s reason=weather_result_not_relevant',
            str(query or '')[:300],
            city,
            date,
            structured.get('provider') or '',
        )

    @staticmethod
    def _weather_fallback_response_text(state: ChatState, slots: Mapping[str, Any], tool_results: Mapping[str, Any]) -> str:
        city = str(slots.get('city') or slots.get('location') or '').strip()
        llm_failed = ChatGraph._response_generation_failed(state)
        if not city:
            return '你想查询哪个城市的天气？'
        if tool_results.get('error') == 'weather_result_not_relevant':
            return f'我这次没有拿到可靠的{city}天气结果，刚才查偏了。'
        if tool_results.get('ok') is False:
            if llm_failed:
                return '天气查询和回复生成都失败了，请稍后再试。'
            return f'我这次没有拿到可靠的{city}天气结果，刚才查偏了。'
        if tool_results.get('ok') is True:
            if ChatGraph._weather_result_has_weather_semantics(tool_results):
                answer = ChatGraph._best_weather_tool_answer(tool_results)
                if answer:
                    return answer
            return f'我这次没有拿到可靠的{city}天气结果，刚才查偏了。'
        if llm_failed:
            return f'我这次没有拿到可靠的{city}天气结果，刚才查偏了。'
        return f'我这次没有拿到可靠的{city}天气结果，刚才查偏了。'

    @staticmethod
    def _fallback_response_text(state: ChatState) -> str:
        intent = canonicalize_intent(state.get('intent', 'chat'))
        slots = state.get('slots') if isinstance(state.get('slots'), dict) else {}
        if state.get('high_risk_intervention') or state.get('risk_level') == 'high':
            return '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心，情况紧急就拨打120。'
        if state.get('missing_slots') or state.get('need_clarification'):
            question = str(state.get('clarification_question') or '').strip()
            if question:
                return question
            if intent == 'weather_query':
                return '你想查询哪个城市的天气？'
            if intent == 'reminder_create':
                return '你希望我什么时候提醒你？'
            if intent == 'content_request':
                return '你想听故事、新闻、音乐，还是其他内容？'
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if intent == 'weather_query':
            return ChatGraph._weather_fallback_response_text(state, slots, tool_results)
        if tool_results.get('ok') is False:
            data = tool_results.get('data') if isinstance(tool_results.get('data'), dict) else {}
            if (tool_results.get('action_type') == 'mcp_reminder' or data.get('action_type') == 'mcp_reminder') and (
                tool_results.get('message_hint') or data.get('message_hint')
            ):
                return str(tool_results.get('message_hint') or data.get('message_hint') or '')
            return '我这边暂时没拿到可靠结果，先不乱说。你可以稍后再问一次，或者把问题说得更具体一点。'
        if state.get('memory_results') and not (state.get('memory_results') or {}).get('items'):
            return '我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。'
        return '你刚才说的我收到了，我们可以接着聊这个。'

    def _send_high_risk_notification(self, state: ChatState, reason: str = '') -> Dict[str, Any]:
        existing = state.get('notification_result') or {}
        if isinstance(existing, dict) and existing.get('message_id'):
            return existing
        message = reason or '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。'
        result = send_message(
            channel='send_message',
            target='family_and_care_center',
            message=message,
            metadata={
                'session_id': state.get('session_id', ''),
                'user_text_summary': redact_text(state.get('user_text', ''), max_chars=120),
                'intent': state.get('intent', ''),
                'risk_level': state.get('risk_level', 'low'),
                'units_alerts': redact_payload(state.get('units_alerts', [])),
                'notify_targets': (state.get('action_plan') or {}).get('notify_targets', ['家属', '护理中心']),
                'ack': {'reserved': True},
                'confirm': {'reserved': True},
                'escalation': {'reserved': True},
            },
        ).to_dict()
        resource = register_inline_resource(
            owner_user_id=str(state.get('session_id') or ''),
            session_id=str(state.get('session_id') or ''),
            resource_type='high_risk_notification_record',
            payload=result,
            metadata={'intent': state.get('intent', ''), 'risk_level': state.get('risk_level', 'low')},
        )
        task = create_task_record(
            user_id=str(state.get('session_id') or ''),
            session_id=str(state.get('session_id') or ''),
            task_type='notification',
            status='success' if bool(result.get('ok')) else 'failed',
            error_message=str(result.get('error') or ''),
            output_resource_id=str(resource.get('resource_id') or ''),
            metadata={'notification_result': result},
        )
        result['task_id'] = str(task.get('task_id') or '')
        result['output_resource_id'] = str(resource.get('resource_id') or '')
        result['output_url'] = resource_access_url(str(resource.get('resource_id') or ''))
        state['notification_result'] = result
        state['high_risk_notification'] = result
        return result

    def _high_risk_node(self, state: ChatState) -> ChatState:
        """M: 高风险干预 (通知家属/护理中心)。"""
        state['high_risk_intervention'] = True
        state['high_risk_triggered'] = True
        state['risk_level'] = 'high'
        action_result = state.get('action_result', '')
        if isinstance(action_result, dict):
            intervention_text = str(action_result.get('text') or '')
        else:
            intervention_text = str(action_result or '')
        notification_result = self._send_high_risk_notification(state, intervention_text)
        if isinstance(action_result, dict):
            action_result['notification_result'] = notification_result
            state['action_result'] = action_result
        else:
            state['action_result'] = {
                'text': intervention_text or '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。',
                'notification_result': notification_result,
            }
        if state.get('response'):
            state['response'] += '\n\n【系统高风险干预】已通知护理中心，请保持冷静。'
        else:
            state['response'] = (
                intervention_text
                or '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心；情况紧急就拨打120。'
            )
        self._append_react_trace(state, 'high_risk_intervention', status='ok', notification=notification_result)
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

    def _resolve_default_weather_city(self, session_id: str) -> str:
        return self._extract_city_from_recent_memory(session_id) or self._default_city

    def _extract_city_from_recent_memory(self, session_id: str) -> str:
        try:
            if hasattr(self._mem0, 'search_memory'):
                memories = self._normalize_memory_hits(self._mem0.search_memory('我住在 用户现在住在 所在地', limit=12, user_id=session_id))
            elif hasattr(self._mem0, 'retrieve_memory'):
                memories = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, '我住在 用户现在住在 所在地', top_k=12))
            else:
                memories = []
        except Exception as exc:
            logger.warning('city memory lookup failed session=%s err=%s', session_id, exc)
            memories = []
        write_memory_retrieval_log(
            session_id,
            'city_slot_hint',
            '我住在 用户现在住在 所在地',
            [item.get('content', '') for item in memories],
        )
        for item in memories:
            line = str(item.get('content') or '')
            city = _extract_residence_city_from_text(line)
            if city:
                return city

        # 回退：扫描近期用户原文（由本地/官方后端各自提供）。
        recent_texts = []
        try:
            if hasattr(self._mem0, 'get_recent_user_texts'):
                recent_texts = list(self._mem0.get_recent_user_texts(session_id, limit=16))
        except Exception as exc:
            logger.warning('recent text lookup for city failed session=%s err=%s', session_id, exc)
        for user_text in reversed(recent_texts):
            city = _extract_residence_city_from_text(user_text)
            if city:
                return city
        return ''

    def _units_node(self, state: ChatState) -> ChatState:
        """UniTS 异常检测节点：只输出后台传感器风险上下文，交给 LLM 决策中枢融合。"""
        units = state.get('units', {}) or {}
        try:
            detected = self._units_detector.detect(units, session_id=str(state.get('session_id') or 'default'))
        except TypeError:
            detected = self._units_detector.detect(units)
        state['units_alerts'] = detected.get('alerts', [])
        state['units_result'] = detected.get('units_result') or detected
        state['units_model'] = detected.get('model', {})
        state['sensor_risk_context'] = detected.get('sensor_risk_context') or {
            'final_sensor_risk': {
                'risk_level': detected.get('risk_level', 'normal'),
                'confidence': 0.0,
                'summary': '未接入结构化传感器风险上下文。',
            },
            'rule_detection': {'triggered': bool(detected.get('alerts')), 'reasons': detected.get('alerts', []), 'risk_level': detected.get('risk_level', 'normal')},
            'units_detection': detected.get('units_result') or {},
        }
        return state

    def _respond_prepare_before_llm(
        self, state: ChatState
    ) -> tuple[str, List[Dict[str, Any]]] | tuple[str, Dict[str, Any]]:
        """返回 ('llm', info)；state 已写入 memory，尚未写 response。"""
        session_id = state['session_id']
        short_memory = self._session_memory.setdefault(session_id, [])

        user_text = state['user_text']
        intent = state.get('intent', 'chat')
        slots = state.get('slots', {})
        effective_user_text = user_text
        if intent == 'weather_query' and slots.get('city') and not any(k in user_text for k in ['天气', '气温', '温度']):
            effective_user_text = f"{slots.get('city')}今天天气怎么样"

        timing_parts: List[Dict[str, Any]] = []

        if bool(state.get('need_memory')) or not (isinstance(state.get('memory_retrieved'), dict) and state.get('memory_retrieved', {}).get('skipped')):
            t_par = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut_mem = pool.submit(
                    self._compose_memory_window,
                    session_id,
                    effective_user_text,
                    short_memory,
                    trace_phase='respond_parallel',
                )
                mem_win = fut_mem.result()
            timing_parts.extend(timing_chunk('respond.parallel_prefetch', t_par))
            state['memory'] = mem_win
        else:
            state['memory'] = []

        existing_mcp_context = str(state.get('mcp_context') or '').strip()
        existing_mcp_result = state.get('mcp_result') if isinstance(state.get('mcp_result'), dict) else {}
        tool_decision = state.get('tool_router_decision') if isinstance(state.get('tool_router_decision'), dict) else {}
        search_attempted = bool(tool_decision.get('need_external_search')) and not existing_mcp_context
        search_context = existing_mcp_context
        tavily_data: Dict[str, Any] = dict(existing_mcp_result or {})

        clock = format_clock_context()
        if search_attempted:
            t0 = time.perf_counter()
            tavily_query = str(tool_decision.get('search_query') or effective_user_text).strip() or effective_user_text
            if tool_decision.get('append_time_context'):
                tavily_query = f"{tavily_query}\n（时间上下文：{clock}）"
            tavily_data = tavily_search(tavily_query, session_id=session_id, user_text=effective_user_text)
            search_context = build_search_context_from_tavily(tavily_data)
            if not search_context:
                err = tavily_data.get('error') or 'no snippets'
                search_context = f'联网检索(Bocha)未得到有效摘要或结果。原因: {err}'
                state['external_search_failed'] = True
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
            'tool_router_decision': dict(tool_decision),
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
        answer = _ensure_assistant_output_style(answer, state, user_text)
        state['response'] = answer
        state['decision_result'] = {
            'response_draft': answer,
            'intent': state.get('intent', ''),
            'slots': state.get('slots', {}),
            'normalized_text': state.get('normalized_text', ''),
            'is_complete': not bool(state.get('missing_slots')),
            'need_memory': bool(state.get('need_memory')),
            'memory_query': state.get('memory_query', ''),
            'need_tool': bool(state.get('need_tool') or state.get('need_external_search')),
            'tool_hint': state.get('tool_needed', 'none'),
            'risk_level': state.get('risk_level', 'low'),
            'next_action': 'high_risk' if state.get('high_risk_intervention') or state.get('risk_level') == 'high' else 'respond',
            'response_plan': '结合用户问题、情绪、UniTS、记忆结果和工具结果生成最终回复。',
            'tool_router_decision': info.get('tool_router_decision', {}),
            'search_attempted': search_attempted,
            'search_context_available': bool(search_context.strip()),
            'external_search_failed': bool(state.get('external_search_failed', False)),
            'search_preview_text': _search_preview_text(tavily_data, limit=2),
        }
        trace = list(state.get('react_trace') or [])
        trace.append({'step': 'llm_decision', 'need_memory': bool(state.get('need_memory')), 'need_tool': bool(state.get('need_tool') or state.get('need_external_search')), 'risk_level': state.get('risk_level', 'low')})
        if search_context:
            trace.append({'step': 'tool_result_injection', 'status': 'ok' if not state.get('external_search_failed') else 'failed'})
        trace.append({'step': 'response_generator', 'status': 'ok'})
        state['react_trace'] = trace[-40:]
        logger.info(
            'chat done session=%s emotion=%s search_attempted=%s bocha_hits=%s',
            session_id,
            state['emotion'],
            search_attempted,
            len(tavily_data.get('results') or []),
        )
        return {**_strip_node_timings(dict(state)), 'node_timings': timing_parts}

    def _respond_node(self, state: ChatState) -> ChatState:
        """可选 Bocha、组装 prompt、调用 LLM、写检索审计日志、更新 memory 与 response。"""
        prep = self._respond_prepare_before_llm(state)
        if prep[0] == 'memory':
            return {**_strip_node_timings(dict(state)), 'node_timings': prep[1]}
        _, info = prep
        write_final_prompt_trace(state=state, phase='respond_node', mode='llm', prompt=info['prompt'])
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
        long_memory = self._flatten_memory_text(self._mem0.retrieve_memory(session_id, query_text, top_k=self._memory_top_k))
        recent_memory = short_memory[-4:]
        if _looks_like_story_request_text(query_text):
            recent_memory = [item for item in recent_memory if not _looks_like_generated_story_memory_line(item)]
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
        memory_payload = state.get('memory_retrieved') or state.get('memory', [])
        if isinstance(memory_payload, dict):
            memory_bits: List[str] = []
            context_rows = memory_payload.get('memory_context') or memory_payload.get('long_term', []) or []
            for item in context_rows:
                if isinstance(item, dict):
                    content = str(item.get('memory_text') or item.get('content') or item.get('text') or '').strip()
                    if content:
                        marker = " 冲突待确认" if item.get('conflict') or (item.get('metadata') or {}).get('conflict') else ""
                        memory_bits.append(f"[{item.get('type') or item.get('memory_type') or 'other'} score={item.get('score', 0)}{marker}] {content}")
            for item in memory_payload.get('short_term', []) or []:
                text = str(item).strip()
                if text:
                    memory_bits.append(text)
            summary = str(memory_payload.get('summary') or '').strip()
            if summary:
                memory_bits.append(f"摘要: {summary}")
        else:
            memory_bits = self._flatten_memory_text(memory_payload)
        scope_answer = state.get('scope_memory_answer') if isinstance(state.get('scope_memory_answer'), dict) else {}
        if not scope_answer and isinstance(memory_payload, dict):
            nested_scope_answer = memory_payload.get('scope_memory_answer')
            if isinstance(nested_scope_answer, dict):
                scope_answer = nested_scope_answer
        scope_answer_text = str(scope_answer.get('response') or '').strip()
        if scope_answer_text and scope_answer_text.upper() != 'N/A':
            memory_bits.append(f"ScopeMem回答参考: {_to_simplified_chinese(scope_answer_text)}")
        memory_str = ' | '.join(memory_bits[:6]) if memory_bits else '无'
        logger.info(
            'response generator read memory_retrieved session=%s memory_str=%s',
            state.get('session_id'),
            memory_str,
        )
        context_bits: List[str] = []
        base_context = str(state.get('mcp_context') or search_context or state.get('search_context') or '').strip()
        if base_context:
            context_bits.append(base_context)
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        fact_answer = str(tool_results.get('fact_answer') or '').strip()
        if fact_answer:
            context_bits.append(f"联网答案参考: {_to_simplified_chinese(fact_answer)}")
        if tool_results.get('tool_type') == 'mcp_content':
            data = tool_results.get('data') if isinstance(tool_results.get('data'), dict) else {}
            mcp_answer = str(tool_results.get('answer') or data.get('answer') or '').strip()
            if mcp_answer:
                context_bits.append(f"MCP内容答案参考: {_to_simplified_chinese(mcp_answer)}")
        mcp_str = '\n'.join(context_bits) if context_bits else '无'
        persona_block = _persona_prompt_block(state.get('persona') or {})
        tool_router = state.get('tool_router_decision') or {}
        tool_router_str = json.dumps(tool_router, ensure_ascii=False)
        if len(tool_router_str) > 800:
            tool_router_str = tool_router_str[:800] + '...'
        sensor_risk_context = state.get('sensor_risk_context') or {}
        sensor_risk_str = json.dumps(sensor_risk_context, ensure_ascii=False)
        if len(sensor_risk_str) > 1200:
            sensor_risk_str = sensor_risk_str[:1200] + '...'
        length_instruction = get_response_length_instruction(
            str(state.get('intent', 'chat')),
            state.get('slots', {}) if isinstance(state.get('slots'), dict) else {},
            effective_user_text or user_text,
        )
        decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
        relevant_memory = bool(memory_bits)
        relevant_tool = bool(context_bits or tool_results or state.get('action_result'))
        high_risk = bool(state.get('high_risk_intervention') or str(state.get('risk_level') or '').lower() in {'high', 'critical', 'emergency'})
        plain_dialogue = (
            decision.get('next_action') == 'respond'
            and not relevant_memory
            and not relevant_tool
            and not high_risk
            and not state.get('need_memory')
            and not state.get('need_tool')
            and not state.get('need_external_search')
        )
        if plain_dialogue:
            response_style = str(state.get('response_style') or decision.get('response_style') or style).strip()
            working_context = self._working_context_snapshot(str(state.get('session_id') or 'default'))
            working_context_str = json.dumps(working_context, ensure_ascii=False)
            if len(working_context_str) > 1000:
                working_context_str = working_context_str[:1000] + '...'
            return (
                f"当前系统时间：{clock}\n"
                '你是一个面向老年用户的耐心、共情助手（四川方言用户）。\n'
                '这是普通自然对话回合，不要解释系统流程，不要说“已收到”，不要机械追问“为了更准确”。\n'
                '先接住用户这句话，像家属陪伴一样自然回应；可以轻轻反问，但不要每轮强行提问。\n'
                '硬性输出规范：最终回复必须使用中文简体，不能输出英文句子、英文总结或英文翻译。\n'
                '口吻规范：自然、亲切、简短；可有轻微四川口语，但不要模板化。\n'
                f'{persona_block}'
                f"最近对话上下文: {working_context_str}\n"
                f"方言归一化后文本: {normalized}\n"
                f"用户情绪(内部参考，不要直接说出): {emo}\n"
                f"回复风格: {response_style or style}\n"
                f"用户原始输入: {user_text}\n"
                f"{length_instruction}\n"
                '请直接回复用户，不要输出标签。'
            )
        return (
            f"当前系统时间：{clock}\n"
            '你是一个面向老年用户的耐心、共情助手（四川方言用户）。\n'
            '请给出简洁、温和、可执行的建议，优先使用 normalized_text 和检索/MCP 结果。\n'
            '硬性输出规范：最终回复必须使用中文简体，不能输出英文句子、英文总结或英文翻译；即使检索资料、标题或摘要是英文/繁体，也要用简体中文转述。\n'
            '口吻规范：优先使用自然、轻微的四川口语，像跟老人摆龙门阵一样亲切；可用“要得”“莫慌”“我给您记到”等表达，但不要影响事实准确性。\n'
            f'{persona_block}'
            '融合所有上游：memory_retriever、情绪识别、Units异常、action_result、MCP内容服务。\n'
            '若有高风险，优先干预文案。\n'
            f"方言归一化后文本 (C): {normalized}\n"
            f"用户情绪(内部参考，不要直接说出): {emo}\n"
            f"回复风格与情感支持: {style}\n"
            f"当前意图: {state.get('intent', 'chat')}\n"
            f"已提取槽位: {json.dumps(state.get('slots', {}), ensure_ascii=False)}\n"
            f"UniTS传感器风险上下文(I，仅供内部决策，不要逐字段复述): {sensor_risk_str or '无'}\n"
            f"记忆检索 (E): {memory_str or '无'}\n"
            f"工具路由决策: {tool_router_str}\n"
            f"MCP/检索参考 (N): {mcp_str}\n"
            f"Action result (L): {state.get('action_result', '无')}\n"
            f"用户原始输入: {user_text}\n"
            f"系统补全任务: {effective_user_text}\n"
            f"{length_instruction}\n"
            '记忆使用规则：只能使用记忆检索中明确存在的信息；记忆为空时自然说明目前还没记住这方面信息；'
            '若记忆标记冲突，需请用户确认，不要输出互相矛盾的结论；健康状态记忆只用于关怀提醒，不能作医疗诊断。\n'
            '检索使用规则：如果 MCP/检索参考里有事实信息，优先依据检索结果回答；'
            '如果工具路由判断本轮需要联网，但检索结果为空、报错或不可靠，必须诚实说明这次没有查到可靠结果，不要编造。\n'
            '健康问题即使参考了检索内容，也不要给确定诊断；要说明常见可能性、风险提示，并建议症状持续、加重或出现胸痛/呼吸困难等情况时及时就医。\n'
            '请直接回复用户；体现关心；如果高风险，在回复中包含干预说明。不要输出标签。'
        )

    def _action_node(self, state: ChatState) -> ChatState:
        """动作执行节点：普通动作 / 高风险干预。"""
        plan = self._action_executor.execute(state)
        state['action_plan'] = plan
        state['action_result'] = plan.get('result', '')
        if plan.get('action_type') == 'mcp_reminder':
            structured = dict(plan)
            structured.setdefault('tool_type', 'mcp_reminder')
            structured.setdefault('tool_name', 'MCP Reminder Tool')
            structured.setdefault('summary', structured.get('message_hint') or structured.get('result') or '')
            state['tool_results'] = structured
            state['mcp_result'] = structured
            state['mcp_context'] = str(structured.get('message_hint') or '')

        if plan.get('action_type') == 'high_risk_intervention':
            state['high_risk_intervention'] = True
            notification_result = self._send_high_risk_notification(state, plan.get('result', ''))
            plan['notification_result'] = notification_result
            state['action_plan'] = plan
            state['action_result'] = {
                'text': plan.get('result', ''),
                'notification_result': notification_result,
            }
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

    def _init_run_state(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]],
        persona: Optional[Dict[str, Any]] = None,
        turn_context: Optional[Dict[str, Any]] = None,
    ) -> ChatState:
        ctx = dict(turn_context or self.begin_turn_context(session_id))
        session_id = str(ctx.get('session_id') or session_id or 'default')
        reminder_precheck = self._run_reminder_prechecks(session_id)
        persona_data = dict(persona or {})
        working_context_before = self._working_context_snapshot(session_id)
        return {
            'session_id': session_id,
            'turn_id': int(ctx.get('turn_id') or 0),
            'stream_id': str(ctx.get('stream_id') or ''),
            'client_turn_id': ctx.get('client_turn_id'),
            'input_stream_id': str(ctx.get('input_stream_id') or ''),
            'device_sn': str(ctx.get('device_sn') or ''),
            'digital_human_transport': str(ctx.get('digital_human_transport') or ''),
            'digital_human_stream_mode': 'ws_av_clocked' if str(ctx.get('digital_human_transport') or '').strip().lower() == 'ws_av_clocked' else '',
            'user_text': user_text,
            'raw_user_input': user_text,
            'asr_text': user_text,
            'raw_text': user_text,
            'normalized_text': user_text,
            'flow_version': 'final_react',
            'final_react_enabled': True,
            'graph_source': 'cognitive_module.main.ChatGraph',
            'emotion_preset': '',
            'emotion': 'neutral',
            'intent': 'chat',
            'slots': {},
            'missing_slots': [],
            'weather_city_source': '',
            'need_clarification': False,
            'clarification_question': '',
            'pending_clarification': {},
            'clarification_debug': {},
            'clarification_resolved': False,
            'clarification_cancelled': False,
            'clarification_switched_intent': False,
            'terminal_response': '',
            'utterance_type': 'unknown',
            'should_write_memory': False,
            'should_execute_action': False,
            'intent_strength': 'soft',
            'is_action_request': False,
            'memory_candidate': False,
            'memory_written': False,
            'requires_clarification': False,
            'memory_candidates': [],
            'pending_before': {},
            'working_context_before': working_context_before,
            'working_context_after': {},
            'intent_dialog_context': [],
            'llm_prompt_summary': '',
            'llm_raw_output': '',
            'persona': persona_data,
            'persona_source': str(persona_data.get('persona_source') or ''),
            'intent_result_before_validation': {},
            'intent_result_after_validation': {},
            'schema_validation': {},
            'route': [],
            'next_node': 'memory_retriever',
            'units': units or {},
            'units_result': {},
            'units_alerts': [],
            'units_model': {},
            'sensor_risk_context': {},
            'risk_level': 'low',
            'risk_reason': '',
            'action_plan': {},
            'action_result': '',
            'notification_result': {},
            'high_risk_notification': {},
            'memory_retrieved': {},
            'scope_memory_answer': {},
            'memory_results': {},
            'need_memory': False,
            'memory_query': '',
            'memory_rounds': 0,
            'memory_context': [],
            'memory_conflicts': [],
            'memory_cleanup': {},
            'tool_router_decision': {},
            'need_external_search': False,
            'need_tool': False,
            'tool_type': 'none',
            'tool_name': '',
            'tool_query': '',
            'tool_results': {},
            'tool_rounds': 0,
            'research_trace': [],
            'evidence_items': [],
            'resolved_facts': {},
            'missing_facts': [],
            'answerability': {},
            'tool_needed': 'none',
            'external_search_failed': False,
            'mcp_context': '',
            'mcp_request': {},
            'mcp_result': {},
            'reminder_precheck': reminder_precheck,
            'mcp_search_query': '',
            'mcp_tool_name': '',
            'high_risk_intervention': False,
            'response_draft': '',
            'final_response': '',
            'memory': [],
            'search_context': '',
            'response': '',
            'response_plan': '',
            'react_trace': [],
            'errors': [],
            'digital_human': {},
            'digital_human_video_url': '',
            'digital_human_avatar_id': '',
            'digital_human_avatar_provider': 'default',
            'digital_human_persona_avatar': {},
            'tts_text': '',
            'tts_mode': 'preset',
            'tts_voice_clone': {},
            'tts_persona_voice': {},
            'tts_voice_id': '',
            'tts_voice_provider': 'default',
            'tts_segments': [],
            'tts_audio_url': '',
            'tts_audio_urls': [],
            'tts_stream_metrics': {},
            'stream_metrics': {},
            'voice_output': '',
            'node_timings': [],
        }

    def _stream_response_payload(
        self, session_id: str, user_text: str, state: ChatState, pipeline_wall_ms: float
    ) -> dict:
        """与 run() 返回字段对齐（供流式 done 事件）；node_timings 由 _stream_emit_done 覆盖。"""
        digital_human = state.get('digital_human', {})
        response_text = _ensure_assistant_output_style(state.get('response', ''), state, user_text)
        final_response = _ensure_assistant_output_style(state.get('final_response') or state.get('response', ''), state, user_text)
        prompt_text = str(state.get('llm_prompt_summary') or state.get('prompt') or user_text or '')
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': response_text,
            'final_response': final_response,
            'model_name': _conversation_model_name(state),
            'prompt_tokens': _estimate_text_tokens(prompt_text),
            'completion_tokens': _estimate_text_tokens(final_response or response_text),
            'latency_ms': int(round(float(pipeline_wall_ms or 0.0))),
            'token_usage_source': 'estimated',
            'persona': state.get('persona', {}),
            'persona_source': state.get('persona_source', ''),
            'flow_version': state.get('flow_version', 'final_react'),
            'graph_version': state.get('flow_version', 'final_react'),
            'final_react_enabled': bool(state.get('final_react_enabled', True)),
            'graph_source': state.get('graph_source', 'cognitive_module.main.ChatGraph'),
            'decision_result': state.get('decision_result', {}),
            'tts_audio_url': state.get('tts_audio_url', ''),
            'tts_audio_urls': state.get('tts_audio_urls', []),
            'tts_text': state.get('tts_text', ''),
            'tts_task_id': state.get('tts_task_id', ''),
            'tts_mode': state.get('tts_mode', 'preset'),
            'tts_voice_id': state.get('tts_voice_id', ''),
            'tts_voice_provider': state.get('tts_voice_provider', 'default'),
            'tts_persona_voice': state.get('tts_persona_voice', {}),
            'tts_segments': state.get('tts_segments', []),
            'tts_stream_metrics': state.get('tts_stream_metrics', {}),
            'stream_metrics': state.get('stream_metrics', {}),
            'voice_output': state.get('voice_output', ''),
            'digital_human': digital_human,
            'digital_human_video_url': state.get('digital_human_video_url', ''),
            'digital_human_avatar_id': state.get('digital_human_avatar_id', '') or str((digital_human or {}).get('avatar_id') or ''),
            'digital_human_avatar_provider': state.get('digital_human_avatar_provider', 'default') if state.get('digital_human_avatar_id') else str((digital_human or {}).get('avatar_provider') or 'default'),
            'digital_human_persona_avatar': state.get('digital_human_persona_avatar', {}) or {
                'avatar_id': str((digital_human or {}).get('avatar_id_requested') or ''),
                'avatar_provider': str((digital_human or {}).get('avatar_provider_requested') or 'default'),
            },
            'risk_level': state.get('risk_level', 'low'),
            'emotion': state.get('emotion', 'neutral'),
            'intent': state.get('intent', 'chat'),
            'slots': state.get('slots', {}),
            'missing_slots': state.get('missing_slots', []),
            'weather_city_source': state.get('weather_city_source', ''),
            'units_result': state.get('units_result', {}),
            'units_alerts': state.get('units_alerts', []),
            'units_model': state.get('units_model', {}),
            'sensor_risk_context': state.get('sensor_risk_context', {}),
            'action_result': state.get('action_result', ''),
            'action_plan': state.get('action_plan', {}),
            'notification_result': state.get('notification_result', {}),
            'high_risk_notification': state.get('high_risk_notification', {}),
            'mcp_context': state.get('mcp_context', ''),
            'tool_router_decision': state.get('tool_router_decision', {}),
            'need_external_search': state.get('need_external_search', False),
            'need_tool': state.get('need_tool', False),
            'tool_type': state.get('tool_type', 'none'),
            'tool_name': state.get('tool_name', ''),
            'tool_query': state.get('tool_query', ''),
            'tool_used': bool(int(state.get('tool_rounds') or 0) > 0 or state.get('mcp_result') or state.get('tool_results')),
            'tool_rounds': int(state.get('tool_rounds') or 0),
            'tool_result_summary': str((state.get('mcp_result') or {}).get('preview_text') or (state.get('mcp_result') or {}).get('answer') or ''),
            'research_trace': state.get('research_trace', []),
            'evidence_items': state.get('evidence_items', []),
            'resolved_facts': state.get('resolved_facts', {}),
            'missing_facts': state.get('missing_facts', []),
            'answerability': state.get('answerability', {}),
            'search_used': state.get('tool_type') == 'tavily_search' or state.get('tool_needed') == 'tavily_search',
            'tool_needed': state.get('tool_needed', 'none'),
            'external_search_failed': state.get('external_search_failed', False),
            'mcp_request': state.get('mcp_request', {}),
            'mcp_result': state.get('mcp_result', {}),
            'reminder_precheck': state.get('reminder_precheck', {}),
            'reminders': (state.get('tool_results') or {}).get('reminders', []) if isinstance(state.get('tool_results'), dict) else [],
            'mcp_search_query': state.get('mcp_search_query', ''),
            'mcp_tool_name': state.get('mcp_tool_name', ''),
            'search_preview_text': str(((state.get('decision_result') or {}).get('search_preview_text') or '')),
            'memory_retrieved': state.get('memory_retrieved', {}),
            'scope_memory_answer': state.get('scope_memory_answer', {}),
            'memory_used': bool(int(state.get('memory_rounds') or 0) > 0 and not bool((state.get('memory_retrieved') or {}).get('skipped'))),
            'memory_rounds': int(state.get('memory_rounds') or 0),
            'memory_query': state.get('memory_query', ''),
            'memory_result_summary': str((state.get('memory_retrieved') or {}).get('summary') or ''),
            'react_trace': state.get('react_trace', []),
            'high_risk_triggered': bool(state.get('high_risk_intervention') or state.get('risk_level') == 'high'),
            'errors': state.get('errors', []),
            'memory_context': state.get('memory_context', []),
            'memory_conflicts': state.get('memory_conflicts', []),
            'memory_cleanup': state.get('memory_cleanup', {}),
            'memory_cleanup_status': state.get('memory_cleanup', {}),
            'pending_clarification': state.get('pending_clarification', {}),
            'utterance_type': state.get('utterance_type', 'unknown'),
            'should_write_memory': state.get('should_write_memory', False),
            'should_execute_action': state.get('should_execute_action', False),
            'intent_strength': state.get('intent_strength', 'soft'),
            'is_action_request': state.get('is_action_request', False),
            'memory_candidate': state.get('memory_candidate', False),
            'requires_clarification': state.get('requires_clarification', False),
            'memory_candidates': state.get('memory_candidates', []),
            'raw_text': state.get('raw_text', user_text),
            'pending_before': state.get('pending_before', {}),
            'working_context_before': state.get('working_context_before', self._working_context_snapshot(session_id)),
            'working_context_after': state.get('working_context_after', self._working_context_snapshot(session_id)),
            'intent_dialog_context': state.get('intent_dialog_context', []),
            'llm_prompt_summary': state.get('llm_prompt_summary', ''),
            'llm_raw_output': state.get('llm_raw_output', ''),
            'intent_result_before_validation': state.get('intent_result_before_validation', {}),
            'intent_result_after_validation': state.get('intent_result_after_validation', {}),
            'schema_validation': state.get('schema_validation', {}),
            'route': [item.get('step') for item in state.get('react_trace', []) if isinstance(item, dict)] or state.get('route', []),
            'clarification_debug': state.get('clarification_debug', {}),
            'clarification_resolved': state.get('clarification_resolved', False),
            'clarification_cancelled': state.get('clarification_cancelled', False),
            'clarification_switched_intent': state.get('clarification_switched_intent', False),
            'terminal_response': state.get('terminal_response', ''),
            'turn_id': state.get('turn_id', 0),
            'next_node': state.get('next_node', ''),
            'node_timings': list(state.get('node_timings') or []),
            'latency_breakdown': {str(t.get('node')): t.get('elapsed_ms') for t in list(state.get('node_timings') or []) if isinstance(t, dict)},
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
        first_audio_output_ms = self._first_audio_output_ms(state)
        if first_audio_output_ms is not None and not any(str(t.get('node') or '') == 'user.first_audio_output' for t in merged):
            merged.append({'node': 'user.first_audio_output', 'elapsed_ms': first_audio_output_ms})
        self._append_missing_timings(merged, self._derived_external_metric_timings(state))
        timing_md = build_timing_markdown(merged, pipeline_wall_ms)
        write_node_timing_trace(trace_source, session_id, user_text, pipeline_wall_ms, timing_md)
        body = self._stream_response_payload(session_id, user_text, state, pipeline_wall_ms)
        body['node_timings'] = merged
        if first_audio_output_ms is not None:
            stream_metrics = dict(body.get('stream_metrics') or {})
            stream_metrics['first_audio_output_ms'] = first_audio_output_ms
            stream_metrics['user_perceived_first_audio_ms'] = first_audio_output_ms
            body['stream_metrics'] = stream_metrics
        return {'type': 'done', **body}

    @staticmethod
    def _first_audio_output_ms(state: Mapping[str, Any]) -> Optional[float]:
        for source_key in ('_first_audio_output_ms',):
            value = state.get(source_key)
            if value is not None:
                return round(float(value), 2)
        stream_metrics = state.get('stream_metrics') or {}
        if isinstance(stream_metrics, Mapping):
            for key in ('first_audio_output_ms', 'user_perceived_first_audio_ms'):
                value = stream_metrics.get(key)
                if value is not None:
                    return round(float(value), 2)
        return None

    @staticmethod
    def _record_first_audio_output(state: Dict[str, Any], evt: Mapping[str, Any], t_wall: float) -> None:
        if evt.get('type') != 'audio_chunk' or state.get('_first_audio_output_ms') is not None:
            return
        state['_first_audio_output_ms'] = round((time.perf_counter() - t_wall) * 1000, 2)

    @staticmethod
    def _append_missing_timings(target: List[Dict[str, Any]], additions: List[Dict[str, Any]]) -> None:
        existing = {str(item.get('node') or '') for item in target if isinstance(item, dict)}
        for item in additions:
            node = str(item.get('node') or '')
            if not node or node in existing:
                continue
            target.append(item)
            existing.add(node)

    @staticmethod
    def _derived_external_metric_timings(state: Mapping[str, Any]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []

        def add(node: str, value: Any) -> None:
            if value is None:
                return
            try:
                rows.append({'node': node, 'elapsed_ms': round(float(value), 2)})
            except (TypeError, ValueError):
                return

        tts_metrics = state.get('tts_stream_metrics') or {}
        if not isinstance(tts_metrics, Mapping):
            tts_metrics = {}
        add('tts.first_request', tts_metrics.get('tts_first_request_ms'))
        add('text_queue.first_sentence_emit', tts_metrics.get('first_sentence_emit_ms'))
        add('text_queue.done', tts_metrics.get('text_queue_done_ms'))
        add('tts.first_audio', tts_metrics.get('tts_first_audio_ms'))
        add('tts_synthesize', tts_metrics.get('tts_total_ms'))
        add('audio_push.first_chunk', tts_metrics.get('audio_push_first_chunk_ms'))
        add('audio_push', tts_metrics.get('audio_push_done_ms'))

        digital_human = state.get('digital_human') or {}
        dh_metrics = digital_human.get('metrics') if isinstance(digital_human, Mapping) else {}
        if not isinstance(dh_metrics, Mapping):
            dh_metrics = {}
        add('digital_human.first_pcm_flush', dh_metrics.get('first_pcm_flush_ms'))
        add('digital_human.first_video_segment', dh_metrics.get('first_video_segment_ms'))
        add('digital_human.avg_flashhead_chunk', dh_metrics.get('avg_flashhead_chunk_ms'))
        return rows

    def _iter_tts_events_with_first_audio(
        self,
        state: Dict[str, Any],
        events: Iterator[Dict[str, Any]],
        t_wall: float,
        *,
        tts_streamer: Optional[TTSAudioEventStreamer] = None,
        digital_human_streamer: Optional[DigitalHumanSegmentEventStreamer] = None,
    ) -> Iterator[Dict[str, Any]]:
        for evt in events:
            self._record_first_audio_output(state, evt, t_wall)
            evt_state = state_for_stream_event(evt)
            if evt.get('type') in {'tts_segment_start', 'tts_error'}:
                yield frontend_state_event(
                    evt_state,
                    phase=str(evt.get('type') or 'tts'),
                    session_id=str(state.get('session_id') or ''),
                    turn_id=int(state.get('turn_id') or 0),
                    message=str(evt.get('error') or evt.get('text') or ''),
                    error_code='TTS_FAILED' if evt_state == 'error' else '',
                )
            if digital_human_streamer is not None and tts_streamer is not None:
                digital_human_streamer.enqueue_from_tts_event(evt, tts_streamer.segment_meta)
            yield evt
            if digital_human_streamer is not None and tts_streamer is not None:
                for dh_evt in digital_human_streamer.drain_events():
                    yield frontend_state_event(
                        state_for_stream_event(dh_evt),
                        phase=str(dh_evt.get('type') or 'digital_human'),
                        session_id=str(state.get('session_id') or ''),
                        turn_id=int(state.get('turn_id') or 0),
                        message='数字人片段状态更新',
                    )
                    yield dh_evt
        if digital_human_streamer is not None:
            for dh_evt in digital_human_streamer.drain_events():
                yield frontend_state_event(
                    state_for_stream_event(dh_evt),
                    phase=str(dh_evt.get('type') or 'digital_human'),
                    session_id=str(state.get('session_id') or ''),
                    turn_id=int(state.get('turn_id') or 0),
                    message='数字人片段状态更新',
                )
                yield dh_evt

    def _timed_merge(self, state: ChatState, name: str, fn) -> ChatState:
        return merge_chat_state_timings(state, self._node_timed(name, fn, state))

    def _run_final_react_until_response(self, state: ChatState) -> ChatState:
        """Run final ReACT up to the response generation boundary.

        The compiled graph is synchronous, so streaming endpoints use this small
        driver to preserve the graph's routing while letting the response LLM
        stream into TTS sentence-by-sentence.
        """
        state = self._timed_merge(state, 'asr', self._asr_node)
        state = self._timed_merge(state, 'dialect_normalizer', self._dialect_normalizer_node)
        state = self._timed_merge(state, 'emotion', self._emotion_node)
        state = self._timed_merge(state, 'units', self._units_node)

        max_rounds = max(4, int(REACT_MAX_MEMORY_ROUNDS or 0) + int(REACT_MAX_TOOL_ROUNDS or 0) + 6)
        for _ in range(max_rounds):
            state = self._timed_merge(state, 'llm_decision_center', self._llm_decision_center_node)
            if self._route_after_decision_center(state) == 'high_risk':
                state = self._timed_merge(state, 'high_risk_judge', self._high_risk_judge_node)
                if self._route_high_risk(state) == 'high_risk':
                    state = self._timed_merge(state, 'high_risk_intervention', self._high_risk_node)
                return state

            state = self._timed_merge(state, 'completeness_judge', self._completeness_judge_node)
            if self._route_after_completeness(state) == 'clarify':
                return self._timed_merge(state, 'clarification', self._clarify_node)

            state = self._timed_merge(state, 'memory_need_judge', self._memory_need_judge_node)
            if self._route_after_memory_need(state) == 'retrieve_memory':
                state = self._timed_merge(state, 'memory_retriever', self._memory_retriever_node)
                state = self._timed_merge(state, 'memory_result_injection', self._memory_result_injection_node)
                continue

            state = self._timed_merge(state, 'external_tool_need_judge', self._external_tool_need_judge_node)
            if self._route_after_tool_need(state) == 'use_tool':
                state = self._timed_merge(state, 'tool_router', self._tool_router_node)
                state = self._timed_merge(state, 'tool_type_judge', self._tool_type_judge_node)
                tool_route = self._route_after_tool_type(state)
                if tool_route == 'action_executor':
                    state = self._timed_merge(state, 'action', self._action_node)
                    state = self._timed_merge(state, 'mcp_content', self._mcp_content_node)
                    state = self._timed_merge(state, 'tool_result_injection', self._tool_result_injection_node)
                    continue
                if tool_route == 'mcp_content':
                    state = self._timed_merge(state, 'mcp_content', self._mcp_content_node)
                    state = self._timed_merge(state, 'tool_result_injection', self._tool_result_injection_node)
                    continue
                if tool_route == 'tavily_search':
                    state = self._timed_merge(state, 'tavily_search', self._tavily_search_node)
                    state = self._timed_merge(state, 'tool_result_injection', self._tool_result_injection_node)
                    continue

            state = self._timed_merge(state, 'high_risk_judge', self._high_risk_judge_node)
            if self._route_high_risk(state) == 'high_risk':
                state = self._timed_merge(state, 'high_risk_intervention', self._high_risk_node)
            return state

        state.setdefault('errors', []).append({'step': 'final_react_stream_route', 'error': 'max_route_rounds_exceeded'})
        state['response_draft'] = '我这边处理时间有点长，先不乱说。你可以再问我一次，我会继续帮你。'
        return state

    def _prepare_non_llm_response_draft(self, state: ChatState) -> None:
        if state.get('response_draft'):
            return
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        skipped_reason = ''
        reminder_hint = ''
        if tool_results.get('action_type') == 'mcp_reminder':
            reminder_hint = str(tool_results.get('message_hint') or tool_results.get('result') or '').strip()
        if reminder_hint:
            state['response_draft'] = reminder_hint
            skipped_reason = 'reminder_fixed_response'
        if state.get('high_risk_intervention') or state.get('risk_level') == 'high':
            state['response_draft'] = (
                state.get('response')
                or '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心，情况紧急就拨打120。'
            )
            skipped_reason = 'high_risk_fixed_response'
        elif canonicalize_intent(state.get('intent', 'chat')) == 'weather_query' and tool_results.get('ok') is False:
            state['response_draft'] = self._fallback_response_text(state)
            skipped_reason = 'weather_tool_failure_fixed_response'
        elif tool_results.get('ok') is False:
            state['response_draft'] = '我这边暂时没拿到可靠的最新信息，先不乱说。你可以稍后再问我一次，或者把问题说得更具体一点。'
            skipped_reason = 'tool_failure_fixed_response'
        elif (
            tool_results.get('tool_type') == 'tavily_search'
            and (tool_results.get('answerability') or {}).get('can_answer') is False
            and not self._tavily_result_has_usable_evidence(tool_results)
        ):
            missing = '、'.join(str(x) for x in ((tool_results.get('answerability') or {}).get('missing_facts') or []))
            state['response_draft'] = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
            skipped_reason = 'tavily_unanswerable_fixed_response'
        elif state.get('memory_results') and (state.get('memory_results') or {}).get('ok') is False:
            state['response_draft'] = '我这边暂时没法读取之前的记忆，所以不能乱猜你以前说过什么。你可以再告诉我一次，我会继续陪你聊。'
            skipped_reason = 'memory_failure_fixed_response'
        elif state.get('memory_results') and not (state.get('memory_results') or {}).get('items') and (
            state.get('intent') == 'memory_query'
            or self._should_retrieve_memory(state.get('normalized_text') or state.get('user_text') or '')
        ):
            state['response_draft'] = '我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。'
            skipped_reason = 'memory_empty_fixed_response'
        if skipped_reason:
            state['final_prompt_skip_reason'] = skipped_reason

    def _finalize_stream_response_state(self, state: ChatState, answer: str, llm_meta: str = '') -> ChatState:
        reminder_precheck = state.get('reminder_precheck') if isinstance(state.get('reminder_precheck'), dict) else {}
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if (
            reminder_precheck.get('should_speak')
            and reminder_precheck.get('message_hint')
            and tool_results.get('action_type') != 'mcp_reminder'
        ):
            prefix = str(reminder_precheck.get('message_hint') or '').strip()
            if prefix and answer and not answer.startswith(prefix):
                answer = f"{prefix} {answer}"
            elif prefix and not answer:
                answer = prefix
        answer = _ensure_assistant_output_style(answer or '已收到您的请求。', state, str(state.get('user_text') or ''))
        state['response_draft'] = answer
        state['response'] = answer
        state['final_response'] = answer
        if llm_meta:
            state['decision_result'] = {
                **dict(state.get('decision_result') or {}),
                'llm_meta': llm_meta,
                'response_draft': answer,
            }
        self._append_react_trace(state, 'response_generator', status='ok', streaming=True)
        return state

    def _stream_response_and_tts(
        self,
        state: ChatState,
        tts_streamer: TTSAudioEventStreamer,
        t_wall: float,
        *,
        digital_human_streamer: Optional[DigitalHumanSegmentEventStreamer] = None,
    ) -> Iterator[Dict[str, Any]]:
        self._prepare_non_llm_response_draft(state)
        if state.get('response') and not state.get('response_draft'):
            state['response_draft'] = state.get('response')
            state.setdefault('final_prompt_skip_reason', 'existing_response_draft')

        if state.get('response_draft'):
            answer = _ensure_assistant_output_style(str(state.get('response_draft') or ''), state, str(state.get('user_text') or ''))
            state = self._finalize_stream_response_state(state, answer)
            write_final_prompt_trace(
                state=state,
                phase='response_generator.stream',
                mode='skipped',
                reason=str(state.get('final_prompt_skip_reason') or 'response_draft_fixed_response'),
            )
            if answer:
                yield {'type': 'token', 'text': answer}
            tts_streamer.push_final_text(answer)
            for evt in self._iter_tts_events_with_first_audio(
                state,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_streamer,
            ):
                yield evt
            return state

        clock = format_clock_context()
        prompt = self._build_prompt(
            state,
            clock,
            state.get('search_context', '') or state.get('mcp_context', ''),
            state.get('user_text', ''),
            state.get('normalized_text') or state.get('user_text', ''),
        )
        if (state.get('tool_results') or {}).get('ok') is False:
            prompt += '\n外部工具失败或没有可靠结果，请诚实说明暂时无法获取最新信息，不要编造。'

        write_final_prompt_trace(state=state, phase='response_generator.stream', mode='llm', prompt=prompt)
        t_llm = time.perf_counter()
        llm_first_token_ms: Optional[float] = None
        llm_delta_count = 0
        pieces: List[str] = []
        llm_meta = 'ok stream'
        try:
            llm_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

            def _produce_llm_stream() -> None:
                try:
                    for token_piece in iter_llm_stream_token_text(prompt):
                        llm_queue.put(('token', token_piece))
                    llm_queue.put(('done', None))
                except Exception as exc:
                    llm_queue.put(('error', exc))

            llm_thread = threading.Thread(
                target=_produce_llm_stream,
                name=f'response-llm-stream-{state.get("session_id", "default")}',
                daemon=True,
            )
            llm_thread.start()
            llm_done = False
            while not llm_done:
                for evt in self._iter_tts_events_with_first_audio(
                    state,
                    tts_streamer.drain_events(),
                    t_wall,
                    tts_streamer=tts_streamer,
                    digital_human_streamer=digital_human_streamer,
                ):
                    yield evt
                try:
                    kind, value = llm_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == 'done':
                    llm_done = True
                    continue
                if kind == 'error':
                    raise value
                piece = _to_simplified_chinese(str(value or ''))
                if not piece:
                    continue
                if llm_first_token_ms is None:
                    llm_first_token_ms = round((time.perf_counter() - t_llm) * 1000, 2)
                llm_delta_count += 1
                pieces.append(piece)
                yield {'type': 'token', 'text': piece}
                tts_streamer.push_delta(piece)
                for evt in self._iter_tts_events_with_first_audio(
                    state,
                    tts_streamer.drain_events(),
                    t_wall,
                    tts_streamer=tts_streamer,
                    digital_human_streamer=digital_human_streamer,
                ):
                    yield evt
            llm_thread.join(timeout=0.1)
            answer = ''.join(pieces).strip() or self._fallback_response_text(state)
        except Exception as exc:
            logger.warning('response_generator.stream failed session=%s err=%s', state.get('session_id'), exc)
            llm_meta = f'stream_fail {exc}'
            state.setdefault('errors', []).append({'step': 'response_generator.stream', 'error': str(exc)})
            answer = ''.join(pieces).strip() or self._fallback_response_text(state)
            if not pieces:
                tts_streamer.push_final_text(answer)

        llm_total_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        if llm_first_token_ms is not None:
            state['node_timings'] = list(state.get('node_timings') or []) + [
                {'node': 'respond.llm_first_token', 'elapsed_ms': llm_first_token_ms}
            ]
        state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk_elapsed('response_generator.llm', llm_total_ms)
        state['stream_metrics'] = {
            **dict(state.get('stream_metrics') or {}),
            'llm_request_start_ms': 0.0,
            'llm_first_token_ms': llm_first_token_ms,
            'llm_text_done_ms': llm_total_ms,
            'llm_total_ms': llm_total_ms,
            'llm_output_chars': len(answer),
            'llm_delta_count': llm_delta_count,
        }
        state = self._finalize_stream_response_state(state, answer, llm_meta)
        tts_streamer.mark_original_text(answer)
        tts_streamer.finish_text()
        for evt in self._iter_tts_events_with_first_audio(
            state,
            tts_streamer.iter_until_done(),
            t_wall,
            tts_streamer=tts_streamer,
            digital_human_streamer=digital_human_streamer,
        ):
            yield evt
        return state

    def _maybe_create_digital_human_segment_streamer(self, state: ChatState) -> Optional[DigitalHumanSegmentEventStreamer]:
        persona_avatar = _normalize_persona_avatar(state.get('persona'))
        mode, _, fallback_reason = _avatar_mode_from_binding(persona_avatar)
        if fallback_reason.startswith('unsupported_avatar_provider:'):
            persona_avatar = None
        if not (
            DIGITAL_HUMAN_CLIENT_ENABLED
            and DIGITAL_HUMAN_2D_ENABLED
            and DIGITAL_HUMAN_2D_SEGMENT_MODE
            and (_is_flashhead_2d_mode(mode) or _is_realtime_2d_mode(mode))
        ):
            return None
        session_id = str(state.get('session_id') or 'default')
        face_profile = {} if persona_avatar else (get_active_digital_human_face(session_id) or {})
        return DigitalHumanSegmentEventStreamer(
            session_id=session_id,
            turn_id=int(state.get('turn_id') or 0),
            emotion=str(state.get('emotion') or 'neutral'),
            mode=mode,
            face_profile=face_profile,
            persona_avatar=persona_avatar or {},
            stream_mode=str(state.get('digital_human_stream_mode') or ''),
        )

    def _segment_stream_start_event(self, state: ChatState, streamer: DigitalHumanSegmentEventStreamer) -> Dict[str, Any]:
        stream_mode = str(state.get('digital_human_stream_mode') or globals().get('DIGITAL_HUMAN_STREAM_MODE') or '').strip().lower()
        flashhead_frame_stream = bool(_is_flashhead_2d_mode(streamer.mode) and stream_mode == 'flashhead_frames')
        flashhead_webrtc = bool(_is_flashhead_2d_mode(streamer.mode) and stream_mode == 'webrtc')
        flashhead_webrtc_sync = bool(_is_flashhead_2d_mode(streamer.mode) and stream_mode == 'webrtc_sync')
        flashhead_av_ws = bool(_is_flashhead_2d_mode(streamer.mode) and stream_mode == 'ws_av_clocked')
        flashhead_segment_video = bool(_is_flashhead_2d_mode(streamer.mode) and stream_mode == 'segment_video')
        flashhead_webrtc_any = bool(flashhead_webrtc or flashhead_webrtc_sync)
        stream_active = bool(_is_realtime_2d_mode(streamer.mode) or flashhead_frame_stream or flashhead_webrtc_any or flashhead_av_ws)
        ice_servers = globals().get('DIGITAL_HUMAN_WEBRTC_ICE_SERVERS') or []
        if not isinstance(ice_servers, list):
            ice_servers = []
        return {
            'type': 'digital_human_start',
            'mode': streamer.mode,
            'session_id': str(state.get('session_id') or 'default'),
            'flashhead_session_id': streamer.flashhead_session_id if _is_flashhead_2d_mode(streamer.mode) else '',
            'turn_id': int(state.get('turn_id') or 0),
            'segment_mode': True,
            'stream_url': (f'/ws/av/{str(state.get("session_id") or "default")}' if flashhead_av_ws else (f'/ws/avatar/{str(state.get("session_id") or "default")}' if stream_active else '')),
            'av_stream_url': f'/ws/av/{str(state.get("session_id") or "default")}' if flashhead_av_ws else '',
            'stream_mode': stream_mode if (stream_active or flashhead_segment_video) else '',
            'ice_servers': [dict(item) for item in ice_servers if isinstance(item, dict)] if flashhead_webrtc_any else [],
            'suppress_local_tts': bool(flashhead_webrtc_any or flashhead_av_ws),
            'webrtc_primary': bool(flashhead_webrtc_any),
            'frame_stream_primary': flashhead_frame_stream,
            'clock_mode': 'frame_audio_sync' if flashhead_webrtc_sync else ('audio_master' if flashhead_av_ws else ''),
            'avatar_id_requested': str((streamer.persona_avatar_requested or {}).get('avatar_id') or ''),
            'avatar_provider_requested': str((streamer.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
            'avatar_id': str((streamer.persona_avatar or {}).get('avatar_id') or ''),
            'avatar_provider': str((streamer.persona_avatar or {}).get('avatar_provider') or 'default'),
            'avatar_fallback': streamer.avatar_fallback,
            'avatar_fallback_reason': streamer.avatar_fallback_reason,
            'message': ('2D 数字人已切换为统一 A/V WebSocket 严格同步模式。' if flashhead_av_ws else ('2D 数字人已切换为 FlashHead WebRTC 帧音频同步流模式。' if flashhead_webrtc_sync else ('2D 数字人已切换为 FlashHead WebRTC 连续音视频流模式。' if flashhead_webrtc else ('2D 数字人已切换为 FlashHead WebSocket 逐帧流模式。' if flashhead_frame_stream else ('2D 数字人已切换为 FlashHead 视频片段队列模式。' if flashhead_segment_video else ('2D 数字人已切换为实时流模式。' if _is_realtime_2d_mode(streamer.mode) else '2D 数字人已切换为音频片段驱动的视频片段队列模式。')))))),
        }

    def _run_full_digital_human_stream(self, state: ChatState) -> Iterator[Dict[str, Any]]:
        t_dh = time.perf_counter()
        start_evt = {
            'type': 'digital_human_start',
            'mode': DIGITAL_HUMAN_MODE,
            'session_id': str(state.get('session_id') or 'default'),
            'turn_id': int(state.get('turn_id') or 0),
        }
        yield start_evt
        state['digital_human'] = _generate_digital_human(state)
        state['digital_human_video_url'] = str((state.get('digital_human') or {}).get('video_url') or '')
        state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk('digital_human_http', t_dh)
        payload = dict(state.get('digital_human') or {})
        payload.setdefault('turn_id', int(state.get('turn_id') or 0))
        payload.setdefault('session_id', str(state.get('session_id') or 'default'))
        yield {'type': 'digital_human_done', **payload}

    def _drain_segment_streamer_after_done(
        self,
        state: ChatState,
        streamer: Optional[DigitalHumanSegmentEventStreamer],
    ) -> Iterator[Dict[str, Any]]:
        if streamer is None or not streamer.enabled:
            return
        streamer.finish()
        for evt in streamer.iter_until_done():
            yield evt

    def _tts_policy_for_state(self, state: ChatState) -> Dict[str, Any]:
        slots = state.get('slots') or {}
        content_type = ''
        if isinstance(slots, dict):
            content_type = str(slots.get('content_type') or slots.get('service_type') or '')
        return get_tts_speak_policy(
            str(state.get('intent') or 'chat'),
            str(state.get('risk_level') or 'low'),
            content_type,
        )

    def _create_tts_streamer(
        self,
        state: Mapping[str, Any],
        emotion: str,
        voice_profile: Optional[Dict[str, Any]],
    ) -> TTSAudioEventStreamer:
        session_id = str(state.get('session_id') or 'default')
        turn_id = int(state.get('turn_id') or 0)
        stream_id = str(state.get('stream_id') or '')
        stale_check = None
        if turn_id > 0 or stream_id:
            stale_check = lambda sid=session_id, tid=turn_id, stid=stream_id: self.is_turn_current(sid, tid, stid)
        return TTSAudioEventStreamer(
            session_id,
            emotion,
            voice_profile,
            self._tts_policy_for_state(dict(state)),
            persona=state.get('persona'),
            turn_id=turn_id,
            stream_id=stream_id,
            stale_check=stale_check,
        )

    def iter_fixed_reply_events(
        self,
        session_id: str,
        reply_text: str,
        persona: Optional[Dict[str, Any]] = None,
        trace_source: str = 'fixed_reply',
        turn_context: Optional[Dict[str, Any]] = None,
    ) -> Iterator[dict]:
        """Stream a fixed assistant reply through TTS/digital-human without running the chat graph."""
        _sync_runtime_dynamic()
        t_wall = time.perf_counter()
        answer = str(reply_text or '').strip() or '我在'
        s = self._init_run_state(session_id, '', None, persona=persona, turn_context=turn_context)
        s['flow_version'] = 'device_audio_fixed_reply'
        s['graph_source'] = 'cognitive_module.main.ChatGraph.fixed_reply'
        s['intent'] = 'wake_ack'
        s['user_text'] = ''
        s['raw_user_input'] = ''
        s['asr_text'] = ''
        s['raw_text'] = ''
        s['normalized_text'] = ''
        s['response_draft'] = answer
        s['response'] = answer
        s['final_response'] = answer
        s['final_prompt_skip_reason'] = 'device_audio_wake_ack'
        s['route'] = ['fixed_reply_tts']
        s['react_trace'] = [{'step': 'fixed_reply', 'status': 'ok', 'reason': trace_source}]

        persona_voice = _normalize_persona_voice(s.get('persona'))
        voice_profile = None if persona_voice else get_active_voice_profile(session_id)
        if voice_profile:
            s['tts_mode'] = 'voice_clone'
            s['tts_voice_clone'] = dict(voice_profile)
        digital_human_segment_streamer = self._maybe_create_digital_human_segment_streamer(s)
        yield frontend_state_event(
            'thinking',
            phase='fixed_reply.accepted',
            session_id=str(s.get('session_id') or session_id),
            turn_id=int(s.get('turn_id') or 0),
            message='固定唤醒回复已进入 TTS 流程',
        )
        yield {'type': 'token', 'text': answer}
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            yield self._segment_stream_start_event(s, digital_human_segment_streamer)
        tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
        tts_streamer.push_final_text(answer)
        for evt in self._iter_tts_events_with_first_audio(
            s,
            tts_streamer.iter_until_done(),
            t_wall,
            tts_streamer=tts_streamer,
            digital_human_streamer=digital_human_segment_streamer,
        ):
            yield evt
        _attach_tts_state(s, tts_streamer)
        tts_metrics = dict(s.get('tts_stream_metrics') or {})
        first_audio_output_ms = self._first_audio_output_ms(s)
        s['stream_metrics'] = {**dict(s.get('stream_metrics') or {}), **tts_metrics}
        if first_audio_output_ms is not None:
            s['stream_metrics']['first_audio_output_ms'] = first_audio_output_ms
            s['stream_metrics']['user_perceived_first_audio_ms'] = first_audio_output_ms
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            s['digital_human'] = digital_human_segment_streamer.snapshot()
            s['digital_human_video_url'] = ''
        else:
            yield from self._run_full_digital_human_stream(s)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        yield self._stream_emit_done(
            str(s.get('session_id') or session_id),
            '',
            s,
            pipeline_wall_ms,
            trace_source,
            None,
        )
        yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)

    def iter_stream_events(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        persona: Optional[Dict[str, Any]] = None,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]] = None,
        trace_source: str = 'text_stream',
        emotion_preset: Optional[str] = None,
        turn_context: Optional[Dict[str, Any]] = None,
    ) -> Iterator[dict]:
        """NDJSON 流：先 optional token，最后一条 type=done 与 /api/chat/text 对齐。"""
        _sync_runtime_dynamic()
        t_wall = time.perf_counter()
        s = self._init_run_state(session_id, user_text, units, persona=persona, turn_context=turn_context)
        persona_voice = _normalize_persona_voice(s.get('persona'))
        voice_profile = None if persona_voice else get_active_voice_profile(session_id)
        digital_human_segment_streamer = self._maybe_create_digital_human_segment_streamer(s)
        if voice_profile:
            s['tts_mode'] = 'voice_clone'
            s['tts_voice_clone'] = dict(voice_profile)
        if emotion_preset:
            s['emotion_preset'] = emotion_preset
        yield frontend_state_event('thinking', phase='chat.accepted', session_id=session_id, turn_id=int(s.get('turn_id') or 0), message='请求已进入 LangGraph 主流程')
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            yield self._segment_stream_start_event(s, digital_human_segment_streamer)

        tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
        tts_streamer.push_quick_ack(choose_quick_ack_text(s))
        s = self._run_final_react_until_response(s)
        tts_streamer.emotion = str(s.get('emotion') or tts_streamer.emotion or 'neutral')
        tts_streamer.speak_policy = self._tts_policy_for_state(s)
        tts_streamer.speak_max_chars = int(tts_streamer.speak_policy.get('max_chars') or TTS_SPEAK_MAX_CHARS)
        s = yield from self._stream_response_and_tts(
            s,
            tts_streamer,
            t_wall,
            digital_human_streamer=digital_human_segment_streamer,
        )
        _attach_tts_state(s, tts_streamer)
        tts_metrics = dict(s.get('tts_stream_metrics') or {})
        first_audio_output_ms = self._first_audio_output_ms(s)
        s['stream_metrics'] = {
            **dict(s.get('stream_metrics') or {}),
            **tts_metrics,
        }
        if first_audio_output_ms is not None:
            s['stream_metrics']['first_audio_output_ms'] = first_audio_output_ms
            s['stream_metrics']['user_perceived_first_audio_ms'] = first_audio_output_ms
        extra_timing = []
        if tts_metrics.get('first_sentence_emit_ms') is not None:
            extra_timing.append({'node': 'text_queue.first_sentence_emit', 'elapsed_ms': float(tts_metrics['first_sentence_emit_ms'])})
        if tts_metrics.get('text_queue_done_ms') is not None:
            extra_timing.append({'node': 'text_queue.done', 'elapsed_ms': float(tts_metrics['text_queue_done_ms'])})
        if tts_metrics.get('tts_first_audio_ms') is not None:
            extra_timing.append({'node': 'tts.first_audio', 'elapsed_ms': float(tts_metrics['tts_first_audio_ms'])})
        extra_timing.append({'node': 'tts_synthesize', 'elapsed_ms': float(tts_metrics.get('tts_total_ms') or 0.0)})
        extra_timing.append({'node': 'audio_push', 'elapsed_ms': float(tts_metrics.get('audio_push_done_ms') or 0.0)})
        s['node_timings'] = list(s.get('node_timings') or []) + extra_timing
        s = merge_chat_state_timings(s, self._node_timed('memory_writer', self._memory_writer_node, s))
        s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            s['digital_human'] = digital_human_segment_streamer.snapshot()
            s['digital_human_video_url'] = ''
        else:
            yield from self._run_full_digital_human_stream(s)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'final_react stream done session=%s graph=%s flow=%s wall_ms=%.2f trace=%s',
            session_id,
            s.get('graph_source', 'cognitive_module.main.ChatGraph'),
            s.get('flow_version', 'final_react'),
            pipeline_wall_ms,
            json.dumps(s.get('react_trace', []), ensure_ascii=False),
        )
        yield self._stream_emit_done(
            session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
        )
        yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
        return

        s = merge_chat_state_timings(s, self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        s = merge_chat_state_timings(s, self._node_timed('emotion', self._emotion_node, s))
        s = merge_chat_state_timings(s, self._node_timed('intent_slot', self._intent_slot_node, s))
        if s.get('terminal_response'):
            tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
            tts_streamer.push_final_text(s.get('response') or s.get('terminal_response') or '')
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream terminal response session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return
        if s.get('need_clarification'):
            s = merge_chat_state_timings(s, self._node_timed('clarify', self._clarify_node, s))
            tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream clarify session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        if s.get('next_node') == 'memory_writer' or s.get('intent') == 'memory_update':
            s = merge_chat_state_timings(s, self._node_timed('memory_writer', self._memory_writer_node, s))
            s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
            tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream memory_write session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        s = merge_chat_state_timings(s, self._node_timed('memory_retriever', self._memory_retriever_node, s))
        s = merge_chat_state_timings(s, self._node_timed('tool_router', self._tool_router_node, s))
        if s.get('need_external_search'):
            yield frontend_state_event(
                'tool_calling',
                phase='mcp.route',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='准备调用内容服务',
                detail=s.get('tool_router_decision') or {},
            )
        s = merge_chat_state_timings(s, self._node_timed('units', self._units_node, s))
        s = merge_chat_state_timings(s, self._node_timed('action', self._action_node, s))
        if s.get('high_risk_intervention'):
            yield frontend_state_event(
                'alerting',
                phase='notification.high_risk',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='已进入高风险通知闭环',
                detail=s.get('notification_result') or s.get('action_plan') or {},
            )
        s = merge_chat_state_timings(s, self._node_timed('mcp_content', self._mcp_content_node, s))
        if s.get('external_search_failed'):
            yield frontend_state_event(
                'error',
                phase='mcp.result',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='内容服务调用失败',
                error_code='MCP_FAILED',
                detail=s.get('mcp_result') or {},
            )

        prep = self._respond_prepare_before_llm(s)
        if prep[0] == 'memory':
            s = merge_chat_state_timings(s, {'node_timings': prep[1]})
            s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
            tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        info = prep[1]
        write_final_prompt_trace(state=s, phase='respond_stream_legacy', mode='llm', prompt=info['prompt'])
        t_llm = time.perf_counter()
        llm_first_token_ms: Optional[float] = None
        pieces: List[str] = []
        llm_delta_count = 0
        llm_meta = 'ok stream'
        tts_streamer = self._create_tts_streamer(s, s.get('emotion', 'neutral'), voice_profile)
        tts_streamer.push_quick_ack(choose_quick_ack_text(s))
        try:
            llm_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

            def _produce_llm_stream() -> None:
                try:
                    for token_piece in iter_llm_stream_token_text(info['prompt']):
                        llm_queue.put(('token', token_piece))
                    llm_queue.put(('done', None))
                except Exception as exc:
                    llm_queue.put(('error', exc))

            llm_thread = threading.Thread(
                target=_produce_llm_stream,
                name=f'llm-stream-{session_id}',
                daemon=True,
            )
            llm_thread.start()
            llm_done = False
            while not llm_done:
                for evt in self._iter_tts_events_with_first_audio(
                    s,
                    tts_streamer.drain_events(),
                    t_wall,
                    tts_streamer=tts_streamer,
                    digital_human_streamer=digital_human_segment_streamer,
                ):
                    yield evt
                try:
                    kind, value = llm_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == 'done':
                    llm_done = True
                    continue
                if kind == 'error':
                    raise value
                piece = _to_simplified_chinese(str(value or ''))
                if piece:
                    if llm_first_token_ms is None:
                        llm_first_token_ms = round((time.perf_counter() - t_llm) * 1000, 2)
                    llm_delta_count += 1
                    pieces.append(piece)
                    yield {'type': 'token', 'text': piece}
                    tts_streamer.push_delta(piece)
                    for evt in self._iter_tts_events_with_first_audio(
                        s,
                        tts_streamer.drain_events(),
                        t_wall,
                        tts_streamer=tts_streamer,
                        digital_human_streamer=digital_human_segment_streamer,
                    ):
                        yield evt
            llm_thread.join(timeout=0.1)
            answer = _ensure_assistant_output_style(''.join(pieces).strip() or self._fallback_response_text(s), s, user_text)
        except Exception as e:
            logger.warning('llm stream failed session=%s err=%s', session_id, e)
            answer = _to_simplified_chinese(f'LLM流式异常：{e}')
            llm_meta = f'stream_fail {e}'
            if not pieces:
                tts_streamer.push_final_text(answer)
        llm_total_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        llm_chunk = timing_chunk_elapsed('respond.llm', llm_total_ms)
        if llm_first_token_ms is not None:
            s['node_timings'] = list(s.get('node_timings') or []) + [ {'node': 'respond.llm_first_token', 'elapsed_ms': llm_first_token_ms} ]
        tts_streamer.mark_original_text(answer)
        tts_streamer.finish_text()
        for evt in self._iter_tts_events_with_first_audio(
            s,
            tts_streamer.iter_until_done(),
            t_wall,
            tts_streamer=tts_streamer,
            digital_human_streamer=digital_human_segment_streamer,
        ):
            yield evt
        fin = self._respond_finalize_after_llm(s, info, answer, llm_meta, llm_chunk)
        s = merge_chat_state_timings(s, fin)
        s = merge_chat_state_timings(s, self._node_timed('memory_writer', self._memory_writer_node, s))
        s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
        _attach_tts_state(s, tts_streamer)
        tts_metrics = dict(s.get('tts_stream_metrics') or {})
        first_audio_output_ms = self._first_audio_output_ms(s)
        s['stream_metrics'] = {
            'llm_request_start_ms': 0.0,
            'llm_first_token_ms': llm_first_token_ms,
            'llm_text_done_ms': llm_total_ms,
            'llm_total_ms': llm_total_ms,
            'llm_output_chars': len(answer),
            'llm_delta_count': llm_delta_count,
            **tts_metrics,
        }
        if first_audio_output_ms is not None:
            s['stream_metrics']['first_audio_output_ms'] = first_audio_output_ms
            s['stream_metrics']['user_perceived_first_audio_ms'] = first_audio_output_ms
        extra_timing = []
        if tts_metrics.get('first_sentence_emit_ms') is not None:
            extra_timing.append({'node': 'text_queue.first_sentence_emit', 'elapsed_ms': float(tts_metrics['first_sentence_emit_ms'])})
        if tts_metrics.get('text_queue_done_ms') is not None:
            extra_timing.append({'node': 'text_queue.done', 'elapsed_ms': float(tts_metrics['text_queue_done_ms'])})
        if tts_metrics.get('tts_first_audio_ms') is not None:
            extra_timing.append({'node': 'tts.first_audio', 'elapsed_ms': float(tts_metrics['tts_first_audio_ms'])})
        extra_timing.append({'node': 'tts_synthesize', 'elapsed_ms': float(tts_metrics.get('tts_total_ms') or 0.0)})
        extra_timing.append({'node': 'audio_push', 'elapsed_ms': float(tts_metrics.get('audio_push_done_ms') or 0.0)})
        s['node_timings'] = list(s.get('node_timings') or []) + extra_timing
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            s['digital_human'] = digital_human_segment_streamer.snapshot()
            s['digital_human_video_url'] = ''
        else:
            yield from self._run_full_digital_human_stream(s)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'stream chat done session=%s wall_ms=%.2f',
            session_id,
            pipeline_wall_ms,
        )
        yield self._stream_emit_done(
            session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
        )
        yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)

    def run(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        persona: Optional[Dict[str, Any]] = None,
        emotion_preset: Optional[str] = None,
        turn_context: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """对外入口：执行整图，返回 session_id、user_text、response（不含 emotion）。"""
        _sync_runtime_dynamic()
        init_state = self._init_run_state(session_id, user_text, units, persona=persona, turn_context=turn_context)
        if emotion_preset:
            init_state['emotion_preset'] = emotion_preset
        t_wall = time.perf_counter()
        result = self._app.invoke(init_state)
        persona_voice = _normalize_persona_voice(result.get('persona'))
        voice_profile = None if persona_voice else get_active_voice_profile(session_id)
        result['response'] = _ensure_assistant_output_style(result.get('response', ''), result, user_text)
        result['final_response'] = _ensure_assistant_output_style(result.get('final_response') or result.get('response', ''), result, user_text)
        if TTS_STREAM_ENABLED and result.get('response'):
            t_tts = time.perf_counter()
            tts_streamer = self._create_tts_streamer(result, result.get('emotion', 'neutral'), voice_profile)
            tts_streamer.push_final_text(result.get('response', ''))
            for _ in tts_streamer.iter_until_done():
                pass
            _attach_tts_state(result, tts_streamer)
            result['node_timings'] = list(result.get('node_timings') or []) + timing_chunk('tts_synthesize', t_tts)
            tts_metrics = dict(result.get('tts_stream_metrics') or {})
            if tts_metrics.get('audio_push_first_chunk_ms') is not None:
                first_audio_output_ms = round((t_tts - t_wall) * 1000 + float(tts_metrics.get('audio_push_first_chunk_ms') or 0.0), 2)
                result['_first_audio_output_ms'] = first_audio_output_ms
                result['stream_metrics'] = {
                    **dict(result.get('stream_metrics') or {}),
                    'first_audio_output_ms': first_audio_output_ms,
                    'user_perceived_first_audio_ms': first_audio_output_ms,
                }
                result['node_timings'] = list(result.get('node_timings') or []) + [
                    {'node': 'user.first_audio_output', 'elapsed_ms': first_audio_output_ms}
                ]
        t_dh = time.perf_counter()
        result['digital_human'] = _generate_digital_human(result)
        result['digital_human_video_url'] = str((result.get('digital_human') or {}).get('video_url') or '')
        result['node_timings'] = list(result.get('node_timings') or []) + timing_chunk('digital_human_http', t_dh)
        timings = list(result.get('node_timings') or [])
        self._append_missing_timings(timings, self._derived_external_metric_timings(result))
        result['node_timings'] = timings
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        timing_md = build_timing_markdown(timings, pipeline_wall_ms)
        write_node_timing_trace('text', session_id, user_text, pipeline_wall_ms, timing_md)
        logger.info(
            'pipeline_wall_ms=%.2f node_timings=%s',
            pipeline_wall_ms,
            json.dumps(timings, ensure_ascii=False),
        )
        result['response'] = _ensure_assistant_output_style(result.get('response', ''), result, user_text)
        result['final_response'] = _ensure_assistant_output_style(result.get('final_response') or result.get('response', ''), result, user_text)
        digital_human = result.get('digital_human', {})
        return {
            'session_id': session_id,
            'turn_id': result.get('turn_id', 0),
            'stream_id': result.get('stream_id', ''),
            'client_turn_id': result.get('client_turn_id'),
            'input_stream_id': result.get('input_stream_id', ''),
            'user_text': user_text,
            'response': result['response'],
            'final_response': result.get('final_response', result['response']),
            'persona': result.get('persona', {}),
            'persona_source': result.get('persona_source', ''),
            'flow_version': result.get('flow_version', 'final_react'),
            'graph_version': result.get('flow_version', 'final_react'),
            'final_react_enabled': bool(result.get('final_react_enabled', True)),
            'graph_source': result.get('graph_source', 'cognitive_module.main.ChatGraph'),
            'decision_result': result.get('decision_result', {}),
            'tts_audio_url': result.get('tts_audio_url', ''),
            'tts_audio_urls': result.get('tts_audio_urls', []),
            'tts_text': result.get('tts_text', ''),
            'tts_task_id': result.get('tts_task_id', ''),
            'tts_mode': result.get('tts_mode', 'preset'),
            'tts_voice_id': result.get('tts_voice_id', ''),
            'tts_voice_provider': result.get('tts_voice_provider', 'default'),
            'tts_persona_voice': result.get('tts_persona_voice', {}),
            'tts_segments': result.get('tts_segments', []),
            'tts_stream_metrics': result.get('tts_stream_metrics', {}),
            'stream_metrics': result.get('stream_metrics', {}),
            'voice_output': result.get('voice_output', ''),
            'digital_human': digital_human,
            'digital_human_video_url': result.get('digital_human_video_url', ''),
            'digital_human_avatar_id': result.get('digital_human_avatar_id', '') or str((digital_human or {}).get('avatar_id') or ''),
            'digital_human_avatar_provider': result.get('digital_human_avatar_provider', 'default') if result.get('digital_human_avatar_id') else str((digital_human or {}).get('avatar_provider') or 'default'),
            'digital_human_persona_avatar': result.get('digital_human_persona_avatar', {}) or {
                'avatar_id': str((digital_human or {}).get('avatar_id_requested') or ''),
                'avatar_provider': str((digital_human or {}).get('avatar_provider_requested') or 'default'),
            },
            'risk_level': result.get('risk_level', 'low'),
            'emotion': result.get('emotion', 'neutral'),
            'intent': result.get('intent', 'chat'),
            'slots': result.get('slots', {}),
            'missing_slots': result.get('missing_slots', []),
            'weather_city_source': result.get('weather_city_source', ''),
            'units_result': result.get('units_result', {}),
            'units_alerts': result.get('units_alerts', []),
            'units_model': result.get('units_model', {}),
            'sensor_risk_context': result.get('sensor_risk_context', {}),
            'action_result': result.get('action_result', ''),
            'action_plan': result.get('action_plan', {}),
            'notification_result': result.get('notification_result', {}),
            'high_risk_notification': result.get('high_risk_notification', {}),
            'mcp_context': result.get('mcp_context', ''),
            'mcp_request': result.get('mcp_request', {}),
            'mcp_result': result.get('mcp_result', {}),
            'reminder_precheck': result.get('reminder_precheck', {}),
            'reminders': (result.get('tool_results') or {}).get('reminders', []) if isinstance(result.get('tool_results'), dict) else [],
            'mcp_search_query': result.get('mcp_search_query', ''),
            'mcp_tool_name': result.get('mcp_tool_name', ''),
            'tool_router_decision': result.get('tool_router_decision', {}),
            'need_external_search': bool(
                result.get('need_external_search', False)
                or int(result.get('tool_rounds') or 0) > 0
                or result.get('tool_type') in {'tavily_search', 'mcp_content', 'action_executor'}
            ),
            'need_tool': result.get('need_tool', False),
            'tool_type': result.get('tool_type', 'none'),
            'tool_name': result.get('tool_name', ''),
            'tool_query': result.get('tool_query', ''),
            'tool_used': bool(int(result.get('tool_rounds') or 0) > 0 or result.get('mcp_result') or result.get('tool_results')),
            'tool_rounds': int(result.get('tool_rounds') or 0),
            'tool_result_summary': str((result.get('mcp_result') or {}).get('preview_text') or (result.get('mcp_result') or {}).get('answer') or ''),
            'research_trace': result.get('research_trace', []),
            'evidence_items': result.get('evidence_items', []),
            'resolved_facts': result.get('resolved_facts', {}),
            'missing_facts': result.get('missing_facts', []),
            'answerability': result.get('answerability', {}),
            'search_used': result.get('tool_type') == 'tavily_search' or result.get('tool_needed') == 'tavily_search',
            'tool_needed': result.get('tool_needed', 'none'),
            'external_search_failed': result.get('external_search_failed', False),
            'memory_retrieved': result.get('memory_retrieved', {}),
            'scope_memory_answer': result.get('scope_memory_answer', {}),
            'memory_used': bool(int(result.get('memory_rounds') or 0) > 0 and not bool((result.get('memory_retrieved') or {}).get('skipped'))),
            'memory_rounds': int(result.get('memory_rounds') or 0),
            'memory_query': result.get('memory_query', ''),
            'memory_result_summary': str((result.get('memory_retrieved') or {}).get('summary') or ''),
            'react_trace': result.get('react_trace', []),
            'high_risk_triggered': bool(result.get('high_risk_intervention') or result.get('risk_level') == 'high'),
            'errors': result.get('errors', []),
            'memory_cleanup': result.get('memory_cleanup', {}),
            'memory_cleanup_status': result.get('memory_cleanup', {}),
            'pending_clarification': result.get('pending_clarification', {}),
            'utterance_type': result.get('utterance_type', 'unknown'),
            'should_write_memory': result.get('should_write_memory', False),
            'should_execute_action': result.get('should_execute_action', False),
            'requires_clarification': result.get('requires_clarification', False),
            'memory_candidates': result.get('memory_candidates', []),
            'raw_text': result.get('raw_text', user_text),
            'pending_before': result.get('pending_before', {}),
            'working_context_before': result.get('working_context_before', self._working_context_snapshot(session_id)),
            'working_context_after': result.get('working_context_after', self._working_context_snapshot(session_id)),
            'intent_dialog_context': result.get('intent_dialog_context', []),
            'llm_prompt_summary': result.get('llm_prompt_summary', ''),
            'llm_raw_output': result.get('llm_raw_output', ''),
            'intent_result_before_validation': result.get('intent_result_before_validation', {}),
            'intent_result_after_validation': result.get('intent_result_after_validation', {}),
            'schema_validation': result.get('schema_validation', {}),
            'route': [item.get('step') for item in result.get('react_trace', []) if isinstance(item, dict)] or result.get('route', []),
            'clarification_debug': result.get('clarification_debug', {}),
            'clarification_resolved': result.get('clarification_resolved', False),
            'clarification_cancelled': result.get('clarification_cancelled', False),
            'clarification_switched_intent': result.get('clarification_switched_intent', False),
            'terminal_response': result.get('terminal_response', ''),
            'next_node': result.get('next_node', ''),
            'node_timings': timings,
            'latency_breakdown': {str(t.get('node')): t.get('elapsed_ms') for t in timings if isinstance(t, dict)},
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }
