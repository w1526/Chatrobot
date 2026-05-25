"""LangGraph chat orchestration."""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional

from langgraph.graph import END, StateGraph

try:
    from memory import MemoryManager
    from memory.memory_schema import MemoryItem
except Exception:
    MemoryManager = None  # type: ignore
    MemoryItem = Any  # type: ignore

try:
    from .config import CHAT_AUDIO_ASR_EMOTION_PARALLEL, DASHSCOPE_API_KEY, HIGH_RISK_ALERT_LOG_PATH, INTENT_LLM_MODEL, MEM0_WRITE_ASYNC, MEMORY_INIT_ASYNC, MEMORY_TOP_K
    from .common import _app_timezone, format_clock_context
    from .intent import (
        DashScopeStructuredIntentSlots, SlotExtractor, ClarificationService, INTENT_REQUIRED_SLOTS,
        _EMERGENCY_KEYWORDS, _apply_intent_keyword_rescue, _filter_slots_grounded_in_user_text,
        _is_helper_self_intro, check_missing_slots, normalize_intent_name, normalize_slots_for_intent,
    )
    from .intent_slot.schemas import IntentSlotResult
    from .intent_slot.slot_rules import extract_date, extract_location, extract_time, is_today_like
    from .dialect_normalizer import clean_reminder_content, infer_text_emotion, normalize_sichuan_text
    from .state import ChatState
    from .timing import _strip_node_timings, build_timing_markdown, merge_chat_state_timings, timing_chunk, timing_chunk_elapsed
except Exception:
    from config import CHAT_AUDIO_ASR_EMOTION_PARALLEL, DASHSCOPE_API_KEY, HIGH_RISK_ALERT_LOG_PATH, INTENT_LLM_MODEL, MEM0_WRITE_ASYNC, MEMORY_INIT_ASYNC, MEMORY_TOP_K
    from common import _app_timezone, format_clock_context
    from intent import (
        DashScopeStructuredIntentSlots, SlotExtractor, ClarificationService, INTENT_REQUIRED_SLOTS,
        _EMERGENCY_KEYWORDS, _apply_intent_keyword_rescue, _filter_slots_grounded_in_user_text,
        _is_helper_self_intro, check_missing_slots, normalize_intent_name, normalize_slots_for_intent,
    )
    from intent_slot.schemas import IntentSlotResult
    from intent_slot.slot_rules import extract_date, extract_location, extract_time, is_today_like
    from dialect_normalizer import clean_reminder_content, infer_text_emotion, normalize_sichuan_text
    from state import ChatState
    from timing import _strip_node_timings, build_timing_markdown, merge_chat_state_timings, timing_chunk, timing_chunk_elapsed

try:
    from record.logging_utils import logger, write_memory_retrieval_log, write_node_timing_trace, write_search_trace
except Exception:
    from logging_utils import logger, write_memory_retrieval_log, write_node_timing_trace, write_search_trace
try:
    from speech_module.asr import run_asr_and_emotion_for_audio
    from speech_module.audio_utils import normalize_asr_text
    from speech_module.tts import synthesize_tts
except Exception:
    from asr import run_asr_and_emotion_for_audio
    from audio_utils import normalize_asr_text
    from tts import synthesize_tts
try:
    from tools.action_executor import ActionExecutor
    from tools.content_services import (
        build_search_context_from_tavily, build_weather_answer_from_baidu, build_weather_context_from_baidu,
        content_by_intent, fetch_baidu_weather, should_search, tavily_search,
    )
    from tools.mcp_client import MCPContentClientError, mcp_fetch_baidu_weather, mcp_tavily_search
    from tools.reminder_tool import ReminderTool, looks_like_reminder_tool_request
    from tools.react_tool_router import route_react_tool
    from tools.units import UnitsAnomalyDetector
except Exception:
    from action_executor import ActionExecutor
    from content_services import (
        build_search_context_from_tavily, build_weather_answer_from_baidu, build_weather_context_from_baidu,
        content_by_intent, fetch_baidu_weather, should_search, tavily_search,
    )
    from mcp_client import MCPContentClientError, mcp_fetch_baidu_weather, mcp_tavily_search
    from reminder_tool import ReminderTool, looks_like_reminder_tool_request
    from react_tool_router import route_react_tool
    from units import UnitsAnomalyDetector
try:
    from llm_module.llm_client import call_llm_with_retry, iter_llm_stream_token_text
    from llm_module.prompts import build_chat_prompt, emotion_support_instructions
except Exception:
    from llm_client import call_llm_with_retry, iter_llm_stream_token_text
    from prompts import build_chat_prompt, emotion_support_instructions
try:
    from digital_human_module.client import generate_digital_human
except Exception:
    from client import generate_digital_human


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(low, min(high, value))


TTS_MAX_CHARS = _int_env('CHATROBOT_TTS_MAX_CHARS', 90, 40, 220)
TTS_SEGMENT_CHARS = _int_env('CHATROBOT_TTS_SEGMENT_CHARS', 42, 18, 90)
TTS_MAX_SEGMENTS = _int_env('CHATROBOT_TTS_MAX_SEGMENTS', 2, 1, 5)
TTS_CONTINUATION_HINT = os.getenv('CHATROBOT_TTS_CONTINUATION_HINT', '').strip()
TTS_ENABLED = os.getenv('TTS_ENABLED', os.getenv('CHATROBOT_TTS_ENABLED', '1')).strip().lower() in ('1', 'true', 'yes', 'on', '开')
REACT_MAX_MEMORY_ROUNDS = _int_env('CHATROBOT_REACT_MAX_MEMORY_ROUNDS', 1, 0, 3)
REACT_MAX_TOOL_ROUNDS = _int_env('CHATROBOT_REACT_MAX_TOOL_ROUNDS', 2, 0, 4)


def _clean_text_for_tts(text: str) -> str:
    spoken = (text or '').strip()
    if not spoken:
        return ''
    spoken = re.sub(r'【系统干预】.*$', '', spoken, flags=re.S).strip()
    spoken = re.sub(r'\s+', ' ', spoken)
    return spoken


def _truncate_tts_text(text: str, max_chars: int = TTS_MAX_CHARS) -> str:
    spoken = _clean_text_for_tts(text)
    if len(spoken) <= max_chars:
        return spoken
    pieces = re.findall(r'[^。！？!?；;\n]+[。！？!?；;]?', spoken)
    kept: List[str] = []
    total = 0
    for piece in pieces:
        p = piece.strip()
        if not p:
            continue
        if total and total + len(p) > max_chars:
            break
        if not total and len(p) > max_chars:
            kept.append(p[:max_chars].rstrip('，,、；; ') + '。')
            break
        kept.append(p)
        total += len(p)
    clipped = ''.join(kept).strip() or spoken[:max_chars].rstrip('，,、；; ') + '。'
    if TTS_CONTINUATION_HINT and len(spoken) > len(clipped):
        room = max_chars - len(clipped)
        if room >= len(TTS_CONTINUATION_HINT):
            clipped += TTS_CONTINUATION_HINT
    return clipped


def _split_tts_segments(text: str, segment_chars: int = TTS_SEGMENT_CHARS, max_segments: int = TTS_MAX_SEGMENTS) -> List[str]:
    spoken = _truncate_tts_text(text)
    if not spoken:
        return []
    raw_parts = re.findall(r'[^。！？!?；;\n]+[。！？!?；;]?', spoken) or [spoken]
    segments: List[str] = []
    buf = ''
    for part in raw_parts:
        p = part.strip()
        if not p:
            continue
        if len(p) > segment_chars:
            if buf:
                segments.append(buf)
                buf = ''
            for i in range(0, len(p), segment_chars):
                chunk = p[i:i + segment_chars].strip()
                if chunk:
                    segments.append(chunk)
            continue
        if buf and len(buf) + len(p) > segment_chars:
            segments.append(buf)
            buf = p
        else:
            buf += p
    if buf:
        segments.append(buf)
    return segments[:max_segments]

class ChatGraph:
    """对齐用户 Mermaid 目标流程图：ASR → 方言归一化 → 意图+槽位 (with clarification回路) → memory_retriever / 情绪 / Units / action / MCP 汇聚到 llm决策中枢 → 回复生成 / 高风险干预 → TTS / 数字人 / memory_writer。"""

    def __init__(self) -> None:
        self._dashscope_intent_slots = DashScopeStructuredIntentSlots()
        self._slot = SlotExtractor()
        if not DASHSCOPE_API_KEY:
            logger.warning(
                'DASHSCOPE_API_KEY is empty; intent+slots will use deterministic fallback until a key is set'
            )
        logger.info('intent+slots backend: dashscope model=%s', INTENT_LLM_MODEL)
        self._clarification = ClarificationService()
        self._units_detector = UnitsAnomalyDetector()
        self._reminder_tool = ReminderTool()
        self._action_executor = ActionExecutor(reminder_tool=self._reminder_tool)
        self._reminder_startup_checked_sessions: set[str] = set()
        self._session_memory: Dict[str, List[str]] = {}
        self._pending_clarifications: Dict[str, Dict[str, Any]] = {}
        self._default_city = os.getenv('DEFAULT_CITY', '上海')
        self._memory_manager = None
        self._memory_manager_status: Dict[str, Any] = {'available': False, 'initializing': False, 'error': ''}
        self._memory_manager_lock = threading.Lock()
        self._memory_retry_min_interval_sec = 5.0
        self._memory_last_retry_monotonic = 0.0
        if MemoryManager is None:
            logger.error('memory manager import failed; long-term memory disabled')
        else:
            if MEMORY_INIT_ASYNC:
                self._memory_manager_status = {'available': False, 'initializing': True, 'error': ''}
                threading.Thread(target=self._init_memory_manager, daemon=True).start()
            else:
                self._init_memory_manager()
        self._app = self._build_graph()

    def _init_memory_manager(self) -> None:
        self._ensure_memory_manager_ready(force_retry=True)

    def _ensure_memory_manager_ready(self, *, force_retry: bool = False) -> None:
        """延迟初始化/失败后重试长期记忆管理器，不改变图结构，只增强节点内部健壮性。"""
        if MemoryManager is None:
            return
        manager = self._memory_manager
        if manager is not None and getattr(manager, 'available', False):
            self._memory_manager_status = manager.status()
            self._memory_manager_status['initializing'] = False
            return

        now = time.monotonic()
        if not force_retry and now - self._memory_last_retry_monotonic < self._memory_retry_min_interval_sec:
            return
        if not self._memory_manager_lock.acquire(blocking=False):
            return
        try:
            self._memory_last_retry_monotonic = now
            self._memory_manager_status = {'available': False, 'initializing': True, 'error': ''}
            manager = MemoryManager()
            self._memory_manager = manager
            self._memory_manager_status = manager.status()
            self._memory_manager_status['initializing'] = False
            logger.info('memory manager status=%s', self._memory_manager_status)
        except Exception as e:
            self._memory_manager = None
            self._memory_manager_status = {'available': False, 'initializing': False, 'error': str(e)}
            logger.exception('memory manager init failed; long-term memory disabled: %s', e)
        finally:
            self._memory_manager_lock.release()

    def _get_memory_manager(self, *, force_retry: bool = False):
        self._ensure_memory_manager_ready(force_retry=force_retry)
        manager = self._memory_manager
        if manager is None or not getattr(manager, 'available', False):
            return None
        return manager

    def _write_memory_maybe_async(self, session_id: str, user_text: str, assistant_text: str) -> None:
        """原流程中的写入记忆：作为现有写入路径内部实现，不新增 LangGraph 节点。"""
        manager = self._get_memory_manager(force_retry=True)
        if manager is None:
            return

        if MEM0_WRITE_ASYNC:

            def _run() -> None:
                try:
                    manager.add_from_dialogue(session_id, user_text, assistant_text)
                except Exception as e:
                    logger.exception('memory async write failed session=%s: %s', session_id, e)

            threading.Thread(target=_run, daemon=True).start()
        else:
            try:
                manager.add_from_dialogue(session_id, user_text, assistant_text)
            except Exception as e:
                logger.exception('memory write failed session=%s: %s', session_id, e)

    def _node_timed(self, name: str, fn, state: ChatState) -> ChatState:
        """包装图节点：记录该节点 wall time（毫秒），经 operator.add 合并。"""
        t0 = time.perf_counter()
        out = fn(state)
        chunk = timing_chunk(name, t0)
        return {**_strip_node_timings(dict(out)), 'node_timings': chunk}

    def _asr_node(self, state: ChatState) -> ChatState:
        """显式 ASR 节点：文本请求直通，音频请求在图内完成 ASR 与情绪预设。"""
        if state.get('input_mode') != 'audio':
            state.setdefault('raw_user_text', state.get('user_text', ''))
            state['asr_text'] = state.get('user_text', '')
            return state

        audio_bytes = state.get('audio_bytes') or b''
        if not audio_bytes:
            state['user_text'] = 'ASR接口异常：empty_audio'
            state['asr_error'] = 'empty_audio'
            return state

        ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
            audio_bytes,
            CHAT_AUDIO_ASR_EMOTION_PARALLEL,
            state.get('audio_filename') or None,
            state.get('audio_content_type') or None,
        )
        state['emotion_preset'] = emotion_preset or ''
        state['node_timings'] = list(state.get('node_timings') or []) + list(asr_emo_chunks)
        if ok_asr:
            state['user_text'] = raw_text or ''
            state['raw_user_text'] = raw_text or ''
            state['asr_text'] = raw_text or ''
            state['asr_error'] = ''
        else:
            state['user_text'] = '我这边暂时没有听清，请再说一遍。'
            state['raw_user_text'] = ''
            state['asr_error'] = err_detail or 'unknown'
        return state

    def _build_graph(self):
        """Final ReACT graph from final_ReACT.png.

        ASR/dialect/emotion/UniTS remain explicit perception nodes. The former
        fixed intent->memory path is now owned by llm_decision_center, which
        conditionally loops through memory and tool result injection before
        response generation.
        """
        workflow = StateGraph(ChatState)

        workflow.add_node('asr', self._asr_node)
        workflow.add_node('dialect_normalizer', lambda s: self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        workflow.add_node('emotion', lambda s: self._node_timed('emotion', self._emotion_node, s))
        workflow.add_node('units', lambda s: self._node_timed('units_anomaly_detection', self._units_node, s))
        workflow.add_node('llm_decision_center', lambda s: self._node_timed('llm_decision_center', self._llm_decision_center_node, s))
        workflow.add_node('completeness_judge', lambda s: self._node_timed('completeness_judge', self._completeness_judge_node, s))
        workflow.add_node('clarification', lambda s: self._node_timed('clarification', self._clarify_node, s))
        workflow.add_node('memory_need_judge', lambda s: self._node_timed('memory_need_judge', self._memory_need_judge_node, s))
        workflow.add_node('memory_retriever', lambda s: self._node_timed('memory_retriever', self._memory_retriever_node, s))
        workflow.add_node('memory_result_injection', lambda s: self._node_timed('memory_result_injection', self._memory_result_injection_node, s))
        workflow.add_node('external_tool_need_judge', lambda s: self._node_timed('external_tool_need_judge', self._external_tool_need_judge_node, s))
        workflow.add_node('tool_router', lambda s: self._node_timed('tool_router', self._tool_router_node, s))
        workflow.add_node('tool_type_judge', lambda s: self._node_timed('tool_type_judge', self._tool_type_judge_node, s))
        workflow.add_node('mcp_content_service', lambda s: self._node_timed('mcp_content_service', self._mcp_content_service_node, s))
        workflow.add_node('tavily_search', lambda s: self._node_timed('tavily_search', self._tavily_search_node, s))
        workflow.add_node('action_executor', lambda s: self._node_timed('action_executor', self._action_node, s))
        workflow.add_node('tool_result_injection', lambda s: self._node_timed('tool_result_injection', self._tool_result_injection_node, s))
        workflow.add_node('high_risk_judge', lambda s: self._node_timed('high_risk_judge', self._high_risk_judge_node, s))
        workflow.add_node('high_risk_intervention', lambda s: self._node_timed('high_risk_intervention', self._high_risk_node, s))
        workflow.add_node('response_generator', lambda s: self._node_timed('response_generator', self._response_generator_node, s))
        workflow.add_node('memory_writer', lambda s: self._node_timed('memory_writer', self._write_memory_node, s))
        workflow.add_node('tts_synthesize', lambda s: self._node_timed('tts_synthesize', self._tts_synthesize_node, s))
        workflow.add_node('voice_output', lambda s: self._node_timed('voice_output', self._voice_output_node, s))
        workflow.add_node('digital_human_http', lambda s: self._node_timed('digital_human_http', self._digital_human_http_node, s))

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
                'mcp_content': 'mcp_content_service',
                'tavily_search': 'tavily_search',
                'action_executor': 'action_executor',
                'none': 'high_risk_judge',
            },
        )
        workflow.add_edge('mcp_content_service', 'tool_result_injection')
        workflow.add_edge('tavily_search', 'tool_result_injection')
        workflow.add_edge('action_executor', 'tool_result_injection')
        workflow.add_edge('tool_result_injection', 'llm_decision_center')
        workflow.add_conditional_edges(
            'high_risk_judge',
            self._route_high_risk,
            {'high_risk': 'high_risk_intervention', 'normal': 'response_generator'},
        )
        workflow.add_edge('high_risk_intervention', 'response_generator')
        workflow.add_edge('response_generator', 'memory_writer')
        workflow.add_edge('memory_writer', 'tts_synthesize')
        workflow.add_edge('tts_synthesize', 'voice_output')
        workflow.add_edge('voice_output', 'digital_human_http')
        workflow.add_edge('digital_human_http', END)

        return workflow.compile()

    def _append_react_trace(self, state: ChatState, step: str, **payload: Any) -> None:
        trace = list(state.get('react_trace') or [])
        trace.append({'step': step, **payload})
        state['react_trace'] = trace[-40:]

    def _llm_decision_center_node(self, state: ChatState) -> ChatState:
        """Unified ReACT decision center.

        The deployed LLM prompt can be remote, but this node also has a
        deterministic fallback so tests and offline deployments still exercise
        the final ReACT graph: intent/slots, completeness, memory/tool need,
        high-risk priority, and response plan are all emitted as structured
        decision_result.
        """
        if not state.get('last_intent_result'):
            state = self._intent_slot_node(state)

        text = state.get('normalized_text') or state.get('user_text') or ''
        memory_rounds = int(state.get('memory_rounds') or 0)
        tool_rounds = int(state.get('tool_rounds') or 0)
        high_risk, risk_reason = self._detect_high_risk(state, text)
        if high_risk:
            state['risk_level'] = 'high'
            state['risk_reason'] = risk_reason
            state['high_risk_triggered'] = True
        else:
            state['risk_reason'] = state.get('risk_reason', '')

        reminder_tool_candidate = looks_like_reminder_tool_request(text) or state.get('intent') == 'reminder_create'
        is_complete = True if reminder_tool_candidate else not bool(state.get('missing_slots'))
        need_memory = (
            not high_risk
            and is_complete
            and memory_rounds < REACT_MAX_MEMORY_ROUNDS
            and not state.get('memory_results')
            and self._should_retrieve_memory(text)
        )
        need_tool = (
            not high_risk
            and is_complete
            and not need_memory
            and not self._should_retrieve_memory(text)
            and tool_rounds < REACT_MAX_TOOL_ROUNDS
            and not state.get('tool_results')
            and self._should_use_external_tool(text, state)
        )
        if high_risk:
            next_action = 'high_risk'
        elif not is_complete:
            next_action = 'clarify'
        elif need_memory:
            next_action = 'retrieve_memory'
        elif need_tool:
            next_action = 'use_tool'
        else:
            next_action = 'respond'

        decision = {
            'normalized_text': text,
            'intent': state.get('intent', 'chat'),
            'slots': state.get('slots', {}),
            'is_complete': is_complete,
            'clarification_question': state.get('clarification_question', ''),
            'need_memory': need_memory,
            'memory_query': self._build_memory_query(text, state),
            'need_tool': need_tool,
            'tool_hint': self._build_tool_hint(text, state),
            'risk_level': state.get('risk_level', 'normal'),
            'risk_reason': risk_reason,
            'next_action': next_action,
            'response_plan': self._build_response_plan(state, next_action),
            'memory_rounds': memory_rounds,
            'tool_rounds': tool_rounds,
        }
        state['decision_result'] = decision
        state['is_complete'] = is_complete
        state['need_memory'] = need_memory
        state['memory_query'] = decision['memory_query']
        state['need_tool'] = need_tool
        state['response_plan'] = decision['response_plan']
        self._append_react_trace(
            state,
            'llm_decision',
            next_action=next_action,
            need_memory=need_memory,
            need_tool=need_tool,
            risk_level=state.get('risk_level', 'normal'),
            is_complete=is_complete,
        )
        logger.info('llm_decision_center session=%s decision=%s', state.get('session_id'), json.dumps(decision, ensure_ascii=False))
        return state

    def _completeness_judge_node(self, state: ChatState) -> ChatState:
        state['is_complete'] = bool((state.get('decision_result') or {}).get('is_complete', state.get('is_complete', True)))
        self._append_react_trace(state, 'completeness_judge', is_complete=state['is_complete'])
        return state

    def _memory_need_judge_node(self, state: ChatState) -> ChatState:
        need = bool((state.get('decision_result') or {}).get('need_memory') and int(state.get('memory_rounds') or 0) < REACT_MAX_MEMORY_ROUNDS)
        state['need_memory'] = need
        self._append_react_trace(state, 'memory_need_judge', need_memory=need, memory_query=state.get('memory_query', ''))
        return state

    def _memory_result_injection_node(self, state: ChatState) -> ChatState:
        results = state.get('memory_results') or {
            'ok': True,
            'items': state.get('memory_retrieved') or [],
            'summary': state.get('memory_context') or '',
        }
        state['memory_results'] = results
        state['memory_rounds'] = int(state.get('memory_rounds') or 0) + 1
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
        state['need_tool'] = need
        self._append_react_trace(state, 'external_tool_need_judge', need_tool=need)
        return state

    def _tool_router_node(self, state: ChatState) -> ChatState:
        plan = route_react_tool(state)
        state['tool_plan'] = plan
        state['tool_type'] = str(plan.get('tool_type') or 'none')
        state['tool_name'] = str(plan.get('tool_name') or '')
        state['tool_query'] = str(plan.get('query') or '')
        self._append_react_trace(
            state,
            'tool_router',
            tool_type=state['tool_type'],
            tool_name=state['tool_name'],
            query=state['tool_query'],
            reason=plan.get('reason', ''),
        )
        logger.info('tool_router session=%s plan=%s', state.get('session_id'), json.dumps(plan, ensure_ascii=False))
        return state

    def _tool_type_judge_node(self, state: ChatState) -> ChatState:
        self._append_react_trace(state, 'tool_type_judge', tool_type=state.get('tool_type', 'none'))
        return state

    def _mcp_content_service_node(self, state: ChatState) -> ChatState:
        plan = state.get('tool_plan') or {}
        query = str(plan.get('query') or state.get('normalized_text') or state.get('user_text') or '')
        content_type = str(plan.get('content_type') or '').strip()
        try:
            data = content_by_intent(
                str(plan.get('intent') or state.get('intent') or 'content_request'),
                query,
                {'content_type': content_type, **dict(state.get('slots') or {})},
            )
            context = build_search_context_from_tavily(data)
            state['mcp_context'] = context
            state['tool_results'] = {
                'ok': bool(data.get('ok', True)),
                'tool_type': 'mcp_content',
                'tool_name': plan.get('tool_name') or 'content.service',
                'query': query,
                'content_type': content_type,
                'data': data,
                'summary': context,
            }
        except Exception as e:
            state['tool_results'] = {'ok': False, 'tool_type': 'mcp_content', 'query': query, 'error': str(e), 'summary': ''}
            state.setdefault('errors', []).append({'step': 'mcp_content_service', 'error': str(e)})
        self._append_react_trace(state, 'mcp_content_service', status='ok' if state['tool_results'].get('ok') else 'failed')
        return state

    def _tavily_search_node(self, state: ChatState) -> ChatState:
        plan = state.get('tool_plan') or {}
        query = str(plan.get('query') or state.get('normalized_text') or state.get('user_text') or '')
        if not os.getenv('TAVILY_API_KEY', '').strip():
            result = {
                'ok': False,
                'provider': 'tavily',
                'query': query,
                'answer': '',
                'results': [],
                'error': 'TAVILY_API_KEY missing',
            }
        else:
            result = tavily_search(query, state.get('session_id', ''), state.get('user_text', ''))
        context = build_search_context_from_tavily(result)
        state['search_context'] = context
        state['tool_results'] = {
            'ok': bool(result.get('ok') and (result.get('answer') or result.get('results'))),
            'tool_type': 'tavily_search',
            'tool_name': 'tavily.search',
            'query': query,
            'data': result,
            'summary': context,
            'error': result.get('error', ''),
        }
        self._append_react_trace(
            state,
            'tavily_search',
            status='ok' if state['tool_results']['ok'] else 'failed',
            query=query,
            error=state['tool_results'].get('error', ''),
        )
        return state

    def _tool_result_injection_node(self, state: ChatState) -> ChatState:
        state['tool_rounds'] = int(state.get('tool_rounds') or 0) + 1
        state['need_tool'] = False
        result = state.get('tool_results') or {}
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
            state['risk_reason'] = reason
            state['high_risk_triggered'] = True
        self._append_react_trace(state, 'high_risk_judge', risk_level=state.get('risk_level', 'normal'), reason=state.get('risk_reason', ''))
        return state

    def _route_after_decision_center(self, state: ChatState) -> str:
        if (state.get('decision_result') or {}).get('next_action') == 'high_risk':
            return 'high_risk'
        return 'continue'

    def _route_after_completeness(self, state: ChatState) -> str:
        return 'complete' if state.get('is_complete', True) else 'clarify'

    def _route_after_memory_need(self, state: ChatState) -> str:
        return 'retrieve_memory' if state.get('need_memory') else 'skip_memory'

    def _route_after_tool_need(self, state: ChatState) -> str:
        return 'use_tool' if state.get('need_tool') else 'skip_tool'

    def _route_after_tool_type(self, state: ChatState) -> str:
        tool_type = str(state.get('tool_type') or 'none')
        if tool_type in {'mcp_content', 'tavily_search', 'action_executor'}:
            return tool_type
        return 'none'

    @staticmethod
    def _detect_high_risk(state: ChatState, text: str) -> tuple[bool, str]:
        joined = ' '.join([
            text or '',
            str(state.get('raw_user_text') or ''),
            json.dumps(state.get('units_result') or {}, ensure_ascii=False),
        ])
        severe = [
            '胸口痛', '胸口疼', '胸口很痛', '胸口闷', '喘不过气', '呼吸困难',
            '摔倒', '摔倒了', '站不起来', '失去意识', '剧烈头痛', '想自杀', '不想活了',
            '救命', '喊120', '心率异常', '呼吸异常', '体温异常',
        ]
        for keyword in severe:
            if keyword in joined:
                return True, f'text_keyword:{keyword}'
        risk = str(state.get('risk_level') or '').lower()
        if risk in {'high', 'critical', 'emergency'}:
            return True, f'state_risk:{risk}'
        units = state.get('units_result') or {}
        sensor_risk = str(
            (((units.get('sensor_risk_context') or {}).get('final_sensor_risk') or {}).get('risk_level'))
            or units.get('risk_level')
            or ''
        ).lower()
        if sensor_risk in {'high', 'critical', 'emergency'}:
            return True, f'units_risk:{sensor_risk}'
        alerts = state.get('units_alerts') or []
        if any(str((a or {}).get('severity', '')).lower() in {'high', 'critical'} if isinstance(a, dict) else 'critical' in str(a).lower() for a in alerts):
            return True, 'units_alerts:high'
        return False, ''

    @staticmethod
    def _should_retrieve_memory(text: str) -> bool:
        hints = (
            '你还记得', '你记得', '我之前说过', '上次', '之前那个', '按之前', '我的喜好',
            '我喜欢什么', '我喜欢的', '我不喜欢', '我家人', '我女儿', '我儿子',
            '我老伴', '我的习惯', '我平时', '我的药', '吃什么药', '历史', '过去',
        )
        return any(h in (text or '') for h in hints)

    @staticmethod
    def _should_use_external_tool(text: str, state: ChatState) -> bool:
        if bool((state.get('decision_result') or {}).get('need_tool')):
            return True
        if looks_like_reminder_tool_request(text) or state.get('intent') == 'reminder_create':
            return True
        realtime = (
            '今年', '去年', '最近', '最新', '现在', '新闻', '冠军', '比赛',
            '排名', '政策', '养老金', '开门', '营业', '附近', '医院', '斯诺克', '世锦赛', '澳网',
        )
        content = (
            '防诈骗', '反诈', '故事', '龙门阵', '笑话', '音乐', '天气', '气温', '健康科普',
            '节日', '农历', '空气质量', '生活建议', '家属留言',
        )
        action = ('提醒我', '帮我提醒', '设个提醒', '创建提醒', '播放', '通知家属', '联系家属')
        return any(h in (text or '') for h in realtime + content + action)

    @staticmethod
    def _build_memory_query(text: str, state: ChatState) -> str:
        focus = ChatGraph._detect_memory_focus(text)
        if focus:
            return f'{text} {focus}'
        return text

    @staticmethod
    def _build_tool_hint(text: str, state: ChatState) -> str:
        if any(k in (text or '') for k in ('今年', '去年', '最近', '最新', '冠军', '比赛', '排名', '政策', '新闻', '澳网', '斯诺克')):
            return 'tavily_search'
        if any(k in (text or '') for k in ('防诈骗', '故事', '笑话', '音乐', '天气', '健康科普', '附近')):
            return 'mcp_content'
        if looks_like_reminder_tool_request(text):
            return 'action_executor'
        if any(k in (text or '') for k in ('提醒我', '通知家属', '播放')):
            return 'action_executor'
        return ''

    @staticmethod
    def _build_response_plan(state: ChatState, next_action: str) -> str:
        plans = {
            'high_risk': '先安抚用户，建议停止活动并坐下/躺下，提醒拨打急救电话或联系家属/护理中心。',
            'clarify': '提出一个简短澄清问题，等待用户补充。',
            'retrieve_memory': '先检索长期/短期记忆，再回到决策中心。',
            'use_tool': '先调用外部工具，再回填结果并生成自然回复。',
            'respond': '结合文本、情绪、UniTS、记忆和工具结果生成可播报回复。',
        }
        return plans.get(next_action, plans['respond'])

    def _emotion_node(self, state: ChatState) -> ChatState:
        """写入 state['emotion']：SenseVoice 预设 + 明确文本情绪词兜底。"""
        preset = (state.get('emotion_preset') or '').strip()
        if preset in ('neutral', 'negative', 'positive', 'curious'):
            base = preset
        else:
            base = 'neutral'
        text = ' '.join([
            str(state.get('raw_user_text') or ''),
            str(state.get('normalized_text') or state.get('user_text') or ''),
        ])
        state['emotion'] = infer_text_emotion(text, base)
        if state['emotion'] != base:
            source = 'text_lexicon'
        elif preset in ('neutral', 'negative', 'positive', 'curious'):
            source = 'sensevoice_preset'
        else:
            source = 'default_neutral'
        state['emotion_result'] = {'emotion': state['emotion'], 'source': source, 'preset': base}
        return state

    def _intent_slot_node(self, state: ChatState) -> ChatState:
        """意图 + 槽位：基于 normalized_text，支持澄清轮 pending intent/slots 合并。"""
        session_id = state.get('session_id', 'default')
        raw_user_text = state.get('raw_user_text') or state.get('user_text', '')
        text = state.get('normalized_text') or state.get('user_text', '')
        pending = self._pending_clarifications.get(session_id) or (
            {
                'intent': state.get('pending_intent'),
                'slots': state.get('pending_slots') or {},
                'missing_slots': state.get('pending_missing_slots') or [],
            }
            if state.get('pending_intent') and state.get('pending_missing_slots')
            else None
        )
        logger.info(
            'intent_slot start session=%s raw_user_text=%s normalized_text=%s pending_intent=%s',
            session_id,
            (raw_user_text or '')[:160],
            (text or '')[:160],
            (pending or {}).get('intent'),
        )

        if pending:
            raw = text or ''
            t = raw.lower()
            if any(k in t for k in _EMERGENCY_KEYWORDS) and not _is_helper_self_intro(raw):
                result = self._coerce_intent_result(
                    ('emergency_detection', {'emergency_type': self._first_text_keyword(raw, list(_EMERGENCY_KEYWORDS)) or raw[:30], 'symptom': raw[:80]}),
                    raw_user_text,
                    text,
                )
            else:
                intent = normalize_intent_name(pending.get('intent', 'chat'))
                merged_slots = normalize_slots_for_intent(intent, pending.get('slots', {}), keep_nulls=True)
                new_slots = self._dashscope_intent_slots.extract_clarification_slots(
                    intent, pending.get('missing_slots') or [], text
                )
                if not new_slots:
                    new_slots = self._rescue_clarification_slots(intent, pending.get('missing_slots') or [], text)
                for k, v in new_slots.items():
                    if v and str(v).strip():
                        merged_slots[k] = str(v).strip()[:500]
                slots = normalize_slots_for_intent(intent, merged_slots, keep_nulls=True)
                if intent == 'query_weather' and not slots.get('location'):
                    city = self._resolve_city_from_followup(session_id, text)
                    if city:
                        slots['location'] = city
                result = self._coerce_intent_result((intent, slots), raw_user_text, text)
        else:
            try:
                extracted = self._dashscope_intent_slots.extract(text, raw_user_text)
            except TypeError:
                extracted = self._dashscope_intent_slots.extract(text)
            result = self._coerce_intent_result(extracted, raw_user_text, text)

        intent = result.intent.value if hasattr(result.intent, 'value') else str(result.intent)
        slots = normalize_slots_for_intent(intent, result.slots, keep_nulls=True)
        slots = self._rescue_obvious_slots(intent, slots, text)
        missing = check_missing_slots(intent, slots)
        need_clarification = bool(missing or (intent == 'unknown' and result.need_clarification))
        clarification_question = self._clarification.make_question(intent, missing) if missing else None
        state['slots'] = slots
        state['intent'] = intent
        state['intent_confidence'] = float(result.confidence)
        state['missing_slots'] = missing
        state['need_clarification'] = need_clarification
        state['clarification_question'] = clarification_question or (result.clarification_question or '')
        state['last_intent_result'] = {
            'intent': intent,
            'confidence': float(result.confidence),
            'slots': slots,
            'missing_slots': list(missing),
            'need_clarification': need_clarification,
            'clarification_question': state['clarification_question'] or None,
            'raw_user_text': raw_user_text,
            'normalized_text': text,
            'reasoning_summary': result.reasoning_summary,
        }
        if missing:
            self._pending_clarifications[session_id] = {
                'intent': intent,
                'slots': dict(slots),
                'missing_slots': list(missing),
            }
            state['pending_intent'] = intent
            state['pending_slots'] = dict(slots)
            state['pending_missing_slots'] = list(missing)
            logger.info('intent_slot pending write session=%s intent=%s missing=%s slots=%s', session_id, intent, missing, slots)
        else:
            self._pending_clarifications.pop(session_id, None)
            state['pending_intent'] = ''
            state['pending_slots'] = {}
            state['pending_missing_slots'] = []
            logger.info('intent_slot pending cleared session=%s intent=%s', session_id, intent)
        logger.info(
            'intent_slot parsed session=%s intent=%s confidence=%.2f slots=%s missing_slots=%s need_clarification=%s clarification_question=%s route=%s',
            session_id,
            intent,
            float(result.confidence),
            slots,
            missing,
            need_clarification,
            state.get('clarification_question') or None,
            'clarification' if need_clarification else 'memory_retriever',
        )
        return state

    @staticmethod
    def _first_text_keyword(text: str, keywords: List[str]) -> str:
        for keyword in keywords:
            if keyword and keyword in (text or ''):
                return keyword
        return ''

    def _coerce_intent_result(self, extracted: Any, raw_user_text: str, normalized_text: str) -> IntentSlotResult:
        """Accept the new IntentSlotResult and old (intent, slots) test doubles."""
        if isinstance(extracted, IntentSlotResult):
            return extracted
        intent = 'unknown'
        slots: Dict[str, Any] = {}
        confidence = 0.72
        summary = '兼容旧式意图槽位结果'
        if isinstance(extracted, tuple) and len(extracted) >= 2:
            intent = str(extracted[0] or 'unknown')
            slots = dict(extracted[1] or {}) if isinstance(extracted[1], dict) else {}
        elif isinstance(extracted, dict):
            intent = str(extracted.get('intent') or 'unknown')
            slots = dict(extracted.get('slots') or {}) if isinstance(extracted.get('slots'), dict) else {}
            confidence = float(extracted.get('confidence') or confidence)
            summary = str(extracted.get('reasoning_summary') or summary)
        normalized_intent = normalize_intent_name(intent)
        normalized_slots = normalize_slots_for_intent(normalized_intent, slots, keep_nulls=True)
        return IntentSlotResult(
            intent=normalized_intent,
            confidence=confidence,
            slots=normalized_slots,
            raw_user_text=raw_user_text or '',
            normalized_text=normalized_text or '',
            reasoning_summary=summary,
        )

    @staticmethod
    def _extract_simple_date(text: str) -> str:
        return extract_date(text) or ''

    @staticmethod
    def _extract_simple_location(text: str) -> str:
        return extract_location(text) or ''

    @staticmethod
    def _extract_simple_time(text: str) -> str:
        return extract_time(text) or ''

    def _rescue_obvious_slots(self, intent: str, slots: Dict[str, Any], text: str) -> Dict[str, Any]:
        out = normalize_slots_for_intent(intent, slots, keep_nulls=True)
        text = normalize_sichuan_text(text or '')
        if intent == 'query_weather':
            if not out.get('location'):
                location = self._extract_simple_location(text)
                if location:
                    out['location'] = location
            if not out.get('date'):
                date = self._extract_simple_date(text)
                if date:
                    out['date'] = date
        if intent == 'set_reminder':
            if not out.get('time'):
                time_value = self._extract_simple_time(text)
                if time_value:
                    out['time'] = time_value
            if not out.get('reminder_content') and '提醒' in (text or ''):
                content = clean_reminder_content(text or '', str(out['time']) if out.get('time') else None)
                if content and content not in {'一下', '一下子', '下'}:
                    out['reminder_content'] = content
            elif out.get('reminder_content'):
                cleaned = clean_reminder_content(str(out.get('reminder_content') or ''), str(out['time']) if out.get('time') else None)
                if cleaned:
                    out['reminder_content'] = cleaned
        if intent == 'contact_family' and not out.get('contact_person'):
            person = self._first_text_keyword(text, ['儿子', '女儿', '老伴', '妈妈', '爸爸', '家里人', '家人'])
            if person:
                out['contact_person'] = person
        if intent == 'emergency_detection':
            if not out.get('emergency_type'):
                emergency_type = self._first_text_keyword(text, list(_EMERGENCY_KEYWORDS))
                if emergency_type:
                    out['emergency_type'] = emergency_type
            if not out.get('symptom') and out.get('emergency_type'):
                out['symptom'] = (text or '')[:80]
        return out

    def _rescue_clarification_slots(self, intent: str, missing_slots: List[str], text: str) -> Dict[str, Any]:
        slots: Dict[str, Any] = {}
        text = normalize_sichuan_text(text or '')
        if intent == 'query_weather':
            if 'location' in missing_slots:
                location = self._extract_simple_location(text)
                if location:
                    slots['location'] = location
            if 'date' in missing_slots:
                date = self._extract_simple_date(text)
                if date:
                    slots['date'] = date
        elif intent == 'set_reminder':
            if 'time' in missing_slots:
                time_value = self._extract_simple_time(text)
                if time_value:
                    slots['time'] = time_value
            if 'reminder_content' in missing_slots:
                content = clean_reminder_content(text or '', str(slots['time']) if slots.get('time') else None)
                if content:
                    slots['reminder_content'] = content
        return normalize_slots_for_intent(intent, slots)

    def _route_after_slot(self, state: ChatState) -> str:
        """Updated to support target Mermaid: after intent_slot, go to clarify or memory_retriever (for convergence to llm决策中枢)."""
        if state.get('need_clarification', False):
            logger.info('intent_slot route session=%s -> clarification', state.get('session_id'))
            return 'clarify'
        logger.info('intent_slot route session=%s -> memory_retriever', state.get('session_id'))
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
        state['assistant_response'] = state['response']
        state['final_response'] = state['response']
        # For loop support in Mermaid (F --> D)
        if state.get('missing_slots'):
            state['need_clarification'] = True
        else:
            state['need_clarification'] = False
        return state

    def _dialect_normalizer_node(self, state: ChatState) -> ChatState:
        """C: 方言归一化 + 口语修正，作为显式主链节点执行。"""
        text = state.get('user_text', '')
        state['raw_user_text'] = state.get('raw_user_text') or text
        state['normalized_text'] = normalize_sichuan_text(normalize_asr_text(text))
        if state.get('normalized_text'):
            state['user_text'] = state['normalized_text']
        return state

    def _memory_retriever_node(self, state: ChatState) -> ChatState:
        """Optional memory_retriever selected by the ReACT decision center."""
        session_id = state['session_id']
        user_id = state.get('user_id') or session_id
        query = state.get('memory_query') or state.get('normalized_text') or state.get('user_text', '')
        short_memory = self._session_memory.get(session_id, [])
        focus = self._detect_memory_focus(query)
        try:
            memory_items = self._retrieve_long_term_memory_items(
                user_id=user_id,
                query_text=query,
                focus=focus,
                top_k=MEMORY_TOP_K,
            )
            state['memory_focus'] = focus
            state['long_term_memory'] = self._build_long_term_memory_context_from_items(memory_items)
            state['memory_retrieved'] = self._compose_memory_window(
                user_id,
                query,
                short_memory,
                trace_phase='memory_retriever',
                long_term_items=memory_items,
            )
            state['memory'] = state['memory_retrieved']
            state['memory_context'] = '\n'.join(state.get('memory_retrieved') or [])
            state['memory_results'] = {
                'ok': True,
                'query': query,
                'focus': focus,
                'items': list(state.get('memory_retrieved') or []),
                'summary': state.get('memory_context', ''),
            }
            self._append_react_trace(state, 'memory_retriever', query=query, result_count=len(state['memory_results']['items']))
        except Exception as e:
            logger.exception('react memory_retriever failed session=%s query=%s: %s', session_id, query, e)
            state['memory_results'] = {'ok': False, 'query': query, 'focus': focus, 'items': [], 'summary': '', 'error': str(e)}
            state.setdefault('errors', []).append({'step': 'memory_retriever', 'error': str(e)})
            self._append_react_trace(state, 'memory_retriever', query=query, status='failed')
        return state

    def _mcp_content_node(self, state: ChatState) -> ChatState:
        """N: MCP内容服务，显式承接内容查询，不再折叠进 llm hub。"""
        session_id = state['session_id']
        user_text = state.get('user_text', '')
        query = state.get('normalized_text') or user_text
        intent = state.get('intent', 'chat')
        slots = state.get('slots', {})
        action_type = str((state.get('action_plan') or {}).get('action_type') or '')
        state['mcp_context'] = ''
        state['search_context'] = ''
        state['weather_data'] = {}

        weather_location = slots.get('location') or slots.get('city')
        if intent in ('query_weather', 'weather_query') and weather_location:
            requested_date = slots.get('date')
            if is_today_like(requested_date):
                try:
                    weather_data = mcp_fetch_baidu_weather(weather_location, session_id=session_id, user_text=query)
                except MCPContentClientError as e:
                    logger.warning('mcp content.weather failed; fallback direct weather session=%s err=%s', session_id, e)
                    weather_data = fetch_baidu_weather(weather_location, session_id=session_id, user_text=query)
                state['weather_data'] = weather_data
                search_context = build_weather_context_from_baidu(weather_data)
            else:
                weather_query = f'{weather_location} {requested_date} 天气'
                try:
                    data = mcp_tavily_search(weather_query, session_id, user_text)
                except MCPContentClientError as e:
                    logger.warning('mcp content.weather future-date search failed; fallback direct tavily session=%s err=%s', session_id, e)
                    data = tavily_search(weather_query, session_id, user_text)
                search_context = build_search_context_from_tavily(data)
            state['search_context'] = search_context
            state['mcp_context'] = search_context
            return state

        if action_type == 'mcp_content_service':
            try:
                data = mcp_tavily_search(query, session_id, user_text)
            except MCPContentClientError as e:
                logger.warning('mcp content.search failed; fallback direct tavily session=%s err=%s', session_id, e)
                data = tavily_search(query, session_id, user_text)
            search_context = build_search_context_from_tavily(data)
            state['search_context'] = search_context
            state['mcp_context'] = search_context
        return state

    def _llm_decision_hub_node(self, state: ChatState) -> ChatState:
        """J: llm决策中枢，只做汇聚和决策，不再在内部旁路回复或写记忆。"""
        clock = format_clock_context()
        user_text = state.get('user_text', '')
        effective_user_text = state.get('normalized_text') or user_text
        prompt = self._build_prompt(
            state,
            clock,
            state.get('search_context', ''),
            user_text,
            effective_user_text,
        )
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(prompt)
        llm_chunk = timing_chunk('respond.llm', t0)  # keep for timing compatibility
        state['response_draft'] = answer
        state['assistant_response'] = answer
        state['decision_result'] = {
            'response_draft': answer,
            'intent': state.get('intent', ''),
            'slots': state.get('slots', {}),
            'memory_context': state.get('memory_context', ''),
            'emotion_result': state.get('emotion_result', {}),
            'units_result': state.get('units_result', {}),
        }
        if state.get('search_context'):
            prompt_snip = prompt[:6000] + ('\n...[prompt truncated]' if len(prompt) > 6000 else '')
            write_search_trace(
                f"[session] {state['session_id']}\n[user] {user_text}\n"
                f"[effective_user] {effective_user_text}\n"
                f"[LLM] {llm_meta}\n"
                f"[LLM PROMPT]\n{prompt_snip}\n"
                f"[LLM RESPONSE]\n{answer[:4000]}{'...[truncated]' if len(answer)>4000 else ''}\n"
            )
        return {**_strip_node_timings(dict(state)), 'node_timings': llm_chunk}

    def _response_generator_node(self, state: ChatState) -> ChatState:
        """O: Response generation after ReACT loops have settled."""
        if not state.get('response_draft'):
            if (state.get('tool_results') or {}).get('ok') is False:
                state['response_draft'] = self._fallback_response_text(state)
            elif (
                (state.get('tool_results') or {}).get('tool_type') == 'action_executor'
                and ((state.get('tool_results') or {}).get('data') or {}).get('action_type') == 'mcp_reminder'
            ):
                data = ((state.get('tool_results') or {}).get('data') or {})
                answer = str(data.get('message_hint') or data.get('result') or '').strip()
                if answer:
                    state['response_draft'] = answer
            elif (state.get('tool_results') or {}).get('tool_type') == 'mcp_content':
                data = (state.get('tool_results') or {}).get('data') or {}
                answer = str(data.get('answer') or '').strip()
                if answer:
                    state['response_draft'] = answer
            elif state.get('memory_results') and not (state.get('memory_results') or {}).get('items') and self._should_retrieve_memory(state.get('normalized_text') or state.get('user_text') or ''):
                state['response_draft'] = self._fallback_response_text(state)
        if not state.get('response_draft'):
            clock = format_clock_context()
            prompt = self._build_prompt(
                state,
                clock,
                state.get('search_context', '') or state.get('mcp_context', ''),
                state.get('user_text', ''),
                state.get('normalized_text') or state.get('user_text', ''),
            )
            if state.get('high_risk_triggered') or state.get('high_risk_intervention'):
                prompt += '\n当前已触发高风险流程，请优先输出安抚、停止活动、坐下或躺下、联系家属/护理中心或120的简短回复。'
            if (state.get('tool_results') or {}).get('ok') is False:
                prompt += '\n外部工具失败或无可靠结果，请诚实说明暂时无法获取最新信息，不要编造。'
            if state.get('need_memory') is False and state.get('memory_results') and not (state.get('memory_results') or {}).get('items'):
                prompt += '\n记忆检索为空，请自然说明目前没有找到相关记忆，不要编造用户偏好。'
            try:
                t0 = time.perf_counter()
                answer, llm_meta = call_llm_with_retry(prompt)
                state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk('response_generator.llm', t0)
                state['response_draft'] = answer
                state['decision_result'] = {
                    **dict(state.get('decision_result') or {}),
                    'llm_meta': llm_meta,
                    'response_draft': answer,
                }
            except Exception as e:
                logger.exception('response generation failed session=%s: %s', state.get('session_id'), e)
                state.setdefault('errors', []).append({'step': 'response_generator', 'error': str(e)})
                state['response_draft'] = self._fallback_response_text(state)
        weather_data = state.get('weather_data') or {}
        requested_date = (state.get('slots') or {}).get('date')
        if weather_data.get('ok') and is_today_like(requested_date):
            state['response'] = build_weather_answer_from_baidu(weather_data, requested_date=requested_date) or state.get('response_draft', '')
        elif not state.get('response'):
            state['response'] = state.get('response_draft') or self._fallback_response_text(state)
        state['assistant_response'] = state.get('response', '')
        state['final_response'] = state.get('response', '')
        self._append_react_trace(state, 'response_generator', status='ok')
        return state

    @staticmethod
    def _fallback_response_text(state: ChatState) -> str:
        if state.get('high_risk_triggered') or state.get('risk_level') == 'high':
            return '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心，情况紧急就拨打120。'
        if (state.get('tool_results') or {}).get('ok') is False:
            data = (state.get('tool_results') or {}).get('data') or {}
            if data.get('action_type') == 'mcp_reminder' and data.get('message_hint'):
                return str(data.get('message_hint') or '')
            return '我这边暂时没查到可靠的最新信息，先不乱说。你可以稍后再问我一次，或者换个更具体的说法。'
        if state.get('memory_results') and not (state.get('memory_results') or {}).get('items'):
            return '我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。'
        return '我在听，你慢慢说。'

    def _high_risk_node(self, state: ChatState) -> ChatState:
        """M: 高风险干预 (通知家属/护理中心)。"""
        state['high_risk_intervention'] = True
        intervention_text = state.get('action_result', '').strip() or (
            '先不要慌，马上停下手里的事，坐下或躺下，尽量慢慢呼吸。'
            '请立刻联系家属或护理中心；如果胸闷、喘不过气、摔倒或意识不清，请马上拨打120。'
            '系统已生成通知家属/护理中心的本地记录。'
        )
        state['high_risk_notification'] = self._record_high_risk_notification(state, intervention_text)
        state['response'] = intervention_text if not state.get('response') else f"{state.get('response', '')}\n\n【系统干预】{intervention_text}".strip()
        state['assistant_response'] = state.get('response', '')
        state['final_response'] = state.get('response', '')
        self._append_react_trace(state, 'high_risk_intervention', status='ok', notification=state.get('high_risk_notification', {}))
        return state

    def _record_high_risk_notification(self, state: ChatState, intervention_text: str) -> Dict[str, Any]:
        """Persist a local high-risk alert queue entry for downstream notification workers."""
        payload: Dict[str, Any] = {
            'ok': False,
            'channel': 'local_alert_queue',
            'session_id': state.get('session_id', ''),
            'user_id': state.get('user_id', state.get('session_id', '')),
            'user_text': state.get('user_text', ''),
            'risk_level': state.get('risk_level', 'low'),
            'units_alerts': state.get('units_alerts', []),
            'action_plan': state.get('action_plan', {}),
            'message': intervention_text,
            'created_at': datetime.now(_app_timezone()).isoformat(),
            'path': str(HIGH_RISK_ALERT_LOG_PATH),
        }
        try:
            HIGH_RISK_ALERT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload['ok'] = True
            with HIGH_RISK_ALERT_LOG_PATH.open('a', encoding='utf-8') as f:
                f.write(json.dumps(payload, ensure_ascii=False) + '\n')
        except Exception as e:
            payload['ok'] = False
            payload['error'] = str(e)
            logger.exception('high risk alert write failed session=%s: %s', state.get('session_id'), e)
        return payload

    def _write_memory_node(self, state: ChatState) -> ChatState:
        """显式写入记忆节点：在最终回复生成后处理短期与长期记忆。

        这里不是在“短期/长期”之间二选一：
        - 短期记忆是对话窗口，只要本轮有用户文本和最终回复，就固定追加到
          self._session_memory，并保留最近 20 条，供后续 prompt/上下文使用。
        - 长期记忆只是“尝试写入”：_write_memory_maybe_async() 会把本轮对话交给
          MemoryManager.add_from_dialogue()，由 MemoryExtractor 决定是否存在稳定事实、
          偏好、习惯、健康信息、家庭关系、长期任务等值得持久保存的内容。
        - 普通寒暄、一次性问题、临时查询通常只留在短期窗口，不会进入长期向量库。
        """
        session_id = state['session_id']
        short_memory = self._session_memory.setdefault(session_id, [])
        user_text = state.get('normalized_text') or state.get('user_text', '')
        answer = state.get('response', '')
        if user_text and answer:
            self._append_short_memory(session_id, short_memory, state.get('user_text', user_text), answer)
            tool_data = (state.get('tool_results') or {}).get('data') or {}
            if tool_data.get('action_type') == 'mcp_reminder':
                state['memory_write_result'] = {'ok': True, 'mode': 'short_only', 'reason': 'reminder_tool_not_long_term_memory'}
            else:
                self._write_memory_maybe_async(session_id, user_text, answer)
                state['memory_write_result'] = {'ok': True, 'mode': 'async' if MEM0_WRITE_ASYNC else 'sync_or_best_effort'}
        else:
            state['memory_write_result'] = {'ok': False, 'reason': 'empty_user_or_response'}
        self._append_react_trace(state, 'memory_writer', status='ok' if state['memory_write_result'].get('ok') else 'skipped')
        return state

    def _tts_synthesize_node(self, state: ChatState) -> ChatState:
        """显式 TTS 节点：对长回复做播报文本裁剪和分句合成。"""
        if not TTS_ENABLED:
            state['tts_text'] = ''
            state['tts_segments'] = []
            state['tts_audio_urls'] = []
            state['tts_audio_url'] = ''
            return state
        segments = _split_tts_segments(state.get('response', '').strip())
        urls: List[str] = []
        voice_clone = state.get('tts_voice_clone') if state.get('tts_mode') == 'voice_clone' else None
        for segment in segments:
            if voice_clone:
                url = synthesize_tts(segment, state.get('emotion', 'neutral'), voice_clone=voice_clone)
            else:
                url = synthesize_tts(segment, state.get('emotion', 'neutral'))
            if url:
                urls.append(url)
        state['tts_text'] = ''.join(segments)
        state['tts_segments'] = segments
        state['tts_audio_urls'] = urls
        state['tts_audio_url'] = urls[0] if urls else ''
        return state

    def _voice_output_node(self, state: ChatState) -> ChatState:
        """语音输出占位节点：记录当前语音输出结果。"""
        urls = state.get('tts_audio_urls') or []
        state['voice_output'] = urls[0] if urls else (state.get('tts_audio_url', '') or state.get('response', ''))
        return state

    def _digital_human_http_node(self, state: ChatState) -> ChatState:
        """数字人 HTTP 服务调用节点：默认关闭，开启后可使用 TTS 音频驱动数字人。"""
        text = state.get('response', '').strip()
        state['digital_human_output'] = generate_digital_human(
            text,
            state.get('emotion', 'neutral'),
            state.get('user_id', state.get('session_id', 'default')),
            state.get('tts_audio_url', ''),
        )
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
        memories: List[str] = []
        memory_manager = self._get_memory_manager(force_retry=True)
        try:
            if memory_manager is not None:
                memories = [
                    f'长期记忆: {item.content}'
                    for item in memory_manager.search_relevant_memories(session_id, '我住在哪里 我住在', top_k=12)
                ]
        except Exception as e:
            logger.exception('city memory lookup failed session=%s: %s', session_id, e)
        write_memory_retrieval_log(session_id, 'city_slot_hint', '我住在', memories)
        for line in memories:
            for pattern in [
                r'用户住在([A-Za-z\u4e00-\u9fff]{2,12})',
                r'我住在([A-Za-z\u4e00-\u9fff]{2,12})',
                r'长期记忆:\s*用户住在([A-Za-z\u4e00-\u9fff]{2,12})',
                r'长期记忆:\s*我住在([A-Za-z\u4e00-\u9fff]{2,12})',
            ]:
                m = re.search(pattern, line)
                if m:
                    city = m.group(1).strip()
                    if city:
                        return city

        # 回退：扫描近期用户原文（由本地/官方后端各自提供）。
        for user_text in reversed(self._session_memory.get(session_id, [])[-16:]):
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
        state['units_model'] = detected.get('model', {})
        state['units_result'] = detected
        return state

    def _respond_prepare_before_llm(
        self, state: ChatState
    ) -> tuple[str, List[Dict[str, Any]]] | tuple[str, Dict[str, Any]]:
        """返回 ('memory'/'direct', timings) 或 ('llm', info)；后者下 state 已写入 memory，尚未写 response。"""
        session_id = state['session_id']
        short_memory = self._session_memory.setdefault(session_id, [])

        user_text = state['user_text']
        intent = state.get('intent', 'chat')
        slots = state.get('slots', {})
        weather_location = slots.get('location') or slots.get('city')
        requested_weather_date = slots.get('date')
        effective_user_text = user_text
        if intent in ('query_weather', 'weather_query') and weather_location and not any(k in user_text for k in ['天气', '气温', '温度']):
            date_text = requested_weather_date or '今天'
            effective_user_text = f"{weather_location}{date_text}天气怎么样"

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
            state['assistant_response'] = memory_answer
            t0 = time.perf_counter()
            self._append_short_memory(session_id, short_memory, user_text, memory_answer)
            self._write_memory_maybe_async(session_id, effective_user_text, memory_answer)
            timing_parts.extend(timing_chunk('respond.persist_shortcut', t0))
            return 'memory', timing_parts

        search_attempted = should_search(effective_user_text)
        search_context = ''
        tavily_data: Dict[str, Any] = {}
        memory_manager = self._get_memory_manager(force_retry=True)

        clock = format_clock_context()
        if not state.get('long_term_memory') and memory_manager is not None:
            try:
                state['long_term_memory'] = memory_manager.build_memory_context(
                    user_id=session_id,
                    query=effective_user_text,
                    top_k=MEMORY_TOP_K,
                )
            except Exception as e:
                logger.exception('build long_term_memory failed session=%s: %s', session_id, e)
                state['long_term_memory'] = ''
        if search_attempted:
            t0 = time.perf_counter()
            weather_data: Dict[str, Any] = {}
            if intent in ('query_weather', 'weather_query') and weather_location and is_today_like(requested_weather_date):
                weather_data = fetch_baidu_weather(weather_location, session_id=session_id, user_text=effective_user_text)
                search_context = build_weather_context_from_baidu(weather_data)
                t_direct_answer = time.perf_counter()
                weather_answer = build_weather_answer_from_baidu(weather_data, requested_date=requested_weather_date)
                if search_context and weather_answer:
                    timing_parts.extend(timing_chunk('response_generator.direct_weather', t_direct_answer))
                    timing_parts.extend(timing_chunk_elapsed('llm_decision_hub.direct_weather', 0.0))
                    state['search_context'] = search_context
                    state['mcp_context'] = search_context
                    state['response'] = weather_answer
                    state['assistant_response'] = weather_answer
                    timing_parts.extend(timing_chunk('respond.weather_provider', t0))
                    t_persist = time.perf_counter()
                    self._append_short_memory(session_id, short_memory, user_text, weather_answer)
                    self._write_memory_maybe_async(session_id, effective_user_text, weather_answer)
                    timing_parts.extend(timing_chunk('respond.persist_direct_weather', t_persist))
                    write_search_trace(
                        f"[session] {session_id}\n[user] {user_text}\n"
                        f"[effective_user] {effective_user_text}\n"
                        f"[DIRECT WEATHER CONTEXT]\n{search_context}\n"
                        f"[DIRECT WEATHER RESPONSE]\n{weather_answer}\n"
                    )
                    return 'direct', timing_parts
            if search_context:
                tavily_data = {
                    'answer': search_context,
                    'results': [
                        {
                            'title': '百度天气结构化实时数据',
                            'url': weather_data.get('url', ''),
                            'content': search_context,
                        }
                    ],
                    'provider': weather_data.get('provider', 'weather_provider'),
                }
            else:
                tavily_query = f"{effective_user_text}\n（时间上下文：{clock}）"
                if intent in ('query_weather', 'weather_query') and weather_location:
                    date_text = requested_weather_date or '今天'
                    tavily_query = (
                        f"{weather_location} {date_text} 天气 {datetime.now(_app_timezone()).strftime('%Y-%m-%d')} "
                        f"百度天气 中国天气网 国家气象中心\n（时间上下文：{clock}）"
                    )
                tavily_data = tavily_search(tavily_query, session_id=session_id, user_text=effective_user_text)
                search_context = build_search_context_from_tavily(tavily_data)
            if not search_context:
                err = tavily_data.get('error') or 'no snippets'
                search_context = f'联网检索(Tavily)未得到有效摘要或结果。原因: {err}'
            if search_context and (intent in ('query_weather', 'weather_query') or not (state.get('mcp_context') or '').strip()):
                state['mcp_context'] = search_context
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
        state['assistant_response'] = answer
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
        long_term_items: Optional[List[Any]] = None,
    ) -> List[str]:
        """组合长期记忆 + 短期记忆窗口，统一长度限制。"""
        long_memory: List[str] = []
        memories = list(long_term_items or [])
        if not memories:
            memories = self._retrieve_long_term_memory_items(
                user_id=session_id,
                query_text=query_text,
                focus=self._detect_memory_focus(query_text),
                top_k=4,
            )
        long_memory = [self._format_memory_line(item) for item in memories]
        recent_memory = short_memory[-4:]
        merged = (long_memory + recent_memory)[-6:]
        write_memory_retrieval_log(session_id, trace_phase, query_text, long_memory, merged)
        return merged

    @staticmethod
    def _memory_type_label(memory_type: str) -> str:
        return {
            'preference': '偏好',
            'profile': '档案',
            'habit': '习惯',
            'task': '任务',
            'health': '健康',
            'family': '家庭',
            'conversation_summary': '摘要',
            'other': '其他',
        }.get(memory_type, memory_type or '其他')

    @staticmethod
    def _detect_memory_focus(query_text: str) -> str:
        text = (query_text or '').strip()
        if not text:
            return ''
        if any(k in text for k in ('喜欢什么', '喜好', '偏好', '爱吃什么', '不喜欢什么', '语言风格', '怎么回复我')):
            return 'preference'
        if any(k in text for k in ('住在哪里', '住哪', '家在哪', '住在什么地方', '我是谁', '我的身份', '我是做什么的', '我叫什么')):
            return 'profile'
        if any(k in text for k in ('家人', '女儿', '儿子', '老伴', '爸爸', '妈妈', '家里人')):
            return 'family'
        if any(k in text for k in ('习惯', '平时怎么', '经常', '通常', '每天')):
            return 'habit'
        if any(k in text for k in ('吃药', '血压', '血糖', '身体', '健康', '病情', '不舒服')):
            return 'health'
        if any(k in text for k in ('提醒', '待办', '任务', '记得做')):
            return 'task'
        if any(k in text for k in ('你知道我', '你记得我', '关于我', '我之前说过什么')):
            return 'self'
        return ''

    @staticmethod
    def _memory_focus_queries(query_text: str, focus: str) -> List[str]:
        queries = [query_text]
        extra = {
            'preference': '用户 偏好 喜欢 不喜欢 回复风格 语言风格 四川话 亲切',
            'profile': '用户 档案 身份 职业 名字 居住地 住址',
            'family': '用户 家庭 女儿 儿子 老伴 父母 家人',
            'habit': '用户 习惯 每天 经常 通常 平时',
            'health': '用户 健康 吃药 血压 血糖 身体',
            'task': '用户 任务 提醒 待办 记得做',
            'self': '用户 偏好 档案 习惯 家庭 健康 任务',
        }.get(focus, '')
        if extra:
            queries.append(extra)
        return queries

    @staticmethod
    def _memory_focus_allowed_types(focus: str) -> Optional[set[str]]:
        allowed = {
            'preference': {'preference'},
            'profile': {'profile'},
            'family': {'family'},
            'habit': {'habit'},
            'health': {'health'},
            'task': {'task'},
            'self': {'preference', 'profile', 'habit', 'health', 'family', 'task'},
        }.get(focus)
        return set(allowed) if allowed else None

    @staticmethod
    def _is_low_value_memory_content(content: str) -> bool:
        text = re.sub(r'\s+', ' ', str(content or '')).strip()
        if not text:
            return True
        if text.startswith('用户不知道'):
            return True
        if any(k in text for k in ('助手知道', '机器人知道', '问助手', '问机器人', '询问助手', '询问机器人')):
            return True
        return False

    def _retrieve_long_term_memory_items(
        self,
        user_id: str,
        query_text: str,
        focus: str = '',
        top_k: int = 5,
    ) -> List[Any]:
        memory_manager = self._get_memory_manager(force_retry=True)
        if memory_manager is None or not query_text:
            return []
        queries = self._memory_focus_queries(query_text, focus)
        allowed_types = self._memory_focus_allowed_types(focus)
        ranked: Dict[str, Tuple[float, Any]] = {}
        for q_idx, q in enumerate(queries):
            try:
                items = memory_manager.search_relevant_memories(user_id, q, top_k=max(top_k, 4))
            except Exception as e:
                logger.exception('retrieve long-term memory failed user_id=%s query=%s: %s', user_id, q, e)
                continue
            for pos, item in enumerate(items):
                if self._is_low_value_memory_content(getattr(item, 'content', '')):
                    continue
                if allowed_types and getattr(item, 'memory_type', 'other') not in allowed_types:
                    continue
                try:
                    dist = float((getattr(item, 'metadata', {}) or {}).get('distance', 1.0))
                except Exception:
                    dist = 1.0
                score = dist + q_idx * 0.02 + pos * 0.005
                memory_id = str(getattr(item, 'memory_id', ''))
                prev = ranked.get(memory_id)
                if prev is None or score < prev[0]:
                    ranked[memory_id] = (score, item)
        ordered = [item for _, item in sorted(ranked.values(), key=lambda pair: pair[0])]
        return ordered[: max(1, top_k)]

    def _build_long_term_memory_context_from_items(self, items: List[Any]) -> str:
        if not items:
            return ''
        lines = ['以下是与当前用户相关的长期记忆：']
        for idx, item in enumerate(items, 1):
            label = self._memory_type_label(getattr(item, 'memory_type', 'other'))
            content = str(getattr(item, 'content', '')).rstrip('。')
            if not content:
                continue
            lines.append(f'{idx}. [{label}] {content}。')
        return '\n'.join(lines)

    def _format_memory_line(self, item: Any) -> str:
        label = self._memory_type_label(getattr(item, 'memory_type', 'other'))
        content = str(getattr(item, 'content', '')).strip()
        return f'长期记忆[{label}]: {content}'

    def _append_short_memory(self, session_id: str, short_memory: List[str], user_text: str, assistant_text: str) -> None:
        """统一维护会话短期记忆，避免重复代码。"""
        short_memory.extend([f"用户: {user_text}", f"助手: {assistant_text}"])
        self._session_memory[session_id] = short_memory[-20:]

    @staticmethod
    @staticmethod
    def _emotion_support_instructions(emotion: str) -> str:
        return emotion_support_instructions(emotion)

    def _build_prompt(
        self,
        state: ChatState,
        clock: str,
        search_context: str,
        user_text: str,
        effective_user_text: str,
    ) -> str:
        """Delegate prompt construction to llm_module.prompts."""
        return build_chat_prompt(
            state,
            clock,
            search_context,
            user_text,
            effective_user_text,
            self._memory_type_label,
        )

    def _answer_from_memory_if_possible(self, session_id: str, user_text: str) -> str:
        t = (user_text or '').strip()
        if not t:
            return ''
        ask_like = any(
            k in t
            for k in [
                '我喜欢什么',
                '我最喜欢什么',
                '我的喜好',
                '我的偏好',
                '我的口味',
                '我喜欢吃什么',
                '我爱吃什么',
                '我平时爱吃',
                '我平时喜欢吃',
                '我不喜欢什么',
                '我不喜欢吃什么',
                '我讨厌什么',
                '我忌口',
                '你记得我的喜好',
                '你记得我的偏好',
                '你记得我的口味',
            ]
        )
        if not ask_like:
            return ''

        memories: List[str] = []
        memory_manager = self._get_memory_manager(force_retry=True)
        try:
            if memory_manager is not None:
                memories = [
                    f'长期记忆: {item.content}'
                    for item in memory_manager.search_relevant_memories(
                        session_id,
                        '喜欢 讨厌 不喜欢 偏好',
                        top_k=12,
                    )
                ]
        except Exception as e:
            logger.exception('preference memory shortcut failed session=%s: %s', session_id, e)
        write_memory_retrieval_log(session_id, 'preference_shortcut', '喜欢 讨厌 不喜欢', memories)
        likes: List[str] = []
        dislikes: List[str] = []
        for line in memories:
            txt = line.replace('长期记忆:', '').replace('对话记忆:', '').strip()
            m_like = re.search(r'(?:用户最喜欢吃|用户最喜欢|用户喜欢吃|用户喜欢|我最喜欢吃|我最喜欢|我喜欢吃|我喜欢)([^，。；,.!?！？\n]{1,20})', txt)
            if m_like:
                v = m_like.group(1).replace('的水果是', '').replace('是', '').strip()
                if v and v not in likes:
                    likes.append(v)
            m_dislike = re.search(r'(?:用户不喜欢吃|用户不喜欢|用户讨厌吃|用户讨厌|我不喜欢吃|我不喜欢|我讨厌吃|我讨厌|很讨厌吃|很讨厌)([^，。；,.!?！？\n]{1,20})', txt)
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
        if state.get('tool_type') == 'action_executor' or (state.get('tool_plan') or {}).get('tool_type') == 'action_executor':
            state['tool_results'] = {
                'ok': bool(plan.get('ok', True)),
                'tool_type': 'action_executor',
                'tool_name': (state.get('tool_plan') or {}).get('tool_name') or plan.get('action_type') or 'action.execute',
                'query': state.get('tool_query') or state.get('normalized_text') or state.get('user_text') or '',
                'data': plan,
                'summary': plan.get('result', ''),
            }

        if plan.get('action_type') == 'high_risk_intervention':
            state['high_risk_intervention'] = True
        logger.info(
            'action done session=%s action_type=%s severity=%s risk_level=%s',
            state.get('session_id'),
            plan.get('action_type'),
            plan.get('severity'),
            state.get('risk_level'),
        )
        return state

    def _attach_reminder_prechecks(self, state: ChatState) -> None:
        """Run silent Reminder checks before each interaction without adding graph nodes."""
        session_id = state.get('session_id') or 'default'
        user_id = state.get('user_id') or session_id
        reminder_contexts: List[Dict[str, Any]] = []
        try:
            if session_id not in self._reminder_startup_checked_sessions:
                startup = self._reminder_tool.execute(
                    'startup_check',
                    {'user_id': user_id, 'session_id': session_id},
                )
                self._reminder_startup_checked_sessions.add(session_id)
                state['reminder_startup_check'] = startup
                if startup.get('should_speak'):
                    reminder_contexts.append(startup)
            due = self._reminder_tool.execute(
                'check_due',
                {'user_id': user_id, 'session_id': session_id},
            )
            state['reminder_due_check'] = due
            if due.get('should_speak'):
                reminder_contexts.append(due)
        except Exception as e:
            state.setdefault('errors', []).append({'step': 'reminder_precheck', 'error': str(e)})
            return
        if not reminder_contexts:
            return
        hints = [str(item.get('message_hint') or '').strip() for item in reminder_contexts if item.get('message_hint')]
        state['action_plan'] = {
            'ok': True,
            'action_type': 'mcp_reminder',
            'action': 'precheck_notify',
            'should_speak': True,
            'result': '；'.join(hints),
            'message_hint': '；'.join(hints),
            'reminders': [r for item in reminder_contexts for r in list(item.get('reminders') or [])],
            'side_effect': 'reminder_store',
        }

    def _init_run_state(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]],
        *,
        input_mode: str = 'text',
        audio_bytes: bytes = b'',
        audio_filename: str = '',
        audio_content_type: str = '',
        tts_mode: str = 'preset',
        tts_voice_clone: Optional[Dict[str, Any]] = None,
    ) -> ChatState:
        init_state: ChatState = {
            'session_id': session_id,
            'user_id': session_id,
            'input_mode': input_mode,
            'audio_bytes': audio_bytes,
            'audio_filename': audio_filename,
            'audio_content_type': audio_content_type,
            'raw_user_input': user_text,
            'asr_text': '',
            'asr_error': '',
            'user_text': user_text,
            'raw_user_text': user_text,
            'normalized_text': '',
            'emotion_preset': '',
            'emotion': 'neutral',
            'emotion_result': {},
            'intent': 'chat',
            'intent_confidence': 0.0,
            'slots': {},
            'is_complete': True,
            'missing_slots': [],
            'need_clarification': False,
            'clarification_question': '',
            'pending_intent': '',
            'pending_slots': {},
            'pending_missing_slots': [],
            'last_intent_result': {},
            'units': units or {},
            'units_result': {},
            'units_alerts': [],
            'units_model': {},
            'risk_level': 'low',
            'risk_reason': '',
            'action_plan': {},
            'decision_result': {},
            'action_result': '',
            'need_memory': False,
            'memory_query': '',
            'memory_results': {},
            'memory_rounds': 0,
            'memory': [],
            'memory_context': '',
            'memory_retrieved': [],
            'memory_focus': '',
            'long_term_memory': '',
            'search_context': '',
            'mcp_context': '',
            'weather_data': {},
            'need_tool': False,
            'tool_plan': {},
            'tool_type': 'none',
            'tool_name': '',
            'tool_query': '',
            'tool_results': {},
            'tool_rounds': 0,
            'high_risk_triggered': False,
            'response_plan': '',
            'high_risk_intervention': False,
            'high_risk_notification': {},
            'response_draft': '',
            'final_response': '',
            'assistant_response': '',
            'response': '',
            'tts_text': '',
            'tts_mode': tts_mode or 'preset',
            'tts_voice_clone': dict(tts_voice_clone or {}),
            'tts_segments': [],
            'tts_audio_url': '',
            'tts_audio_urls': [],
            'voice_output': '',
            'digital_human_output': {},
            'memory_write_result': {},
            'react_trace': [],
            'errors': [],
            'node_timings': [],
        }
        self._attach_reminder_prechecks(init_state)
        return init_state

    def _stream_response_payload(
        self, session_id: str, user_text: str, state: ChatState, pipeline_wall_ms: float
    ) -> dict:
        """与 run() 返回字段对齐（供流式 done 事件）；node_timings 由 _stream_emit_done 覆盖。"""
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': state.get('response', ''),
            'raw_user_text': state.get('raw_user_text', ''),
            'normalized_text': state.get('normalized_text', ''),
            'intent': state.get('intent', ''),
            'intent_confidence': state.get('intent_confidence', 0.0),
            'slots': state.get('slots', {}),
            'missing_slots': state.get('missing_slots', []),
            'need_clarification': state.get('need_clarification', False),
            'clarification': state.get('clarification_question', '') or state.get('response', '') if state.get('need_clarification') else '',
            'pending_intent': state.get('pending_intent', ''),
            'pending_slots': state.get('pending_slots', {}),
            'pending_missing_slots': state.get('pending_missing_slots', []),
            'last_intent_result': state.get('last_intent_result', {}),
            'memory_context': state.get('memory_context', ''),
            'memory_retrieved': state.get('memory_retrieved', []),
            'memory_focus': state.get('memory_focus', ''),
            'long_term_memory': state.get('long_term_memory', ''),
            'mcp_context': state.get('mcp_context', ''),
            'weather_data': state.get('weather_data', {}),
            'emotion': state.get('emotion', ''),
            'emotion_result': state.get('emotion_result', {}),
            'risk_level': state.get('risk_level', 'low'),
            'units_alerts': state.get('units_alerts', []),
            'units_result': state.get('units_result', {}),
            'units_model': state.get('units_model', {}),
            'action_result': state.get('action_result', ''),
            'action_plan': state.get('action_plan', {}),
            'decision_result': state.get('decision_result', {}),
            'react_trace': state.get('react_trace', []),
            'memory_used': bool(state.get('memory_results')),
            'memory_query': state.get('memory_query', ''),
            'memory_result_summary': (state.get('memory_results') or {}).get('summary', ''),
            'tool_used': bool(state.get('tool_results')),
            'tool_type': state.get('tool_type', 'none'),
            'tool_name': state.get('tool_name', ''),
            'tool_result_summary': (state.get('tool_results') or {}).get('summary', ''),
            'search_used': state.get('tool_type') == 'tavily_search',
            'high_risk_triggered': bool(state.get('high_risk_triggered') or state.get('high_risk_intervention')),
            'errors': state.get('errors', []),
            'tts_audio_url': state.get('tts_audio_url', ''),
            'tts_audio_urls': state.get('tts_audio_urls', []),
            'tts_text': state.get('tts_text', ''),
            'tts_mode': state.get('tts_mode', 'preset'),
            'tts_segments': state.get('tts_segments', []),
            'voice_output': state.get('voice_output', ''),
            'digital_human_output': state.get('digital_human_output', {}),
            'high_risk_notification': state.get('high_risk_notification', {}),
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
        first_token_ms: Optional[float] = None,
    ) -> dict:
        merged = list(extra_node_timings_prefix or []) + list(state.get('node_timings') or [])
        timing_md = build_timing_markdown(merged, pipeline_wall_ms)
        write_node_timing_trace(
            trace_source,
            session_id,
            user_text,
            pipeline_wall_ms,
            timing_md,
            first_token_ms=first_token_ms,
        )
        body = self._stream_response_payload(session_id, user_text, state, pipeline_wall_ms)
        body['node_timings'] = merged
        if first_token_ms is not None:
            body['first_token_ms'] = round(first_token_ms, 2)
        return {'type': 'done', **body}

    def iter_stream_events(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]] = None,
        trace_source: str = 'text_stream',
        emotion_preset: Optional[str] = None,
        pipeline_started_at: Optional[float] = None,
        input_mode: str = 'text',
        audio_bytes: bytes = b'',
        audio_filename: str = '',
        audio_content_type: str = '',
        tts_mode: str = 'preset',
        tts_voice_clone: Optional[Dict[str, Any]] = None,
    ) -> Iterator[dict]:
        """NDJSON 流：先 optional token，最后一条 type=done 与 /api/chat/text 对齐。"""
        t_wall = pipeline_started_at or time.perf_counter()
        first_token_ms: Optional[float] = None
        s = self._init_run_state(
            session_id,
            user_text,
            units,
            input_mode=input_mode,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            audio_content_type=audio_content_type,
            tts_mode=tts_mode,
            tts_voice_clone=tts_voice_clone,
        )
        if emotion_preset:
            s['emotion_preset'] = emotion_preset
        s = self._asr_node(s)
        s = merge_chat_state_timings(s, self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        if input_mode == 'audio':
            yield {'type': 'transcript', 'user_text': s.get('user_text', user_text)}
        s = merge_chat_state_timings(s, self._node_timed('emotion', self._emotion_node, s))
        s = merge_chat_state_timings(s, self._node_timed('intent_slot', self._intent_slot_node, s))
        if s.get('need_clarification'):
            s = merge_chat_state_timings(s, self._node_timed('clarify', self._clarify_node, s))
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream clarify session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, s.get('user_text', user_text), s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            return

        s = merge_chat_state_timings(s, self._node_timed('memory_retriever', self._memory_retriever_node, s))
        s = merge_chat_state_timings(s, self._node_timed('mcp_content', self._mcp_content_node, s))
        s = merge_chat_state_timings(s, self._node_timed('units', self._units_node, s))
        s = merge_chat_state_timings(s, self._node_timed('action', self._action_node, s))
        prompt = self._build_prompt(
            s,
            format_clock_context(),
            s.get('search_context', ''),
            s.get('user_text', user_text),
            s.get('normalized_text') or s.get('user_text', user_text),
        )
        t_llm = time.perf_counter()
        pieces: List[str] = []
        llm_meta = 'ok stream'
        try:
            for piece in iter_llm_stream_token_text(prompt):
                if piece:
                    pieces.append(piece)
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t_wall) * 1000
                    yield {'type': 'token', 'text': piece}
            answer = ''.join(pieces).strip() or '我在认真听，请再说一次。'
        except Exception as e:
            logger.warning('llm stream failed session=%s err=%s', session_id, e)
            answer = f'LLM流式异常：{e}'
            llm_meta = f'stream_fail {e}'
        llm_chunk = timing_chunk('respond.llm', t_llm)
        s['response_draft'] = answer
        s['assistant_response'] = answer
        if s.get('search_context'):
            prompt_snip = prompt[:6000] + ('\n...[prompt truncated]' if len(prompt) > 6000 else '')
            write_search_trace(
                f"[session] {session_id}\n[user] {s.get('user_text', user_text)}\n"
                f"[effective_user] {(s.get('normalized_text') or s.get('user_text', user_text))}\n"
                f"[LLM] {llm_meta}\n"
                f"[LLM PROMPT]\n{prompt_snip}\n"
                f"[LLM RESPONSE]\n{answer[:4000]}{'...[truncated]' if len(answer)>4000 else ''}\n"
            )
        s = merge_chat_state_timings(s, {'node_timings': llm_chunk})
        if self._route_high_risk(s) == 'high_risk':
            s = merge_chat_state_timings(s, self._node_timed('high_risk_intervention', self._high_risk_node, s))
        else:
            s = merge_chat_state_timings(s, self._node_timed('response_generator', self._response_generator_node, s))
        s = merge_chat_state_timings(s, self._node_timed('write_memory', self._write_memory_node, s))
        t_tts = time.perf_counter()
        if not TTS_ENABLED:
            s['tts_text'] = ''
            s['tts_segments'] = []
            s['tts_audio_urls'] = []
            s['tts_audio_url'] = ''
            s = merge_chat_state_timings(s, {'node_timings': [{'node': 'tts_synthesize', 'elapsed_ms': round((time.perf_counter() - t_tts) * 1000, 2)}]})
            s = merge_chat_state_timings(s, self._node_timed('voice_output', self._voice_output_node, s))
            s = merge_chat_state_timings(s, self._node_timed('digital_human_http', self._digital_human_http_node, s))
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info(
                'stream chat done session=%s wall_ms=%.2f',
                session_id,
                pipeline_wall_ms,
            )
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            return
        tts_segments = _split_tts_segments(s.get('response', '').strip())
        tts_urls: List[str] = []
        voice_clone = s.get('tts_voice_clone') if s.get('tts_mode') == 'voice_clone' else None
        s['tts_text'] = ''.join(tts_segments)
        s['tts_segments'] = tts_segments
        for idx, segment in enumerate(tts_segments):
            t_segment = time.perf_counter()
            if voice_clone:
                audio_url = synthesize_tts(segment, s.get('emotion', 'neutral'), voice_clone=voice_clone)
            else:
                audio_url = synthesize_tts(segment, s.get('emotion', 'neutral'))
            segment_ms = (time.perf_counter() - t_segment) * 1000
            if audio_url:
                tts_urls.append(audio_url)
                s['tts_audio_urls'] = list(tts_urls)
                s['tts_audio_url'] = tts_urls[0]
                s['voice_output'] = tts_urls[0]
                yield {
                    'type': 'audio',
                    'audio_url': audio_url,
                    'tts_audio_url': audio_url,
                    'tts_audio_urls': list(tts_urls),
                    'segment_index': idx,
                    'segment_count': len(tts_segments),
                    'text': segment,
                    'elapsed_ms': round(segment_ms, 2),
                }
        s['tts_audio_urls'] = tts_urls
        s['tts_audio_url'] = tts_urls[0] if tts_urls else ''
        s = merge_chat_state_timings(s, {'node_timings': [{'node': 'tts_synthesize', 'elapsed_ms': round((time.perf_counter() - t_tts) * 1000, 2)}]})
        s = merge_chat_state_timings(s, self._node_timed('voice_output', self._voice_output_node, s))
        s = merge_chat_state_timings(s, self._node_timed('digital_human_http', self._digital_human_http_node, s))
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'stream chat done session=%s wall_ms=%.2f',
            session_id,
            pipeline_wall_ms,
        )
        yield self._stream_emit_done(
            session_id, s.get('user_text', user_text), s, pipeline_wall_ms, trace_source, extra_node_timings_prefix, first_token_ms
        )

    def run(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        emotion_preset: Optional[str] = None,
        *,
        input_mode: str = 'text',
        audio_bytes: bytes = b'',
        audio_filename: str = '',
        audio_content_type: str = '',
        trace_source: str = 'text',
        write_trace: bool = True,
        tts_mode: str = 'preset',
        tts_voice_clone: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """对外入口：执行整图，返回 session_id、user_text、response（不含 emotion）。"""
        init_state = self._init_run_state(
            session_id,
            user_text,
            units,
            input_mode=input_mode,
            audio_bytes=audio_bytes,
            audio_filename=audio_filename,
            audio_content_type=audio_content_type,
            tts_mode=tts_mode,
            tts_voice_clone=tts_voice_clone,
        )
        if emotion_preset:
            init_state['emotion_preset'] = emotion_preset
        t_wall = time.perf_counter()
        result = self._app.invoke(init_state)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        timings = list(result.get('node_timings') or [])
        if write_trace:
            timing_md = build_timing_markdown(timings, pipeline_wall_ms)
            write_node_timing_trace(trace_source, session_id, result.get('user_text', user_text), pipeline_wall_ms, timing_md)
        logger.info(
            'pipeline_wall_ms=%.2f node_timings=%s',
            pipeline_wall_ms,
            json.dumps(timings, ensure_ascii=False),
        )
        return {
            'session_id': session_id,
            'user_text': result.get('user_text', user_text),
            'raw_user_text': result.get('raw_user_text', ''),
            'normalized_text': result.get('normalized_text', ''),
            'response': result['response'],
            'final_response': result.get('final_response', result.get('response', '')),
            'intent': result.get('intent', ''),
            'intent_confidence': result.get('intent_confidence', 0.0),
            'slots': result.get('slots', {}),
            'missing_slots': result.get('missing_slots', []),
            'need_clarification': result.get('need_clarification', False),
            'clarification_question': result.get('clarification_question', ''),
            'pending_intent': result.get('pending_intent', ''),
            'pending_slots': result.get('pending_slots', {}),
            'pending_missing_slots': result.get('pending_missing_slots', []),
            'last_intent_result': result.get('last_intent_result', {}),
            'memory_context': result.get('memory_context', ''),
            'memory_retrieved': result.get('memory_retrieved', []),
            'emotion_result': result.get('emotion_result', {}),
            'risk_level': result.get('risk_level', 'low'),
            'units_result': result.get('units_result', {}),
            'units_alerts': result.get('units_alerts', []),
            'units_model': result.get('units_model', {}),
            'decision_result': result.get('decision_result', {}),
            'react_trace': result.get('react_trace', []),
            'memory_used': bool(result.get('memory_results')),
            'memory_query': result.get('memory_query', ''),
            'memory_result_summary': (result.get('memory_results') or {}).get('summary', ''),
            'tool_used': bool(result.get('tool_results')),
            'tool_type': result.get('tool_type', 'none'),
            'tool_name': result.get('tool_name', ''),
            'tool_result_summary': (result.get('tool_results') or {}).get('summary', ''),
            'search_used': result.get('tool_type') == 'tavily_search',
            'high_risk_triggered': bool(result.get('high_risk_triggered') or result.get('high_risk_intervention')),
            'errors': result.get('errors', []),
            'action_result': result.get('action_result', ''),
            'action_plan': result.get('action_plan', {}),
            'tts_audio_url': result.get('tts_audio_url', ''),
            'tts_audio_urls': result.get('tts_audio_urls', []),
            'tts_text': result.get('tts_text', ''),
            'tts_mode': result.get('tts_mode', 'preset'),
            'tts_segments': result.get('tts_segments', []),
            'voice_output': result.get('voice_output', ''),
            'digital_human_output': result.get('digital_human_output', {}),
            'high_risk_notification': result.get('high_risk_notification', {}),
            'node_timings': timings,
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }

    def memory_status(self) -> dict:
        manager = self._get_memory_manager(force_retry=True)
        manager_status = manager.status() if manager is not None else dict(self._memory_manager_status)
        data: Dict[str, Any] = {
            'backend': 'MemoryManager',
            'persistent': bool(manager_status.get('available')),
            'manager': manager_status,
            'short_sessions': sorted(self._session_memory.keys()),
        }
        return data

    def memory_debug(self, session_id: str, query: str = '', limit: int = 20) -> dict:
        n = max(1, min(200, limit))
        q = query or '喜欢 讨厌 住在 我是'
        manager = self._get_memory_manager(force_retry=True)
        focus = self._detect_memory_focus(q)
        memories = self._retrieve_long_term_memory_items(session_id, q, focus=focus, top_k=min(n, 20))
        data: Dict[str, Any] = {
            'session_id': session_id,
            'backend': 'MemoryManager',
            'manager': manager.status() if manager is not None else dict(self._memory_manager_status),
            'query': q,
            'memory_focus': focus,
            'retrieved': [item.to_dict() for item in memories],
            'short_memory': self._session_memory.get(session_id, [])[-n:],
        }
        if manager is not None:
            data['persistent_items'] = [item.to_dict() for item in manager.list_memories(session_id)[:n]]
        return data
