"""LangGraph state contract for the split chat graph."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, TypedDict


class ChatState(TypedDict, total=False):
    session_id: str
    device_sn: str
    digital_human_transport: str
    digital_human_stream_mode: str
    input_mode: str
    audio_bytes: bytes
    audio_filename: str
    audio_content_type: str
    raw_user_input: str
    asr_text: str
    asr_error: str
    user_text: str
    raw_user_text: str
    normalized_text: str
    emotion_preset: str
    emotion: str
    emotion_result: Dict[str, Any]
    intent: str
    intent_confidence: float
    slots: Dict[str, Any]
    is_complete: bool
    missing_slots: List[str]
    need_clarification: bool
    clarification_question: str
    pending_intent: str
    pending_slots: Dict[str, Any]
    pending_missing_slots: List[str]
    last_intent_result: Dict[str, Any]
    units: Dict[str, Any]
    units_result: Dict[str, Any]
    units_alerts: List[str]
    units_model: Dict[str, Any]
    risk_level: str
    action_plan: Dict[str, Any]
    action_result: str
    decision_result: Dict[str, Any]
    need_memory: bool
    memory_query: str
    memory_results: Dict[str, Any]
    memory_rounds: int
    memory: List[str]
    memory_context: str
    memory_retrieved: List[str]
    memory_focus: str
    long_term_memory: str
    search_context: str
    mcp_context: str
    weather_data: Dict[str, Any]
    need_tool: bool
    tool_plan: Dict[str, Any]
    tool_type: str
    tool_name: str
    tool_query: str
    tool_results: Dict[str, Any]
    tool_rounds: int
    risk_reason: str
    high_risk_triggered: bool
    response_plan: str
    high_risk_intervention: bool
    high_risk_notification: Dict[str, Any]
    response_draft: str
    final_response: str
    assistant_response: str
    response: str
    tts_text: str
    tts_mode: str
    tts_voice_clone: Dict[str, Any]
    tts_persona_voice: Dict[str, Any]
    tts_voice_id: str
    tts_voice_provider: str
    tts_segments: List[str]
    tts_audio_url: str
    tts_audio_urls: List[str]
    voice_output: str
    digital_human_output: Dict[str, Any]
    digital_human_avatar_id: str
    digital_human_avatar_provider: str
    digital_human_persona_avatar: Dict[str, Any]
    memory_write_result: Dict[str, Any]
    react_trace: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    node_timings: Annotated[List[Dict[str, Any]], operator.add]
