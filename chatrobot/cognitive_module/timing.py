"""Timing helpers used by LangGraph nodes and streaming paths."""
from __future__ import annotations

import time
from typing import Any, Dict, List


def _strip_node_timings(update: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in update.items() if k != "node_timings"}


def timing_chunk(node: str, t0: float) -> List[Dict[str, Any]]:
    return [{"node": node, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}]


def timing_chunk_elapsed(node: str, elapsed_ms: float) -> List[Dict[str, Any]]:
    return [{"node": node, "elapsed_ms": round(float(elapsed_ms or 0), 2)}]


def merge_chat_state_timings(acc: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    node_timings = list(acc.get("node_timings") or []) + list(update.get("node_timings") or [])
    body = {k: v for k, v in update.items() if k != "node_timings"}
    return {**acc, **body, "node_timings": node_timings}


_TIMING_TO_FLOWCHART: Dict[str, str] = {
    "asr.transcribe": "ASR 语音转文本",
    "asr.sensevoice_emotion": "情绪识别",
    "dialect_normalizer": "方言归一化 + 口语修正",
    "emotion": "情绪识别",
    "intent_slot": "意图分类 + 槽位提取（小规模LLM）",
    "clarify": "clarification 追问澄清",
    "memory_retriever": "memory_retriever 记忆检索",
    "units": "Units 异常检测",
    "action": "action_excutor 执行动作",
    "mcp_content": "MCP内容服务",
    "llm_decision_hub": "llm决策中枢",
    "response_generator": "回复生成",
    "high_risk_intervention": "高风险干预",
    "write_memory": "写入记忆",
    "tts_synthesize": "TTS语音合成",
}
_TIMING_AGGREGATE_SKIP = frozenset({"asr.parallel_asr_emotion"})


def aggregate_timings_for_flowchart(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, float] = {}
    for item in timings:
        internal = str(item.get("node", "") or "")
        if internal in _TIMING_AGGREGATE_SKIP:
            continue
        label = _TIMING_TO_FLOWCHART.get(internal, internal)
        buckets[label] = buckets.get(label, 0.0) + float(item.get("elapsed_ms", 0) or 0)
    return [{"node": key, "elapsed_ms": round(value, 2)} for key, value in buckets.items()]


def build_timing_markdown(timings: List[Dict[str, Any]], pipeline_wall_ms: float) -> str:
    rows = aggregate_timings_for_flowchart(timings)
    lines = [
        f"总耗时: {pipeline_wall_ms:.2f} ms",
        "",
        "| 流程图节点 | 耗时(ms) |",
        "| --- | ---: |",
    ]
    for row in rows:
        lines.append(f"| {row['node']} | {row['elapsed_ms']:.2f} |")
    return "\n".join(lines)
