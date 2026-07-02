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
    "action": "action_executor 执行动作",
    "action_result": "action result",
    "mcp_content": "MCP内容服务",
    "llm_decision_hub": "llm决策中枢",
    "response_generator": "回复生成",
    "high_risk_intervention": "高风险干预",
    "write_memory": "写入记忆",
    "memory_writer": "写入记忆",
    "user.first_audio_output": "用户体感首音频输出",
    "tts_synthesize": "TTS语音合成",
    "digital_human_http": "数字人HTTP服务",
    "voice_output": "语音输出",
    "digital_human_output": "数字人形象输出",
}
_FLOWCHART_NODE_ORDER: List[str] = [
    "用户语音输入 四川方言",
    "ASR 语音转文本",
    "方言归一化 + 口语修正",
    "意图分类 + 槽位提取（小规模LLM）",
    "clarification 追问澄清",
    "memory_retriever 记忆检索",
    "action_executor 执行动作",
    "action result",
    "MCP内容服务",
    "边缘传感器 心率/呼吸/体温",
    "情绪识别",
    "Units 异常检测",
    "llm决策中枢",
    "回复生成",
    "高风险干预",
    "TTS语音合成",
    "写入记忆",
    "数字人HTTP服务",
    "语音输出",
    "数字人形象输出",
]
_EXTRA_TIMING_NODE_ORDER: List[str] = ["用户体感首音频输出"]
_KNOWN_TIMING_LABELS = frozenset(_FLOWCHART_NODE_ORDER + _EXTRA_TIMING_NODE_ORDER)
_TIMING_AGGREGATE_SKIP = frozenset({
    "asr.parallel_asr_emotion",
    "respond.llm_first_token",
    "text_queue.first_sentence_emit",
    "text_queue.done",
    "tts.first_request",
    "tts.first_audio",
    "audio_push.first_chunk",
    "audio_push",
    "digital_human.first_pcm_flush",
    "digital_human.first_video_segment",
    "digital_human.avg_flashhead_chunk",
})

_EXTERNAL_TIMING_DESCRIPTIONS: Dict[str, tuple[str, str]] = {
    "asr.upload_read": ("接收音频上传", "读取前端上传的音频文件内容"),
    "asr.transcribe": ("ASR 服务调用（含上传/转码/VAD/模型转写）", "Cognitive 调用 Speech /asr/transcribe 的总等待"),
    "asr.sensevoice_emotion": ("SenseVoice 情绪识别服务调用", "Cognitive 调用 Speech 情绪识别的等待"),
    "asr.service_total": ("ASR 服务端总耗时", "Speech 服务内部从收到文件到返回转写结果的总耗时"),
    "asr.service_model": ("ASR 模型转写耗时", "Speech 服务内部调用 ASR 模型或 DashScope 转写的耗时"),
    "asr.service_vad": ("ASR VAD 验证耗时", "Speech 服务内部执行 VAD 有声检测的耗时"),
    "asr.service_trim": ("ASR VAD 音频裁剪耗时", "Speech 服务内部按 VAD 结果裁剪音频的耗时"),
    "asr.parallel_asr_emotion": ("ASR 与情绪识别并行墙钟", "ASR 和 SenseVoice 并行执行时本轮等待的墙钟时间"),
    "utterance_aggregation.llm": ("断句聚合大模型调用", "判断是否继续等待用户补充上一句话的 LLM 调用"),
    "intent_slot": ("意图分类与槽位提取", "意图/槽位模型或外部调用的节点耗时"),
    "clarify": ("追问澄清判断", "澄清链路的模型或服务等待"),
    "mcp_content": ("MCP/内容服务调用", "联网内容服务或 MCP 工具调用等待"),
    "respond.tavily": ("联网搜索服务调用", "Bocha 搜索服务调用等待"),
    "memory_retriever": ("记忆检索服务调用", "记忆库检索等待"),
    "memory_writer": ("记忆写入服务调用", "记忆写入等待"),
    "memory_cleanup": ("记忆清理服务调用", "记忆清理等待"),
    "llm_decision_hub": ("大模型决策中枢调用", "决策中枢 LLM 等待"),
    "respond.llm_first_token": ("大模型首 token 等待", "从发起回复生成到收到首个 token"),
    "respond.llm": ("大模型完整生成", "回复生成 LLM 完整输出等待"),
    "response_generator.llm": ("大模型完整生成", "流式回复生成 LLM 完整输出等待"),
    "response_generator.direct_weather": ("天气直答生成", "天气等直答链路的生成等待"),
    "text_queue.first_sentence_emit": ("首句进入 TTS 队列", "首个可播报文本片段进入 TTS 的时间"),
    "text_queue.done": ("TTS 文本队列完成", "所有待播报文本片段进入 TTS 队列的时间"),
    "tts.first_request": ("TTS 首请求发起", "首个 TTS 片段从队列出队并发起请求"),
    "tts.first_audio": ("TTS 首音频可用", "TTS 模型/服务产出首段音频的时间"),
    "tts_synthesize": ("TTS 语音合成总耗时", "本轮所有 TTS 片段合成耗时求和"),
    "audio_push.first_chunk": ("音频首包推送到前端", "服务端准备发送第一个 audio_chunk 的时间"),
    "audio_push": ("音频推送完成", "服务端完成音频 chunk 推送的时间"),
    "user.first_audio_output": ("用户体感首音频输出（服务端发出首个 audio_chunk）", "从请求进入编排到服务端发出首个音频 chunk；不是数字人首帧"),
    "digital_human.first_pcm_flush": ("数字人首个 PCM 分片提交", "TTS 音频第一次切给数字人生成链路"),
    "digital_human.first_video_segment": ("数字人首帧/首片段可用", "数字人服务返回首个可展示帧或视频片段"),
    "digital_human.avg_flashhead_chunk": ("数字人平均片段生成", "FlashHead 数字人片段生成耗时均值"),
    "digital_human_http": ("数字人 HTTP 完整生成调用", "非流式数字人 HTTP 生成请求总等待"),
}

_DEFAULT_TIMING_RELATION = "独立节点：当前日志没有拆出的子项；可做单项瓶颈分析，端到端以 pipeline_wall_ms 为准"
_TIMING_RELATION_NOTES: Dict[str, str] = {
    "asr.upload_read": "前置独立：不包含 ASR/LLM/TTS/数字人，可作为端到端前置耗时",
    "asr.transcribe": "父级包含：包含 Cognitive 到 Speech 的 ASR HTTP 等待，覆盖 asr.service_total 及其内部 VAD/裁剪/模型转写；不要与这些子项相加",
    "asr.service_total": "子项兼父级：被 asr.transcribe 包含；自身包含 asr.service_vad/asr.service_trim/asr.service_model 及服务端文件处理；不要与父级相加",
    "asr.service_model": "子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时",
    "asr.service_vad": "子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时",
    "asr.service_trim": "子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时",
    "asr.sensevoice_emotion": "可能并行：并行语音链路下与 asr.transcribe 交叉重叠；若存在 asr.parallel_asr_emotion，以并行墙钟看总体等待",
    "asr.parallel_asr_emotion": "并行墙钟：覆盖 ASR 转写与情绪识别并行等待；与 asr.transcribe/asr.sensevoice_emotion 交叉重叠，不可相加",
    "respond.llm_first_token": "里程碑/子区间：被 respond.llm 或 response_generator.llm 包含；表示首 token 等待，不可与完整生成相加",
    "respond.llm": "父级完整生成：包含 respond.llm_first_token；与 text_queue/tts 里程碑可能因流式输出产生交叉，不要盲目相加",
    "response_generator.llm": "父级完整生成：包含 respond.llm_first_token；与 text_queue/tts 里程碑可能因流式输出产生交叉，不要盲目相加",
    "text_queue.first_sentence_emit": "里程碑：首句进入 TTS 队列，通常发生在 LLM 流式生成过程中；与完整 LLM 生成交叉，不可相加",
    "text_queue.done": "里程碑/父级边界：包含首句入队时刻；表示文本全部入队完成，可能与 TTS 合成交叉，不可与首句入队相加",
    "tts.first_request": "里程碑：首个 TTS 请求发起，可能与后续 LLM 生成交叉；不可作为独立阶段相加",
    "tts.first_audio": "里程碑/子区间：首段 TTS 音频可用，属于 TTS 合成链路；不要与 tts_synthesize 重复相加",
    "tts_synthesize": "聚合子项：所有 TTS 片段合成耗时求和；并行片段或流式场景下不等于墙钟，也不要与首音频里程碑相加",
    "audio_push.first_chunk": "里程碑：首个 audio_chunk 准备推送；发生在 TTS 首音频之后，通常被 audio_push/user.first_audio_output 覆盖",
    "audio_push": "父级边界：音频 chunk 推送完成，包含 audio_push.first_chunk；不要与首包推送相加",
    "user.first_audio_output": "端到端里程碑：从编排开始到服务端发出首个 audio_chunk；包含此前 ASR/LLM/TTS 首包路径上的等待，不可与这些项相加",
    "digital_human.first_pcm_flush": "里程碑：首个 PCM 交给数字人，来自 TTS 输出；与 TTS/音频推送链路交叉，不可相加",
    "digital_human.first_video_segment": "里程碑：数字人首帧/首片段可用；与 TTS 后续合成和数字人片段生成交叉，不可相加",
    "digital_human.avg_flashhead_chunk": "统计均值：数字人片段生成平均值，不是本轮总耗时；不可与其他行相加",
    "digital_human_http": "父级完整调用：非流式数字人 HTTP 总等待；若同时有首帧/片段指标，首帧是其内部里程碑，不可相加",
}


def aggregate_timings_for_flowchart(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, float] = {}
    for item in timings:
        internal = str(item.get("node", "") or "")
        if internal in _TIMING_AGGREGATE_SKIP:
            continue
        label = _TIMING_TO_FLOWCHART.get(internal, internal)
        if label not in _KNOWN_TIMING_LABELS:
            continue
        buckets[label] = buckets.get(label, 0.0) + float(item.get("elapsed_ms", 0) or 0)
    ordered: List[Dict[str, Any]] = []
    for label in _FLOWCHART_NODE_ORDER + _EXTRA_TIMING_NODE_ORDER:
        if label in buckets:
            ordered.append({"node": label, "elapsed_ms": round(buckets[label], 2)})
    return ordered


def build_timing_markdown(timings: List[Dict[str, Any]], pipeline_wall_ms: float) -> str:
    rows = aggregate_timings_for_flowchart(timings)
    lines = [
        "## 流程图节点汇总",
        "",
        "| 序号 | 流程图节点 | 耗时(ms) |",
        "|------|------------|----------:|",
    ]
    for i, row in enumerate(rows, 1):
        lines.append(f"| {i} | {row['node']} | {row['elapsed_ms']:.2f} |")
    lines.extend(["", "## 外部耗时明细", ""])
    detail_rows = external_timing_rows(timings)
    if not detail_rows:
        lines.extend([
            "| 序号 | 耗时名称 | 内部键 | 耗时(ms) | 关系/可否相加 | 说明 |",
            "|------|----------|--------|----------:|----------------|------|",
            "| （无） | — | — | — | — | — |",
        ])
        return "\n".join(lines)
    lines.extend(["| 序号 | 耗时名称 | 内部键 | 耗时(ms) | 关系/可否相加 | 说明 |", "|------|----------|--------|----------:|----------------|------|"])
    for i, row in enumerate(detail_rows, 1):
        lines.append(
            f"| {i} | {_escape_md(row['name'])} | `{_escape_md(row['node'])}` | {row['elapsed_ms']:.2f} | {_escape_md(row['relation'])} | {_escape_md(row['description'])} |"
        )
    return "\n".join(lines)


def external_timing_rows(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in timings:
        node = str(item.get("node", "") or "")
        meta = _EXTERNAL_TIMING_DESCRIPTIONS.get(node)
        if not meta:
            continue
        try:
            elapsed_ms = round(float(item.get("elapsed_ms", 0) or 0), 2)
        except (TypeError, ValueError):
            elapsed_ms = 0.0
        name, description = meta
        rows.append({
            "node": node,
            "name": name,
            "elapsed_ms": elapsed_ms,
            "relation": _TIMING_RELATION_NOTES.get(node, _DEFAULT_TIMING_RELATION),
            "description": description,
        })
    return rows


def _escape_md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
