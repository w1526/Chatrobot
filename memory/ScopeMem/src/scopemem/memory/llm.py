from jinja2 import Template

from scopemem.llms import ChatClient
from scopemem.memory.prompts import ANSWER_PROMPT, REFLECTION_PROMPT, REVIEW_PROMPT, SESSION_EXTRACT_PROMPT

from .text import normalize_text, safe_json_loads

import json


class DefaultMemoryLLM:
    def __init__(self, client: ChatClient):
        self.client = client
        self.call_counts: dict[str, int] = {}
        self.token_counts: dict[str, dict[str, int]] = {}

    def _chat_json(self, stage: str, messages: list[dict[str, str]], *, timeout: float | None = None) -> dict:
        text, usage = self.client.chat(
            messages,
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=timeout,
        )
        self.call_counts[stage] = self.call_counts.get(stage, 0) + 1
        counts = self.token_counts.setdefault(stage, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        for key in counts:
            counts[key] += int(usage.get(key, 0) or 0)
        payload = safe_json_loads(text)
        return payload if isinstance(payload, dict) else {}

    def extract_session_memories(self, *, speaker_a, speaker_b, timestamp, session_key, chats):
        lines = []
        for chat in chats:
            speaker = normalize_text(chat.get("speaker"))
            text = normalize_text(chat.get("text") or chat.get("content"))
            dia_id = normalize_text(chat.get("dia_id"))
            if text:
                lines.append({"speaker": speaker, "text": text, "dia_id": dia_id})
        payload = {
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "timestamp": timestamp,
            "session_key": session_key,
            "conversation_lines": lines,
        }
        response = self._chat_json(
            "joint_session_extract",
            [
                {"role": "system", "content": SESSION_EXTRACT_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        memories = response.get("memories", [])
        return memories if isinstance(memories, list) else []

    def reflect(self, *, stage, speaker_a, speaker_b, source_memories):
        if not source_memories:
            return []
        payload = {
            "stage": stage,
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "source_memories": source_memories,
        }
        response = self._chat_json(
            stage,
            [
                {"role": "system", "content": REFLECTION_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        memories = response.get("memories", [])
        return memories if isinstance(memories, list) else []

    def answer(self, *, question, speaker_1_memories, speaker_2_memories, context=None):
        prompt = Template(ANSWER_PROMPT).render(
            speaker_1="Speaker 1",
            speaker_2="Speaker 2",
            speaker_1_memories=json.dumps(speaker_1_memories, ensure_ascii=False, indent=2),
            speaker_2_memories=json.dumps(speaker_2_memories, ensure_ascii=False, indent=2),
            question=question,
        )
        response = self._chat_json("answer", [{"role": "system", "content": prompt}])
        answer = response.get("answer")
        return normalize_text(answer) or "N/A"

    def review(self, *, question, draft_answer, speaker_1_memories, speaker_2_memories):
        memories = speaker_1_memories + speaker_2_memories
        prompt = Template(REVIEW_PROMPT).render(
            question=question,
            draft_answer=draft_answer,
            memories=json.dumps(memories, ensure_ascii=False, indent=2),
        )
        response = self._chat_json("review", [{"role": "system", "content": prompt}])
        answer = normalize_text(response.get("answer")) or draft_answer
        reason = normalize_text(response.get("reason")) or "reviewed"
        return answer, reason
