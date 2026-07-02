from __future__ import annotations

import time
from collections import Counter
from typing import Any

from jinja2 import Template

from scopemem.configs import ScopeMemConfig

from .contracts import contract_matches_query, metadata_blob
from .prompts import ANSWER_PROMPT
from .retrieval import classify_query_intent, prioritize_memories, select_relevant_memory_ids
from .text import normalize_text


class ScopeAnswerer:
    def __init__(self, *, config: ScopeMemConfig, llm, retriever):
        self.config = config
        self.llm = llm
        self.retriever = retriever

    def answer(self, question_item: dict | str, *, speaker_1_user_id: str, speaker_2_user_id: str) -> dict:
        started_at = time.time()
        item = question_item if isinstance(question_item, dict) else {"question": str(question_item)}
        question = normalize_text(item.get("question"))
        answer = item.get("answer", "")
        category = item.get("category", "")
        intent = classify_query_intent(question)

        q_started = time.time()
        speaker_1_search = self.retriever.search(question, user_id=speaker_1_user_id, top_k=self.config.answer_top_k)
        speaker_1_time = speaker_1_search["search_time"]
        speaker_2_search = self.retriever.search(question, user_id=speaker_2_user_id, top_k=self.config.answer_top_k)
        speaker_2_time = speaker_2_search["search_time"]
        query_variant_time = time.time() - q_started - speaker_1_time - speaker_2_time

        selection_started = time.time()
        if self.config.enable_evidence_selection:
            speaker_1_ids = select_relevant_memory_ids(question, speaker_1_search["results"], limit=self.config.answer_top_k)
            speaker_2_ids = select_relevant_memory_ids(question, speaker_2_search["results"], limit=self.config.answer_top_k)
        else:
            speaker_1_ids, speaker_2_ids = [], []
        evidence_selection_time = time.time() - selection_started
        speaker_1_memories = prioritize_memories(speaker_1_search["results"], speaker_1_ids)[: self.config.answer_top_k]
        speaker_2_memories = prioritize_memories(speaker_2_search["results"], speaker_2_ids)[: self.config.answer_top_k]

        response_time = 0.0
        local_answer = self._local_answer(question, speaker_1_memories + speaker_2_memories, intent)
        review_trigger_reason = None
        if local_answer:
            response = local_answer
            review_trigger_reason = "local_refine"
        else:
            answer_started = time.time()
            response = self.llm.answer(
                question=question,
                speaker_1_memories=self._context_memories(speaker_1_memories, context="answer"),
                speaker_2_memories=self._context_memories(speaker_2_memories, context="answer"),
                context=self._answer_context(question, speaker_1_memories, speaker_2_memories),
            )
            response_time = time.time() - answer_started

        review_started = time.time()
        response, review_trigger_reason = self._review_if_needed(
            question,
            response,
            speaker_1_memories,
            speaker_2_memories,
            existing_reason=review_trigger_reason,
        )
        review_time = time.time() - review_started if review_trigger_reason not in {None, "skipped_supported", "review_disabled", "local_refine"} else 0.0

        llm_call_counts = dict(getattr(self.llm, "call_counts", {}) or {})
        llm_token_counts = dict(getattr(self.llm, "token_counts", {}) or {})
        selected_sources = [
            (memory.get("metadata", {}) or {}).get("memory_source", "")
            for memory in speaker_1_memories + speaker_2_memories
        ]
        result = {
            "question": question,
            "answer": answer,
            "category": category,
            "evidence": item.get("evidence", []),
            "response": response,
            "adversarial_answer": item.get("adversarial_answer", ""),
            "speaker_1_memories": speaker_1_memories,
            "speaker_2_memories": speaker_2_memories,
            "speaker_1_summary_memory": "",
            "speaker_2_summary_memory": "",
            "speaker_1_selected_memory_ids": speaker_1_ids,
            "speaker_2_selected_memory_ids": speaker_2_ids,
            "num_speaker_1_memories": len(speaker_1_memories),
            "num_speaker_2_memories": len(speaker_2_memories),
            "speaker_1_memory_time": speaker_1_time,
            "speaker_2_memory_time": speaker_2_time,
            "query_variant_time": max(0.0, query_variant_time),
            "evidence_selection_time": evidence_selection_time,
            "response_time": response_time,
            "review_time": review_time,
            "total_llm_time": response_time + review_time,
            "review_trigger_reason": review_trigger_reason,
            "llm_call_counts": llm_call_counts,
            "llm_token_counts": llm_token_counts,
            "question_total_time": time.time() - started_at,
            "retrieval_debug": {
                "strategy": self.config.strategy_name,
                "query_mode": "local",
                "evidence_selection_mode": "local" if self.config.enable_evidence_selection else "disabled",
                "review_mode": "gate" if self.config.enable_answer_review else "disabled",
                "review_trigger_reason": review_trigger_reason,
                "intent": intent,
                "speaker_1_selected_memory_ids": speaker_1_ids,
                "speaker_2_selected_memory_ids": speaker_2_ids,
                "selected_source_counts": dict(Counter(selected_sources)),
            },
        }
        return result

    def _context_memories(self, memories: list[dict], *, context: str) -> list[dict]:
        limit = self.config.review_context_top_k if context == "review" else self.config.answer_context_top_k
        return memories[:limit]

    def _answer_context(self, question: str, speaker_1_memories: list[dict], speaker_2_memories: list[dict]) -> dict:
        return {
            "speaker_1_memories": self._format_memories(speaker_1_memories, question=question),
            "speaker_2_memories": self._format_memories(speaker_2_memories, question=question),
        }

    def _format_memories(self, memories: list[dict], *, question: str) -> list[str]:
        lines = []
        for index, memory in enumerate(memories[: self.config.answer_context_top_k], start=1):
            metadata = memory.get("metadata", {}) or {}
            bits = [f"M{index}"]
            if metadata.get("memory_source"):
                bits.append(f"src={metadata['memory_source']}")
            if metadata.get("time_anchor") or metadata.get("timestamp"):
                bits.append(f"t={metadata.get('time_anchor') or metadata.get('timestamp')}")
            text = normalize_text(memory.get("memory"))
            if metadata.get("answer_constraints"):
                text += f" constraints={', '.join(str(item) for item in metadata['answer_constraints'])}"
            if metadata.get("resolved_time"):
                text += f" resolved_time={metadata['resolved_time']}"
            lines.append(f"[{' '.join(bits)}] {text}")
        return lines

    def _local_answer(self, question: str, memories: list[dict], intent: dict) -> str:
        if not self.config.enable_local_answer_refine:
            return ""
        if intent.get("expects_temporal_answer"):
            for memory in memories:
                metadata = memory.get("metadata", {}) or {}
                if metadata.get("resolved_time") and contract_matches_query(question, memory, intent):
                    return str(metadata["resolved_time"])
        if self.config.enable_light_aggregation and (intent.get("has_list_signal") or intent.get("has_aggregation_signal")):
            for memory in memories:
                metadata = memory.get("metadata", {}) or {}
                if metadata.get("count") is not None and contract_matches_query(question, memory, intent):
                    return str(metadata["count"])
        for memory in memories:
            metadata = memory.get("metadata", {}) or {}
            constraints = [normalize_text(item) for item in metadata.get("answer_constraints", []) or []]
            if constraints and contract_matches_query(question, memory, intent) and metadata.get("expected_answer_form") == "entity_alias":
                return constraints[0]
        return ""

    def _review_if_needed(
        self,
        question: str,
        draft_answer: str,
        speaker_1_memories: list[dict],
        speaker_2_memories: list[dict],
        *,
        existing_reason: str | None,
    ) -> tuple[str, str | None]:
        if existing_reason == "local_refine":
            return draft_answer, existing_reason
        if not self.config.enable_answer_review:
            return draft_answer, "review_disabled"
        if self._answer_is_supported(draft_answer, speaker_1_memories + speaker_2_memories):
            return draft_answer, "skipped_supported"
        intent = classify_query_intent(question)
        should_review = draft_answer == "N/A" or intent.get("has_temporal_signal") or intent.get("has_list_signal") or intent.get("has_yes_no_signal")
        if not should_review:
            return draft_answer, "skipped_unsupported"
        reviewed, reason = self.llm.review(
            question=question,
            draft_answer=draft_answer,
            speaker_1_memories=self._context_memories(speaker_1_memories, context="review"),
            speaker_2_memories=self._context_memories(speaker_2_memories, context="review"),
        )
        return reviewed, reason or "reviewed"

    def _answer_is_supported(self, answer: str, memories: list[dict]) -> bool:
        normalized_answer = normalize_text(answer).casefold()
        if not normalized_answer or normalized_answer == "n/a":
            return False
        for memory in memories:
            searchable = f"{memory.get('memory', '')} {metadata_blob(memory)}".casefold()
            if normalized_answer in searchable:
                return True
        return False

