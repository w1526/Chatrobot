from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scopemem import ScopeMemConfig, ScopeMemory
from scopemem.llms import ChatClient
from scopemem.memory.text import normalize_text


CHAT_SYSTEM_PROMPT = """You are a warm conversational partner with durable memory.

Use the relevant memories below when they help answer the current message.
Do not claim that a memory exists unless it is present in the memory context.
If memories are irrelevant or absent, answer normally.
Make the reply feel like a natural conversation between two people.
Keep it simple, casual, and close to how someone would text or talk.
Use plain text only. Do not use Markdown, headings, bullet lists, tables, emoji, or emoticons.
Do not use emoji.
Prefer 1-3 short sentences unless the user explicitly asks for a detailed plan.
Do not lecture. Do not write a guide, report, itinerary, or comprehensive overview unless asked.
When giving recommendations, mention only one or two useful options and ask at most one natural follow-up question.
If the user sounds casual, respond casually. If they mention a personal preference or location, naturally use it.
"""

MARKDOWN_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001f5ff"
    "\U0001f600-\U0001f64f"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001faff"
    "\u2600-\u27bf"
    "]+",
)


def build_chatbot_config(
    *,
    sample_id: str = "chatbot",
    run_dir: str | Path = "runs/chatbot",
    profile: str = "longmemeval_s",
    top_k: int = 12,
    session_workers: int = 1,
    collection_prefix: str = "scopemem_chat",
    **overrides: Any,
) -> ScopeMemConfig:
    resolved_overrides = {"store_episodic_chunks": True, "replace_similar_on_add": True, **overrides}
    return ScopeMemConfig.for_sample(
        sample_id,
        run_dir=run_dir,
        profile=profile,
        top_k=top_k,
        session_workers=session_workers,
        collection_prefix=collection_prefix,
        **resolved_overrides,
    )


@dataclass
class MemoryChatbot:
    memory: ScopeMemory
    chat_client: ChatClient
    user_name: str = "User"
    assistant_name: str = "Assistant"
    user_id: str = "User_0"
    assistant_user_id: str = "Assistant_0"
    session_key: str = "chat_session"
    top_k: int = 8
    memory_max_chars: int = 3000
    temperature: float = 0.2
    add_parallel: bool = False
    history_max_turns: int = 6
    batch_turns: int = 8
    flush_on_close: bool = True
    remember_assistant_messages: bool = True
    remember_non_durable_turns: bool = True
    _turn_index: int = 0
    _history: list[dict[str, str]] | None = None
    _pending_messages: list[dict[str, Any]] | None = None
    _pending_turns: int = 0

    @classmethod
    def from_config(
        cls,
        config: ScopeMemConfig | None = None,
        *,
        run_dir: str | Path = "runs/chatbot",
        sample_id: str = "chatbot",
        profile: str = "longmemeval_s",
        user_name: str = "User",
        assistant_name: str = "Assistant",
        top_k: int = 8,
        memory_max_chars: int = 3000,
        temperature: float = 0.2,
        history_max_turns: int = 6,
        batch_turns: int = 8,
        flush_on_close: bool = True,
        remember_assistant_messages: bool = True,
        remember_non_durable_turns: bool = True,
        **config_overrides: Any,
    ) -> "MemoryChatbot":
        config = config or build_chatbot_config(
            sample_id=sample_id,
            run_dir=run_dir,
            profile=profile,
            top_k=max(top_k, 1),
            **config_overrides,
        )
        chat_client = ChatClient(
            provider=config.llm_provider,
            model=config.llm_model,
            timeout=config.answer_timeout_s,
            max_retries=config.chat_max_retries,
        )
        return cls(
            memory=ScopeMemory.from_config(config),
            chat_client=chat_client,
            user_name=user_name,
            assistant_name=assistant_name,
            user_id=f"{user_name}_0",
            assistant_user_id=f"{assistant_name}_0",
            session_key=f"{sample_id}_session",
            top_k=top_k,
            memory_max_chars=memory_max_chars,
            temperature=temperature,
            history_max_turns=history_max_turns,
            batch_turns=batch_turns,
            flush_on_close=flush_on_close,
            remember_assistant_messages=remember_assistant_messages,
            remember_non_durable_turns=remember_non_durable_turns,
        )

    def reply(self, user_text: str, *, timestamp: str | None = None) -> dict[str, Any]:
        text = normalize_text(user_text)
        if not text:
            raise ValueError("user_text must not be empty")

        memories = self._retrieve_memories(text)
        chat_messages = self._build_chat_messages(text, memories)
        response, usage = self.chat_client.chat(
            chat_messages,
            temperature=self.temperature,
        )
        assistant_text = clean_chat_response(response) or "I do not have a response yet."
        add_result = self._queue_turn_for_memory(text, assistant_text, timestamp=timestamp)
        self._append_history(text, assistant_text)
        return {
            "response": assistant_text,
            "memories": memories,
            "usage": usage,
            "add_result": add_result,
            "stats": self.stats(),
        }

    def reset(self) -> None:
        self.memory.reset()
        self._turn_index = 0
        self._history = []
        self._pending_messages = []
        self._pending_turns = 0

    def stats(self) -> dict[str, Any]:
        stats = dict(self.memory.stats())
        stats["pending_turns"] = self._pending_turns
        stats["pending_messages"] = len(self._pending_messages or [])
        return stats

    def close(self) -> None:
        try:
            if self.flush_on_close:
                self.flush()
        finally:
            self.memory.close()

    def flush(self) -> dict[str, Any]:
        pending_messages = list(self._pending_messages or [])
        if not pending_messages:
            return {
                "flushed": False,
                "pending_turns": 0,
                "pending_messages": 0,
                "messages_added": 0,
                "memory_add": None,
            }

        add_result = self.memory.add(
            pending_messages,
            metadata={"speaker_a": self.user_name, "speaker_b": self.assistant_name},
            parallel=self.add_parallel,
        )
        messages_added = len(pending_messages)
        self._pending_messages = []
        self._pending_turns = 0
        return {
            "flushed": True,
            "pending_turns": 0,
            "pending_messages": 0,
            "messages_added": messages_added,
            "memory_add": add_result,
        }

    def _retrieve_memories(self, query: str) -> list[dict]:
        user_results = self.memory.search(query, user_id=self.user_id, top_k=self.top_k)["results"]
        assistant_top_k = max(1, self.top_k // 2)
        assistant_results = self.memory.search(query, user_id=self.assistant_user_id, top_k=assistant_top_k)["results"]
        return user_results + assistant_results

    def _build_chat_messages(self, user_text: str, memories: list[dict]) -> list[dict[str, str]]:
        memory_context = render_memory_context(memories, max_chars=self.memory_max_chars)
        system_content = f"{CHAT_SYSTEM_PROMPT}\n{memory_context}".strip()
        return [
            {"role": "system", "content": system_content},
            *self._recent_history_messages(),
            {"role": "user", "content": user_text},
        ]

    def _queue_turn_for_memory(self, user_text: str, assistant_text: str, *, timestamp: str | None) -> dict:
        self._turn_index += 1
        if not self.remember_non_durable_turns and not should_remember_user_message(user_text):
            return {"skipped": True, "reason": "non_durable_turn"}

        turn_time = timestamp or datetime.now(timezone.utc).isoformat()
        messages = [
            {
                "role": "user",
                "speaker": self.user_name,
                "text": user_text,
                "timestamp": turn_time,
                "session_key": self.session_key,
                "dia_id": f"turn_{self._turn_index}_user",
                "user_id": self.user_id,
            }
        ]
        if self.remember_assistant_messages:
            messages.append(
                {
                    "role": "assistant",
                    "speaker": self.assistant_name,
                    "text": assistant_text,
                    "timestamp": turn_time,
                    "session_key": self.session_key,
                    "dia_id": f"turn_{self._turn_index}_assistant",
                    "user_id": self.assistant_user_id,
                }
            )
        if self._pending_messages is None:
            self._pending_messages = []
        self._pending_messages.extend(messages)
        self._pending_turns += 1
        if self._pending_turns >= max(1, self.batch_turns):
            flush_result = self.flush()
            return {"queued": True, **flush_result}
        return {
            "queued": True,
            "flushed": False,
            "pending_turns": self._pending_turns,
            "pending_messages": len(self._pending_messages),
        }

    def _append_history(self, user_text: str, assistant_text: str) -> None:
        if self._history is None:
            self._history = []
        self._history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )
        max_messages = max(0, self.history_max_turns) * 2
        if max_messages:
            self._history = self._history[-max_messages:]
        else:
            self._history = []

    def _recent_history_messages(self) -> list[dict[str, str]]:
        return list(self._history or [])


def render_memory_context(memories: list[dict], *, max_chars: int) -> str:
    if not memories:
        return "Relevant durable memories: none."

    lines = ["Relevant durable memories:"]
    used_chars = len(lines[0])
    for index, memory in enumerate(memories, start=1):
        text = normalize_text(memory.get("memory") or memory.get("text"))
        if not text:
            continue
        source = normalize_text((memory.get("metadata") or {}).get("memory_source"))
        suffix = f" ({source})" if source else ""
        line = f"{index}. {text}{suffix}"
        if used_chars + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used_chars += len(line) + 1
    if len(lines) == 1:
        return "Relevant durable memories: none."
    return "\n".join(lines)


def clean_chat_response(text: str) -> str:
    value = EMOJI_RE.sub("", str(text or ""))
    cleaned_lines = []
    for raw_line in value.splitlines():
        line = raw_line.strip()
        if not line or MARKDOWN_TABLE_SEPARATOR_RE.match(line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)
        line = re.sub(r"`([^`]*)`", r"\1", line)
        line = line.replace("|", " ")
        line = re.sub(r"\s*[:：]\s*", ": ", line)
        cleaned_lines.append(line)
    return normalize_text(" ".join(cleaned_lines))


def should_remember_user_message(text: str) -> bool:
    value = normalize_text(text).casefold()
    if not value:
        return False
    explicit_memory_request = "remember" in value
    statement_markers = (
        "my ",
        "i am ",
        "i'm ",
        "i like",
        "i love",
        "i prefer",
        "i live",
        "i work",
        "favorite",
        "deadline",
        "project",
        "codename",
        "birthday",
        "name is",
    )
    asks_question = value.endswith("?") or value.startswith(
        ("what ", "when ", "where ", "who ", "why ", "how ", "do ", "does ", "did ", "can ", "could ", "would ")
    )
    if asks_question and not explicit_memory_request:
        return False
    return explicit_memory_request or any(marker in value for marker in statement_markers) or not asks_question
