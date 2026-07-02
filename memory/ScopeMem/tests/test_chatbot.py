from pathlib import Path


class FakeMemory:
    def __init__(self):
        self.search_calls = []
        self.add_calls = []
        self.reset_calls = 0
        self.close_calls = 0

    def search(self, query, *, user_id, top_k=None, filters=None):
        self.search_calls.append({"query": query, "user_id": user_id, "top_k": top_k, "filters": filters})
        if user_id == "Alice_0":
            return {"results": [{"memory": "Alice likes hiking.", "metadata": {"memory_source": "preference"}}]}
        return {"results": [{"memory": "ScopeBot promised to remember Alice's hiking plans.", "metadata": {}}]}

    def add(self, messages, *, user_id=None, metadata=None, parallel=True):
        self.add_calls.append({"messages": messages, "user_id": user_id, "metadata": metadata, "parallel": parallel})
        return {"num_memories": 2}

    def stats(self):
        return {"num_memories": 2}

    def reset(self):
        self.reset_calls += 1

    def close(self):
        self.close_calls += 1


class FakeChatClient:
    def __init__(self):
        self.calls = []

    def chat(self, messages, *, temperature=0.0, timeout=None):
        self.calls.append({"messages": messages, "temperature": temperature, "timeout": timeout})
        return "You told me you like hiking.", {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}


class MarkdownChatClient(FakeChatClient):
    def chat(self, messages, *, temperature=0.0, timeout=None):
        self.calls.append({"messages": messages, "temperature": temperature, "timeout": timeout})
        return "### 推荐 😊\n\n* **峨眉山**：很适合玩。\n* **成都**：也不错。", {"total_tokens": 8}


def test_memory_chatbot_retrieves_replies_and_batches_raw_session_turns():
    from scopemem.chatbot import MemoryChatbot

    memory = FakeMemory()
    chat_client = FakeChatClient()
    bot = MemoryChatbot(
        memory=memory,
        chat_client=chat_client,
        user_name="Alice",
        assistant_name="ScopeBot",
        user_id="Alice_0",
        assistant_user_id="ScopeBot_0",
        session_key="chat_session",
        top_k=3,
        batch_turns=2,
        add_parallel=False,
    )

    result = bot.reply("Please remember that I like hiking.")
    second = bot.reply("What do I like?")

    assert result["response"] == "You told me you like hiking."
    assert [call["user_id"] for call in memory.search_calls] == ["Alice_0", "ScopeBot_0", "Alice_0", "ScopeBot_0"]
    prompt = chat_client.calls[0]["messages"][0]["content"]
    assert "Alice likes hiking." in prompt
    assert "ScopeBot promised" in prompt
    assert result["add_result"] == {
        "queued": True,
        "flushed": False,
        "pending_turns": 1,
        "pending_messages": 2,
    }
    assert second["add_result"]["queued"] is True
    assert second["add_result"]["flushed"] is True
    assert second["add_result"]["memory_add"] == {"num_memories": 2}
    added = memory.add_calls[0]["messages"]
    assert [message["speaker"] for message in added] == ["Alice", "ScopeBot", "Alice", "ScopeBot"]
    assert [message["role"] for message in added] == ["user", "assistant", "user", "assistant"]
    assert [message["text"] for message in added] == [
        "Please remember that I like hiking.",
        "You told me you like hiking.",
        "What do I like?",
        "You told me you like hiking.",
    ]
    assert added[0]["user_id"] == "Alice_0"
    assert added[1]["user_id"] == "ScopeBot_0"
    assert added[0]["session_key"] == "chat_session"
    assert added[3]["dia_id"] == "turn_2_assistant"
    assert memory.add_calls[0]["metadata"] == {"speaker_a": "Alice", "speaker_b": "ScopeBot"}
    assert result["usage"]["total_tokens"] == 17


def test_memory_chatbot_prompts_and_cleans_simple_plain_replies():
    from scopemem.chatbot import MemoryChatbot

    memory = FakeMemory()
    chat_client = MarkdownChatClient()
    bot = MemoryChatbot(memory=memory, chat_client=chat_client)

    result = bot.reply("四川有什么好玩的？")

    prompt = chat_client.calls[0]["messages"][0]["content"]
    assert "plain text" in prompt
    assert "Do not use Markdown" in prompt
    assert "Do not use emoji" in prompt
    assert "natural conversation between two people" in prompt
    assert "Do not lecture" in prompt
    assert "Do not write a guide" in prompt
    assert "1-3 short sentences" in prompt
    assert result["response"] == "推荐 峨眉山: 很适合玩。 成都: 也不错。"
    assert "#" not in result["response"]
    assert "*" not in result["response"]
    assert "😊" not in result["response"]


def test_memory_chatbot_can_filter_non_durable_questions_but_keeps_short_history():
    from scopemem.chatbot import MemoryChatbot

    memory = FakeMemory()
    chat_client = FakeChatClient()
    bot = MemoryChatbot(
        memory=memory,
        chat_client=chat_client,
        history_max_turns=1,
        remember_non_durable_turns=False,
    )

    result = bot.reply("What do I like?")
    second = bot.reply("Can you say that again?")

    assert result["add_result"] == {"skipped": True, "reason": "non_durable_turn"}
    assert second["add_result"] == {"skipped": True, "reason": "non_durable_turn"}
    assert memory.add_calls == []
    second_prompt_messages = chat_client.calls[1]["messages"]
    assert {"role": "user", "content": "What do I like?"} in second_prompt_messages
    assert {"role": "assistant", "content": "You told me you like hiking."} in second_prompt_messages


def test_memory_chatbot_flushes_pending_turns_on_request_and_close():
    from scopemem.chatbot import MemoryChatbot

    memory = FakeMemory()
    bot = MemoryChatbot(memory=memory, chat_client=FakeChatClient(), batch_turns=3)

    result = bot.reply("My project codename is River.")

    assert result["add_result"]["pending_turns"] == 1
    assert memory.add_calls == []
    flush_result = bot.flush()
    assert flush_result == {
        "flushed": True,
        "pending_turns": 0,
        "pending_messages": 0,
        "messages_added": 2,
        "memory_add": {"num_memories": 2},
    }
    assert len(memory.add_calls) == 1

    bot.reply("My deadline is Friday.")
    bot.close()

    assert len(memory.add_calls) == 2
    assert memory.close_calls == 1


def test_memory_chatbot_defaults_to_eight_turn_batches():
    from scopemem.chatbot import MemoryChatbot
    from scopemem.chatbot.cli import build_arg_parser

    bot = MemoryChatbot(memory=FakeMemory(), chat_client=FakeChatClient())
    args = build_arg_parser().parse_args([])

    assert bot.batch_turns == 8
    assert args.batch_turns == 8


def test_memory_chatbot_reset_and_stats_delegate_to_memory():
    from scopemem.chatbot import MemoryChatbot

    memory = FakeMemory()
    bot = MemoryChatbot(memory=memory, chat_client=FakeChatClient())

    bot.reset()

    assert memory.reset_calls == 1
    stats = bot.stats()
    assert stats["num_memories"] == 2
    assert stats["pending_turns"] == 0
    assert stats["pending_messages"] == 0
    bot.close()
    assert memory.close_calls == 1


def test_chatbot_repl_prints_reply_errors_and_keeps_running(monkeypatch, capsys):
    from scopemem.chatbot.cli import run_repl

    class FailingBot:
        user_name = "Alice"
        assistant_name = "ScopeBot"

        def reply(self, user_text):
            raise RuntimeError("Ollama request failed for model missing:model")

    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    run_repl(FailingBot())

    output = capsys.readouterr().out
    assert "Error:" in output
    assert "Ollama request failed for model missing:model" in output


def test_build_chatbot_config_uses_session_context_defaults(tmp_path):
    from scopemem.chatbot import build_chatbot_config

    config = build_chatbot_config(
        sample_id="demo chat",
        run_dir=tmp_path,
        profile="longmemeval_s",
        top_k=9,
        add_batch_size=4,
    )

    assert config.sample_id == "demo chat"
    assert config.run_dir == tmp_path
    assert config.collection_name == "scopemem_chat_demo_chat"
    assert config.top_k == 9
    assert config.add_batch_size == 4
    assert config.store_episodic_chunks is True
    assert config.replace_similar_on_add is True
    assert config.enable_canonical_reflection is False
    assert config.enable_light_aggregation is True
    assert config.store_dir == Path(tmp_path) / "stores" / "demo chat"
