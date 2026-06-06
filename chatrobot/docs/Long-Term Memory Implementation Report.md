# Long-Term Memory Implementation Report

## 1. Architecture
- Short-term memory remains in `cognitive_module/main.py` via `self._session_memory`.
- Long-term memory now uses `LocalMem0Service -> EmbeddingService -> RedisVectorStore`.
- Retrieval merges `long_term`, `short_term`, and `summary` into `memory_retrieved`.
- Service startup now exposes memory mode and degradation state through `memory_health()` and `/api/memory/health`.

## 2. Changed Files
- `cognitive_module/main.py`
- `cognitive_module/requirements.txt`
- `docker-compose.yml`
- `.env.example`
- `memory/memory_extractor.py`
- `memory/memory_schema.py`
- `memory/embedding_service.py`
- `memory/redis_vector_store.py`
- `memory/local_mem0_service.py`
- `memory/memory_manager.py`
- `tests/test_memory.py`
- `docs/long_term_memory_implementation_report.md`

## 3. New APIs
- `GET /api/memory/health`
- `GET /api/memory/list?user_id=...`
- `POST /api/memory/search`
- `POST /api/memory/clear`
- `DELETE /api/memory/{memory_id}`
- `POST /api/memory/write_test`
- Existing chat flow continues to use the same LangGraph routes and does not require API changes.

## 4. Embedding Provider
- Priority for the current ScopeMem adapter: local BGE model -> DashScope when configured -> fail fast if neither backend is healthy.
- Configurable via `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL_PATH`, `DASHSCOPE_API_KEY`.
- Reported in health payload as `provider`, `vector_dim`, `ok`, and `degraded`.

## 5. Redis Index
- Index name: `chatrobot_memories`
- Vector dim: `512` by default
- Distance metric: `COSINE`
- Redis data is persisted through the compose volume, so a service restart reuses the same index and hashes.

## 6. Write Flow
1. Receive user text + assistant text.
2. Extract stable facts with rule-based extractor.
3. Embed each extracted memory.
4. Upsert into Redis vector store.
5. Deduplicate by `fact_key` when possible.
6. Skip greetings, weather chatter, and other low-value turns.

## 7. Retrieve Flow
1. Embed current query.
2. Search Redis by `user_id`.
3. Return top-k long-term memories.
4. Merge with short-term session memory.
5. Feed the merged structure into the LLM decision prompt.

## 8. Short + Long Merge
- `memory_retrieved = { long_term, short_term, summary }`
- Prompt builder reads that structure directly.
- `state["memory"]` still carries a flattened compatibility view for older paths.

## 9. Fallback Strategy
- If Redis/Mem0 init fails, use `FallbackMemoryService`.
- Fallback is in-process only and marked `degraded=true`.
- The service stays up even if Redis or embeddings are unavailable.

## 10. Tests and Results
- `python3 -m py_compile cognitive_module/main.py memory/*.py` passed.
- `pytest tests/test_memory.py -q` passed: `3 passed`.
- `docker compose config` passed.
- Live Redis smoke test was partially blocked by sandbox TCP restrictions to the running Docker container, so full HTTP curl validation was not completed in this session.
- Unit coverage includes extractor rules, Redis-backed service behavior via fakes, and fallback service health/list behavior.

## 11. Restart Verification
- The implementation is persistence-backed through Redis.
- Recreating the service process reuses the same Redis index and keys.
- User-facing verification should be done by writing memory, restarting `cognitive_service`, then querying the same `user_id`.
- A representative check is: write `user_id=wangca` with `我喜欢听川剧`, restart the service, then query `我喜欢听什么？`.

## 12. Remaining Gaps
- Full end-to-end curl validation still needs a permissive runtime environment.
- Local BGE embedding may require the mounted model path to exist in the container.
- DashScope embedding requires `DASHSCOPE_API_KEY`.
- If Redis is intentionally disabled, the system falls back cleanly but long-term persistence is no longer guaranteed.
