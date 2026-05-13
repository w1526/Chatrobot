# TTS 分句策略优化测试报告

## 优化前

- 任意句末符号 `。！？!?；;，,、\n` 在达到 `TTS_SEGMENT_MIN_CHARS` 后都可能切分。
- 无首段特殊策略，短回复通常要等更多 token 或最终 flush。
- 无标点文本只在 `TTS_SEGMENT_MAX_CHARS` 后强制切分。

## 优化后

- 强切分符：`。！？!?；;\n`，达到最小长度后立即切分。
- 弱切分符：`，,`，达到目标长度后才切分，避免过碎。
- 极弱切分符：`、`，接近目标长度才切分。
- 首段更激进：默认 `4/24/50`，降低首包 TTS 延迟。
- 后续更稳定：默认 `8/45/80`，减少播放碎片感。
- 无标点文本先在 `target_chars` 后寻找软分隔符，超过 `max_chars` 必切。
- LLM 结束仍执行 `final_flush`。
- 新增 debug 日志：记录切分原因、长度、是否首段、文本预览。

## 配置项

- `TTS_FIRST_SEGMENT_MIN_CHARS`
- `TTS_FIRST_SEGMENT_TARGET_CHARS`
- `TTS_FIRST_SEGMENT_MAX_CHARS`
- `TTS_SEGMENT_MIN_CHARS`
- `TTS_SEGMENT_TARGET_CHARS`
- `TTS_SEGMENT_MAX_CHARS`

## 测试结果

- `python3 -m py_compile cognitive_module/streaming_text_queue.py cognitive_module/tests/test_tts_streaming_voice.py`：通过
- `python3 -m unittest cognitive_module.tests.test_tts_streaming_voice`：13 个测试通过
- `python3 -m unittest speech_module.tests.test_tts_pcm_endpoint`：2 个测试通过
- `docker compose config`：通过，新增分句配置可展开到 `cognitive_service`

测试中主服务导入阶段出现 Redis / sentence_transformers 降级日志，服务按现有 fallback 继续运行，未影响本次测试结果。
