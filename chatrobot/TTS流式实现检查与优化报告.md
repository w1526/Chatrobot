# TTS流式实现检查与优化报告

生成日期：2026-05-13

## 1. 当前结论

当前项目的 Qwen3 TTS **不是模型级 / token级 / audio chunk级真流式 TTS**，而是 **分句级伪流式**。

证据如下：

- `speech_module/main.py:_generate_custom_voice()` 调用 `model.generate_custom_voice(...)` 后等待完整 `wavs, sr` 返回，再写 WAV 文件；当 `include_pcm=True` 时，再把完整 `wavs[0]` 转成 `pcm_b64` 返回。
- `/tts/synthesize_pcm` 只是把一个完整句子的完整 PCM 作为 JSON/base64 返回，不是边推理边 yield PCM。
- `cognitive_module/main.py:TTSAudioEventStreamer` 收到完整 `pcm_b64` 后，再按 `TTS_STREAM_CHUNK_SIZE` 切成多个 `audio_chunk` 推给前端。
- 前端 AudioWorklet 是边收边播的；但它收到的第一块音频，已经是在后端完整合成该句之后。

因此当前慢点主要来自：**每个分句的阻塞式 Qwen3 TTS 合成**，如果回复被切成多段，还会形成多段串行 TTS 累加。

## 2. 相关代码位置

- 阻塞式 Qwen3 TTS 调用：`speech_module/main.py:_generate_custom_voice`
- 阻塞式音色克隆 TTS：`speech_module/main.py:_clone_voice_from_request`
- PCM endpoint：`speech_module/main.py:/tts/synthesize_pcm`、`/tts/clone_pcm`
- 分句队列：`cognitive_module/streaming_text_queue.py:TextSegmentQueue`
- 后端伪流式 TTS：`cognitive_module/main.py:TTSAudioEventStreamer`
- 后端 audio chunk 切分：`cognitive_module/main.py:_audio_events_from_tts_payload`
- 前端 AudioWorklet 播放：`frontend/index.html:handleTtsStreamEvent`
- Worklet FIFO：`frontend/audio-worklet/pcm-player-processor.js`

## 3. 本次修改内容

### 3.1 拆分计时

已把流式主路径中笼统的 `respond.llm` 拆开：

- `respond.llm`：现在只表示 LLM 文本流从请求到文本结束的时间。
- `respond.llm_first_token`：LLM 首 token 时间。
- `text_queue.first_sentence_emit`：第一段可播文本进入 TTS 队列的时间。
- `text_queue.done`：TTS 文本队列结束时间。
- `tts.first_audio`：第一段 TTS 完整 PCM 生成完成时间。
- `tts_synthesize`：全部 TTS 段合成耗时之和。
- `audio_push`：后端音频 chunk 推送完成时间。

同时在 `done` 事件中新增 `stream_metrics`，包含：

- `llm_request_start_ms`
- `llm_first_token_ms`
- `llm_text_done_ms`
- `llm_total_ms`
- `llm_output_chars`
- `llm_delta_count`
- `first_sentence_emit_ms`
- `sentence_segment_count`
- `each_sentence_chars`
- `text_queue_done_ms`
- `tts_first_request_ms`
- `tts_first_audio_ms`
- `tts_total_ms`
- `tts_segment_count`
- `each_tts_segment_ms`
- `max_tts_segment_ms`
- `avg_tts_segment_ms`
- `tts_output_audio_ms`
- `tts_output_bytes`
- `audio_push_first_chunk_ms`
- `audio_push_done_ms`
- `audio_chunk_count`
- `audio_total_bytes`
- `tts_cache_hits`
- `streaming_mode`
- `true_model_streaming`

这样可以直接回答：

- LLM 首 token 到底多久；
- 第一段文本多久进入 TTS；
- 第一段音频多久出来；
- 总共合成几段；
- 每段 TTS 分别耗时多少；
- 后端音频 chunk 推送有没有等全部 TTS 完成。

### 3.2 增加 TTS 播报精简

新增环境变量：

- `TTS_SPEAK_SUMMARY_ONLY=1`，默认开启。
- `TTS_SPEAK_MAX_CHARS=100`，默认普通播报最多约 100 字。

效果：

- 前端仍显示完整 LLM 文本；
- TTS 只播报前面适合语音播放的精简段落；
- 超过上限时，`stream_metrics.tts_speech_truncated=true`。

这能减少长回复导致的多段阻塞式 TTS 累加。

### 3.3 增加 TTS PCM 缓存

新增环境变量：

- `ENABLE_TTS_CACHE=1`，默认开启。
- `TTS_CACHE_MAX_ITEMS=128`。
- `TTS_MODEL_VERSION=qwen3_tts`，用于 cache key。

缓存 key：

```text
tts_model_version + voice_id/reference + emotion + text
```

命中缓存后，后端直接复用完整 PCM payload，再切 chunk 推给前端，不再请求 speech_service。`stream_metrics.tts_cache_hits` 会记录命中数量。

### 3.4 增加前端播放指标

前端新增：

- `frontend_first_audio_chunk_received_ms`
- `frontend_first_play_ms`
- `frontend_audio_buffer_underrun_count`

AudioWorklet 会定期回传 FIFO underrun 计数，用于观察前端是否因为 chunk 不连续而断流。

## 4. 耗时归因方式

新日志中可以这样判断瓶颈：

- `llm_first_token_ms` 高：LLM 首包慢，可能是模型/API排队或 prompt 预填充慢。
- `llm_total_ms` 高但 `tts_total_ms` 低：LLM 文本生成慢。
- `first_sentence_emit_ms` 高：文本分句策略太保守，迟迟没有可播句子。
- `tts_first_audio_ms` 高：第一段 TTS 阻塞合成慢。
- `each_tts_segment_ms` 多个值都高：TTS 单段推理慢。
- `tts_segment_count` 高：切句太碎，多段串行累加。
- `audio_push_done_ms` 高但 `tts_total_ms` 低：后端推送或客户端消费慢。
- `frontend_first_play_ms` 明显高于 `audio_push_first_chunk_ms`：前端播放初始化或 AudioWorklet 启动慢。

## 5. 仍未实现模型级真流式的原因

当前仓库内 Qwen3-TTS 封装暴露的是：

- `generate_custom_voice(...) -> (wavs, sr)`
- `generate_voice_clone(...) -> (wavs, sr)`

未发现当前业务代码调用到可持续 `yield pcm_chunk` / `yield audio_chunk` 的 generator 或 async generator。现有 `/tts/synthesize_pcm` 和 `/tts/clone_pcm` 均是请求级完整返回。

如果 Qwen3-TTS 上游模型库实际支持 generator，需要接入点应在：

- `speech_module/main.py` 中新增 `/tts/synthesize_stream` 或 `/tts/clone_stream`；
- 将 `_generate_custom_voice()` 内的阻塞调用替换或旁路为 generator；
- cognitive_service 的 `_post_tts_segment_pcm()` 需要改成可迭代读取 chunk；
- `TTSAudioEventStreamer` 需要在收到第一块 PCM 后立即转发，而不是等待完整 `pcm_b64`。

主要风险：

- 当前 Qwen3-TTS API 是否稳定支持流式不确定；
- 真流式需要处理取消、异常、采样率、chunk边界、WAV头、音色克隆缓存；
- 若模型仍需完整 acoustic token 后 vocoder，业务层无法凭空实现模型级真流式。

## 5.1 音色克隆与模型加载检查

模型加载方面：

- `speech_module/main.py:_load_tts_model()` 使用全局模型对象和 `TTS_LOCK`，模型不是每轮重新加载。
- speech service 启动时可通过 `QWEN_TTS_PRELOAD` / warmup 预加载；每轮请求主要是推理。

音色克隆方面：

- cognitive service 保存了 voice profile 元数据和参考音频路径；
- 但当前每个 voice clone TTS 片段仍会把参考音频文件 POST 到 `/tts/clone_pcm`；
- `speech_module/main.py:_clone_voice_from_request()` 每次调用 `model.generate_voice_clone(...)`，当前代码没有显式缓存 speaker embedding / x-vector。

结论：模型本身没有每轮重复加载，但音色克隆存在“每个片段重复读取/发送参考音频、重复计算克隆条件”的优化空间。后续建议在 speech_service 增加 `voice_id -> speaker_embedding/x_vector` 缓存，用户上传音色时预计算，后续片段只传 `voice_id`。

## 6. 验证方式

已执行：

```bash
python3 -m py_compile cognitive_module/main.py cognitive_module/streaming_text_queue.py speech_module/main.py speech_module/tts.py
python3 -m pytest tests/test_memory.py cognitive_module/tests/test_tts_streaming_voice.py cognitive_module/tests/test_response_length_config.py
```

结果：55 个测试通过。

建议继续做以下手工/接口验证：

### 6.1 短回复测试

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-short","text":"你好，陪我聊两句。"}'
```

观察 `done.stream_metrics`：

- `llm_first_token_ms < 1500`
- `first_sentence_emit_ms < 2500`
- `tts_first_audio_ms < 3000`
- `tts_segment_count` 通常为 1

### 6.2 长回复测试

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-long","text":"给我详细讲讲老年人睡眠不好应该怎么调整。"}'
```

观察：

- 前端文本应完整显示；
- `tts_speech_truncated=true` 时说明 TTS 已只播精简版；
- `tts_segment_count` 不应因长文本无限增加。

### 6.3 多分句测试

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-multi","text":"你用三句话安慰我一下。"}'
```

观察：

- `sentence_segment_count`
- `each_sentence_chars`
- `each_tts_segment_ms`
- `max_tts_segment_ms`

### 6.4 缓存命中测试

连续请求同一句：

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-cache","text":"说一句：嗯，我听到了。"}'
```

第二次查看：

- `tts_cache_hits` 是否大于 0；
- `each_tts_segment_ms` 是否明显下降。

### 6.5 前端音频播放测试

浏览器打开前端后发起文本或语音对话，查看 timing 面板中的：

- `frontend_first_audio_chunk_received_ms`
- `frontend_first_play_ms`
- `frontend_audio_buffer_underrun_count`

目标是：

- `frontend_first_play_ms < 4000～6000ms`
- underrun 计数不持续高速增长。

## 7. 优化目标

后续以以下指标为目标：

- `llm_first_token_ms < 1500ms`
- `first_sentence_emit_ms < 2500ms`
- `tts_first_audio_ms < 3000ms`，理想 `< 1500ms`
- `frontend_first_play_ms < 4000～6000ms`
- 普通短回复完整语音输出 `< 8000～12000ms`

## 8. 总结

这次检查确认：此前 `respond.llm` 在流式路径中确实混入了 TTS 和音频收尾等待，命名会误导排障。现在已拆分计时，并增加 TTS 精简播报、PCM 缓存和前端播放指标。短期瓶颈大概率仍是 Qwen3-TTS 单段阻塞合成；长期若要真正降低首音频，需要接入模型级 generator 或替换为真正支持流式 PCM 输出的 TTS 服务。
