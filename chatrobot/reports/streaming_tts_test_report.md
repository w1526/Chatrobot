# Streaming TTS 改造测试报告

生成时间：2026-05-06

## 1. 改造目标

把语音回复链路从“完整 LLM 文本 -> 完整 TTS wav -> 前端完整播放”改为：

LLM 流式输出 -> 文本分句队列 -> 分句 TTS 生成 -> WebSocket 推送 PCM chunk -> 前端 AudioWorklet FIFO 播放。

本次重点降低用户听到第一段语音的等待时间，同时保留原有 `/api/chat/text/stream`、`/api/chat/audio/stream`、`/tts/synthesize` 非流式 fallback。

## 2. 修改文件

- `cognitive_module/streaming_text_queue.py`
- `cognitive_module/main.py`
- `speech_module/main.py`
- `speech_module/tts.py`
- `frontend/index.html`
- `frontend/audio-worklet/pcm-player-processor.js`
- `cognitive_module/tests/test_streaming_text_queue.py`
- `cognitive_module/tests/test_streaming_tts_ws.py`
- `cognitive_module/tests/live_streaming_smoke.py`
- `speech_module/tests/test_tts_pcm_endpoint.py`

## 3. 新增模块

- `TextSegmentQueue`：把 LLM token/text delta 按中文/英文标点和最大长度切成适合 TTS 的片段。
- `/tts/synthesize_pcm`：Qwen3-TTS 单片段合成后返回 `pcm_s16le`。
- `/ws/chat/stream-tts`：WebSocket 流式语音接口，发送 `text_delta`、`tts_segment_start`、`audio_meta`、`audio_chunk`、二进制 PCM frame、`tts_segment_end`、`done`、`error`。
- `PCMPlayerProcessor`：AudioWorklet FIFO 播放器，队列为空时输出静音，支持 clear。

## 4. 后端流式链路

`/ws/chat/stream-tts` 在不改写 LangGraph 图结构的前提下复用现有节点：方言归一化、情绪、意图槽位、记忆、MCP、Units、action、回复后处理、记忆写入、voice_output、digital_human。

LLM 生产线程持续写入 `TextSegmentQueue`，可播文本片段进入 `asyncio.Queue`。TTS worker 按 `segment_id` 顺序消费文本片段，调用 `synthesize_tts_pcm()`，再把 PCM 按 8192 bytes 分块推送给 WebSocket writer。

取消逻辑：同一 `session_id` 新建流会取消旧流；前端停止按钮会关闭 WebSocket、清空 AudioWorklet 队列并停止 fallback audio。

## 5. 前端播放链路

前端优先使用 WebSocket。收到 `audio_meta` 后初始化 `AudioContext + AudioWorkletNode`，收到二进制 PCM frame 后转换为 `Float32Array` 并送入 Worklet FIFO。Worklet 的 `process()` 持续取样播放，队列空时补静音，避免每个 chunk 单独创建 `AudioBufferSourceNode` 导致间隙。

如果浏览器不支持 AudioWorklet，前端会使用后端同时保留的 `audio_url` 走原完整 WAV 播放 fallback。

## 6. Streaming 级别说明

当前是“分句级 streaming / pseudo streaming”，不是 Qwen3-TTS token-level streaming。

原因：项目内现有 Qwen3-TTS 封装只暴露阻塞式 `generate_custom_voice()`，未发现可直接消费的 audio token/chunk generator。当前实现已经把接口、队列、WebSocket、前端播放统一成 PCM chunk 模式；后续如果接入 vLLM-Omni 或 Qwen3-TTS 原生 generator，只需替换 TTS worker 内部生成 chunk 的部分。

## 7. 音频格式

- `sample_rate`: 以 Qwen3-TTS 实际返回为准，实测 24000
- `channels`: 1
- `format`: `pcm_s16le`
- `transport`: WebSocket JSON control message + binary PCM frame
- `chunk_size`: 8192 bytes

## 8. 测试命令与结果

运行环境均在 Docker 容器内：

```bash
docker exec chat_cognitive python -m py_compile /app/main.py /app/streaming_text_queue.py /app/speech_module/tts.py
docker exec chat_speech conda run -n speech_env python -m py_compile /app/main.py
```

结果：通过。

```bash
docker exec chat_cognitive python -m unittest discover -s /app/tests -p 'test_streaming*.py'
```

结果：6 tests OK。覆盖分句队列和 WebSocket 事件协议。

```bash
docker exec chat_speech conda run -n speech_env python -m unittest discover -s /app/tests -p 'test_tts*.py'
```

结果：1 test OK。覆盖 `/tts/synthesize_pcm` 返回契约。

```bash
docker exec chat_speech conda run -n speech_env python -c "...requests.post('/tts/synthesize_pcm'...)"
```

结果：`status=200`，`pcm_bytes=38400`，`sample_rate=24000`，`format=pcm_s16le`，`generate_ms=1766.42`，`total_ms=1873.43`。

```bash
docker exec chat_cognitive python /app/tests/live_streaming_smoke.py
```

结果：真实 LLM + 真实 Qwen3-TTS WebSocket 冒烟通过。收到 `text_delta`、`tts_segment_start`、`audio_meta`、`audio_chunk`、二进制 PCM、`tts_segment_end`、`done`。

```bash
docker exec chat_cognitive python -c ".../api/chat/audio/transcribe..."
```

结果：ASR-only 入口通过，`ok=True`，转录文本为“好的，我来给您播放一句测试语音，请稍等一下哦。”，包含 ASR 与情绪节点 timing。

前端静态检查：

```bash
docker exec chat_cognitive python -c "...检查 index.html 与 pcm-player-processor.js..."
```

结果：WebSocket endpoint、AudioWorklet 加载、PCM16->Float32 转换、停止清空、processor 注册均存在。

## 9. 性能指标

真实 WebSocket 冒烟数据：

- LLM 首 token 延迟：1224.86 ms
- 第一个 TTS 文本片段产生时间：1231.50 ms
- 第一个音频 chunk 返回时间：6776.22 ms
- 前端开始播放时间：未在真实浏览器内自动测量；理论上收到第一个二进制 PCM frame 后即可进入 AudioWorklet 队列
- 完整语音生成/推送时间：6789.39 ms
- 单句 Qwen3-TTS PCM 端点实测：约 1.88 s

体验差异：TTS 不再等待完整回复结束后才开始，而是在第一句文本片段出来后立即进入 TTS 队列。当前首音频主要受单句 Qwen3-TTS 阻塞生成时间影响。

## 10. 已知问题

- 当前不是 token-level TTS streaming；Qwen3-TTS 单片段内部仍是阻塞式生成。
- `speech_service` 的 compose 配置没有 bind mount `speech_module` 源码。本次已将修改后的 `/app/main.py` 同步到当前 `chat_speech` 容器并重启验证；若重新创建容器，需要执行 `docker compose up -d --build speech_service cognitive_service`。
- 容器内没有 Node.js/浏览器运行环境，因此未做真实浏览器听感自动化；已完成前端静态链路检查，需在浏览器手动确认无明显断裂。

## 11. 后续优化建议

- 接入 Qwen3-TTS 原生 generator 或 vLLM-Omni streaming serving，实现真正 audio-token/chunk 级首包。
- TTS worker 支持更细粒度取消，模型生成中断能力取决于底层推理框架。
- 前端增加播放队列水位显示和 underrun 计数，便于继续优化 chunk 大小与首包策略。
- 将 `speech_service` 改为开发期 bind mount `./speech_module:/app`，避免源码改动后必须 rebuild/copy。
