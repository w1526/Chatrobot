# TTS 流式与音色克隆测试报告

## 范围

- LLM token 文本分句队列：中文标点、逗号顿号、长文本无标点切分。
- TTS pseudo streaming：文本片段进入后台 TTS worker，输出 `audio_meta` / `audio_chunk` / `tts_segment_end`。
- 音色克隆状态：参考音频保存、格式/大小/时长校验、会话 `voice_id` 状态、重置默认音色。
- Speech service PCM 契约：默认音色 `/tts/synthesize_pcm` 与克隆音色内部 PCM payload。

## 已执行命令

```bash
python3 -m py_compile cognitive_module/main.py speech_module/main.py speech_module/tts.py cognitive_module/streaming_text_queue.py cognitive_module/tests/test_tts_streaming_voice.py speech_module/tests/test_tts_pcm_endpoint.py
python3 -m unittest cognitive_module.tests.test_tts_streaming_voice speech_module.tests.test_tts_pcm_endpoint
docker compose config
```

## 结果

- 编译检查：通过。
- 单元测试：8 tests OK。
- Docker compose 配置解析：通过。

## 说明

- 当前实现是“分句级 pseudo streaming”，不是 Qwen3-TTS token-level streaming；每个文本片段仍由 Qwen3-TTS 阻塞合成后再切 PCM chunk 推送。
- 音色克隆走真实接口链路：前端上传 -> cognitive_service 保存 reference audio/profile -> TTS worker 调 speech_service `/tts/clone_pcm` -> Qwen3-TTS Base `generate_voice_clone`。
- 本地测试使用 fake TTS 模型，不加载真实 Qwen3-TTS 权重；真实端到端首包延迟取决于 speech_service 模型加载与单片段推理耗时。
