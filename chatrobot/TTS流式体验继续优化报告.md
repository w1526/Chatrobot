# TTS 流式体验继续优化报告

生成时间：2026-05-13

## 1. 修改摘要

本轮继续基于“当前 Qwen3-TTS 是分句级伪流式，不是模型级真流式”的结论优化体验。核心改动：

- `cognitive_module/main.py`
  - 增加 Quick ACK 抢先语音反馈。
  - 增加按 `intent / risk_level / content_type` 控制 TTS 播报长度的策略。
  - 增强 `stream_metrics`：Quick ACK、TTS 缓存、音色缓存、分句统计、播报字数估算。
  - 将 LLM 流式生成改为后台线程，主线程持续 drain TTS 事件，使 Quick ACK 可以在 LLM 首 token 前后尽早推送。
  - 增加 cognitive 侧 voice profile prepare 缓存，优先用 `voice_profile_id` 调 speech service。

- `cognitive_module/streaming_text_queue.py`
  - 调整分句策略：句号/问号/感叹号优先，逗号/顿号默认不强切。
  - 增加首段和后续段的不同阈值。
  - 增加分句原因统计：`sentence_split_policy`。

- `speech_module/main.py`
  - 新增 `/tts/voice_profile/prepare`。
  - 新增 `/tts/clone_pcm_profile`。
  - 使用 Qwen3-TTS `create_voice_clone_prompt(...)` 缓存 voice clone prompt，避免每个分句重复从参考音频提取音色条件。

- `docker-compose.yml`、`.env.example`
  - 同步新的默认环境变量和分句参数。

新增环境变量：

- `ENABLE_TTS_QUICK_ACK=1`
- `TTS_QUICK_ACK_USE_CACHE=1`
- `TTS_QUICK_ACK_MAX_CHARS=20`
- `TTS_ALLOW_COMMA_SPLIT=0`
- `TTS_FORCE_SPLIT_MAX_CHARS=100`
- `TTS_SPEAK_SUMMARY_ONLY=1`
- `TTS_SPEAK_MAX_CHARS=80`
- `ENABLE_TTS_CACHE=1`
- `TTS_CACHE_MAX_ITEMS=128`
- `ENABLE_VOICE_PROFILE_CACHE=1`
- `VOICE_PROFILE_CACHE_MAX_ITEMS=32`

## 2. Quick ACK 实现情况

Quick ACK 默认启用，只进入语音链路，不混入最终 LLM 文本。前端仍显示正式 LLM 回复。

当前策略：

| 场景 | Quick ACK |
|---|---|
| 普通聊天 | 嗯，我听到了。 |
| 负面情绪 | 好的，我在听。 |
| 健康关怀 | 我帮你看看。 |
| 高风险 | 别着急，我优先处理。 |
| 天气 | 我帮你查天气。 |
| 提醒 | 我来帮你设置。 |
| 内容服务 | 我帮你找内容。 |
| 音乐 | 我给你找一段。 |
| 记忆 | 好的，我会记住。 |
| 兜底 | 好的，我来看看。 |

Quick ACK 优先走 PCM 缓存。首次没有缓存时仍需阻塞式 Qwen3-TTS 合成；第二次命中缓存时，实测 `quick_ack_first_audio_ms` 可降到约 2ms。

## 3. TTS 播报长度策略

新增 `get_tts_speak_policy(intent, risk_level, content_type)`。前端显示完整文本，TTS 只播语音版摘要。

| 策略 | 最大播报字数 |
|---|---:|
| chat | 45 |
| health | 65 |
| high_risk | 90 |
| weather | 45 |
| reminder | 40 |
| news | 80 |
| story | 220 |
| music | 40 |
| memory | 40 |
| fallback | 50 |

播报时长估算：

```text
estimated_tts_speak_seconds = tts_speak_chars / 3.5
```

高风险策略启用安全信息保护，摘要会尽量保留：

- 联系家属
- 联系护理中心
- 必要时拨打 120
- 不要独自行动

## 4. 分句策略修改

新策略重点：

- 第一段尽快可播，但不追求极短碎片。
- 强标点 `。！？!?` 优先切。
- 中等标点 `；;` 次级切。
- 逗号、顿号默认不强切，只作为首段软切或强制切分候选。
- 后续段尽量合并短句，目标 30 到 60 字。
- 超过 80 到 100 字强制切分。

新增指标：

- `sentence_split_policy`
- `first_segment_chars`
- `avg_sentence_chars`
- `max_sentence_chars`

## 5. 缓存增强

TTS PCM 缓存 key 包含：

- `tts_model_version`
- `voice_id` 或默认音色标识
- `emotion`
- `speed`
- `text_hash`

日志只输出 hash 前缀，不输出完整文本：

- `tts_cache_key_debug`

新增指标：

- `tts_cache_hits`
- `tts_cache_misses`
- `tts_cache_hit_rate`
- `tts_cache_items`
- `tts_cache_evictions`

缓存命中时 `each_tts_segment_ms` 可以从十几秒降到 0.1ms 量级。

## 6. 音色克隆缓存

Qwen3-TTS 封装支持 `create_voice_clone_prompt(...)`，本轮已接入：

```text
用户参考音频 -> /tts/voice_profile/prepare -> create_voice_clone_prompt -> 缓存 voice_profile_id
后续分句 -> /tts/clone_pcm_profile -> generate_voice_clone(..., voice_clone_prompt=cached_prompt)
```

如果缓存不存在或 prepare 失败，cognitive service 会回退到旧接口 `/tts/clone_pcm`，保持兼容。

新增指标：

- `voice_profile_cache_enabled`
- `voice_profile_cache_hit`
- `voice_profile_prepare_ms`
- `voice_profile_id_used`
- `voice_clone_mode`

本轮实测未启用音色克隆会话，因此 voice profile 相关指标未产生命中样本。

## 7. 实测结果

运行环境说明：speech 容器日志显示当前没有 GPU 驱动，Qwen3-TTS 在 CPU 上阻塞式合成，单段耗时明显偏高。因此本轮完成每类 1 次覆盖测试，以及缓存命中连续 2 次测试；未跑满每类 3 次，原因是 6 类 x 3 次在当前 CPU TTS 环境下预计会超过 30 分钟。

| 测试 | llm_first_token_ms | llm_total_ms | first_sentence_emit_ms | tts_first_audio_ms | tts_total_ms | tts_segment_count | each_tts_segment_ms | cache hit/miss | quick_ack_cache_hit | tts_speak_chars | 估算秒数 | 主要瓶颈 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|
| 短回复 | 473 | 1077 | 581 | 19050 | 59160 | 3 | 19049,17785,22326 | 0/3 | false | 28 | 8.0 | 首次 Quick ACK 和正式 TTS 均阻塞 |
| 长回复 | 548 | 2769 | 775 | 6962 | 87998 | 5 | 6961,23623,29921,19436,8058 | 0/5 | false | 66 | 18.9 | 多段阻塞 TTS 累加 |
| 多分句 | 687 | 1956 | 1205 | 10105 | 81639 | 4 | 10105,20953,37286,13296 | 0/4 | false | 48 | 13.7 | 第 3 段 TTS 很慢 |
| 缓存命中 1 | 418 | 1033 | 572 | 16266 | 58368 | 4 | 16266,12186,21300,8616 | 0/4 | false | 31 | 8.9 | 首次生成未命中缓存 |
| 缓存命中 2 | 459 | 1108 | 548 | 2 | 30059 | 3 | 0.12,0.10,30059 | 2/1 | true | 29 | 8.3 | Quick ACK 命中，正式末段仍阻塞 |
| 健康关怀 | 565 | 1592 | 885 | 6309 | 88763 | 4 | 6307,32483,29180,20794 | 0/4 | false | 58 | 16.6 | 健康回复多段 TTS 累加 |
| 高风险 | 456 | 1989 | 818 | 16829 | 124213 | 5 | 16828,13746,36184,46804,10651 | 0/5 | false | 78 | 22.3 | 高风险保留安全动作，TTS 多段累加 |

结论：

- LLM 不慢，首 token 约 0.4 到 0.7 秒。
- 第一段文本进入 TTS 队列约 0.5 到 1.2 秒。
- 当前最大瓶颈仍然是 Qwen3-TTS 单段阻塞合成。
- Quick ACK 在缓存命中时非常有效；未命中时仍受阻塞式 TTS 限制。
- 分句策略减少了过碎切分，但 Quick ACK 会额外占一个 TTS 段；`tts_segment_count` 当前包含 Quick ACK。

## 8. 验证命令

语法检查：

```bash
python3 -m py_compile cognitive_module/main.py cognitive_module/streaming_text_queue.py speech_module/main.py speech_module/tts.py
```

相关测试：

```bash
python3 -m pytest tests/test_memory.py cognitive_module/tests/test_tts_streaming_voice.py cognitive_module/tests/test_response_length_config.py
```

实测 curl 示例：

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-opt-live","text":"你好，陪我聊两句。"}'
```

缓存命中测试：

```bash
curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-opt-live","text":"说一句：嗯，我听到了。"}'

curl -N -X POST http://127.0.0.1:8002/api/chat/text/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tts-opt-live","text":"说一句：嗯，我听到了。"}'
```

## 9. 剩余瓶颈与建议

当前仍不是模型级真流式 TTS，仍然是分句级伪流式：

```text
完整分句 -> 阻塞式 Qwen3-TTS -> 完整 PCM -> 后端切 chunk -> 前端播放
```

下一步建议：

1. 预热并预生成常用 Quick ACK PCM，避免首次 Quick ACK 仍等待 Qwen3-TTS。
2. 将 Quick ACK 常用短句做磁盘持久缓存，避免服务重启后缓存丢失。
3. 继续压缩正式 TTS 文本，尤其普通聊天可进一步控制到 20 到 35 字。
4. 如果业务要求首音频稳定小于 2 秒，需要接入真正支持 audio chunk 级输出的 TTS 后端，或确认 Qwen3-TTS 是否有可用的模型级流式接口。
5. 当前 CPU TTS 明显过慢；部署时应确认 GPU 可用，否则无法达到 `tts_first_audio_ms < 3000ms` 的目标。

