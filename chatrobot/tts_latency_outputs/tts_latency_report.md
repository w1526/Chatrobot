# Qwen3-TTS 时延测试报告

生成时间：2026-05-17 14:04:34

## 一、测试环境

- Python：`3.12.12 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 20:16:04) [GCC 11.2.0]`
- Platform：`Linux-6.8.0-90-generic-x86_64-with-glibc2.35`
- PyTorch：`2.10.0+cu128`
- CUDA available：`True`
- CUDA device：`NVIDIA GeForce RTX 3090`
- TTS 模型路径：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/speech/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- 输出目录：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs`
- 默认语言：`Chinese`
- 实际 speaker：`aiden`
- 默认 instruct：`用自然、亲切、适合陪伴老人的语气说`
- device_map：`cuda:0`
- dtype：`torch.bfloat16`
- 支持的 speakers：`['aiden', 'dylan', 'eric', 'ono_anna', 'ryan', 'serena', 'sohee', 'uncle_fu', 'vivian']`
- 支持的 languages：`['auto', 'chinese', 'english', 'french', 'german', 'italian', 'japanese', 'korean', 'portuguese', 'russian', 'spanish']`

## 二、总体结果

| 指标 | 数值 |
|---|---:|
| 模型加载耗时 | 13.631 秒 |
| 成功测试次数 | 12 |
| warmup 推理耗时 | 15.932 秒 |
| warmup 保存耗时 | 0.053 秒 |
| warmup 音频时长 | 3.840 秒 |
| warmup RTF | 4.149 |
| 首次正式推理耗时 | 16.538 秒 |
| 平均推理耗时 | 21.665 秒 |
| 最短推理耗时 | 16.538 秒 |
| 最长推理耗时 | 29.225 秒 |
| 平均保存耗时 | 0.042 秒 |
| 平均生成音频时长 | 6.213 秒 |
| 平均 RTF | 3.488 |
| 最小 RTF | 3.479 |
| 最大 RTF | 3.504 |
| 总推理耗时 | 259.985 秒 |
| 总生成音频时长 | 74.560 秒 |
| 整体 RTF | 3.487 |

## 三、RTF 说明

RTF = 推理耗时 / 生成音频时长。

- RTF < 1：生成速度快于实时播放
- RTF = 1：接近实时播放
- RTF > 1：生成速度慢于实时播放

## 四、逐条文本测试结果

| 序号 | 文本编号 | 重复轮次 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 采样率 | 输出文件 | 文本内容 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | 1 | 21 | 16.538 | 0.039 | 4.720 | 3.504 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat1.wav` | 你好，我是你的陪伴机器人，今天感觉怎么样？ |
| 2 | 1 | 2 | 21 | 20.104 | 0.039 | 5.760 | 3.490 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat2.wav` | 你好，我是你的陪伴机器人，今天感觉怎么样？ |
| 3 | 1 | 3 | 21 | 16.769 | 0.042 | 4.800 | 3.493 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat3.wav` | 你好，我是你的陪伴机器人，今天感觉怎么样？ |
| 4 | 2 | 1 | 27 | 19.537 | 0.039 | 5.600 | 3.489 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat1.wav` | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 5 | 2 | 2 | 27 | 17.598 | 0.045 | 5.040 | 3.492 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat2.wav` | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 6 | 2 | 3 | 27 | 18.715 | 0.045 | 5.360 | 3.492 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat3.wav` | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 7 | 3 | 1 | 40 | 27.314 | 0.042 | 7.840 | 3.484 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat1.wav` | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 8 | 3 | 2 | 40 | 29.225 | 0.039 | 8.400 | 3.479 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat2.wav` | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 9 | 3 | 3 | 40 | 26.452 | 0.047 | 7.600 | 3.480 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat3.wav` | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 10 | 4 | 1 | 33 | 22.859 | 0.041 | 6.560 | 3.485 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat1.wav` | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 11 | 4 | 2 | 33 | 23.125 | 0.041 | 6.640 | 3.483 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat2.wav` | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 12 | 4 | 3 | 33 | 21.750 | 0.042 | 6.240 | 3.486 | 24000 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat3.wav` | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |

## 五、简要结论

本次 TTS 整体 RTF 为 **3.487**，说明语音生成速度慢于实时播放，后续需要重点优化。

对于聊天机器人实际体验，用户等待时间不仅取决于 TTS 推理耗时，还会受到 LLM 首 token 时间、分句策略、音频流式播放策略和前端缓冲策略影响。