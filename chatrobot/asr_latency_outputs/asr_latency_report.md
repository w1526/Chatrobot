# Qwen3-ASR 时延测试报告

生成时间：2026-05-17 14:17:01

## 一、测试环境

- Python：`3.12.12 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 20:16:04) [GCC 11.2.0]`
- Platform：`Linux-6.8.0-90-generic-x86_64-with-glibc2.35`
- PyTorch：`2.10.0+cu128`
- CUDA available：`True`
- CUDA device：`NVIDIA GeForce RTX 3090`
- ASR 模型路径：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/speech/Qwen3-ASR-0.6B`
- 输出目录：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/asr_latency_outputs`
- 识别语言：`Chinese`
- max_new_tokens：`256`
- device_map：`cuda:0`
- dtype：`torch.bfloat16`

## 二、总体结果

| 指标 | 数值 |
|---|---:|
| 模型加载耗时 | 3.588 秒 |
| 成功测试次数 | 39 |
| warmup 识别耗时 | 2.822 秒 |
| warmup 音频时长 | 4.720 秒 |
| warmup RTF | 0.598 |
| 首次正式识别耗时 | 0.704 秒 |
| 平均识别耗时 | 0.982 秒 |
| 最短识别耗时 | 0.695 秒 |
| 最长识别耗时 | 1.230 秒 |
| 平均音频时长 | 6.031 秒 |
| 平均 RTF | 0.163 |
| 最小 RTF | 0.123 |
| 最大 RTF | 0.187 |
| 总识别耗时 | 38.294 秒 |
| 总音频时长 | 235.200 秒 |
| 整体 RTF | 0.163 |

## 三、RTF 说明

RTF = 识别耗时 / 音频时长。

- RTF < 1：快于实时识别
- RTF = 1：接近实时识别
- RTF > 1：慢于实时识别

## 四、逐条音频测试结果

| 序号 | 音频编号 | 重复轮次 | 音频路径 | 音频时长/s | 识别耗时/s | RTF | 语言 | 识别文本 |
|---:|---:|---:|---|---:|---:|---:|---|---|
| 1 | 1 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat1.wav` | 4.720 | 0.704 | 0.149 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 2 | 1 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat1.wav` | 4.720 | 0.704 | 0.149 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 3 | 1 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat1.wav` | 4.720 | 0.704 | 0.149 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 4 | 2 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat2.wav` | 5.760 | 0.728 | 0.126 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 5 | 2 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat2.wav` | 5.760 | 0.710 | 0.123 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 6 | 2 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat2.wav` | 5.760 | 0.710 | 0.123 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 7 | 3 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat3.wav` | 4.800 | 0.709 | 0.148 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 8 | 3 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat3.wav` | 4.800 | 0.704 | 0.147 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 9 | 3 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text1_repeat3.wav` | 4.800 | 0.704 | 0.147 | Chinese | 你好，我是你的陪伴机器人。今天感觉怎么样？ |
| 10 | 4 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat1.wav` | 5.600 | 0.915 | 0.163 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 11 | 4 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat1.wav` | 5.600 | 0.924 | 0.165 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 12 | 4 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat1.wav` | 5.600 | 0.919 | 0.164 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 13 | 5 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat2.wav` | 5.040 | 0.910 | 0.181 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 14 | 5 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat2.wav` | 5.040 | 0.906 | 0.180 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 15 | 5 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat2.wav` | 5.040 | 0.906 | 0.180 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 16 | 6 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat3.wav` | 5.360 | 0.910 | 0.170 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 17 | 6 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat3.wav` | 5.360 | 0.910 | 0.170 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 18 | 6 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text2_repeat3.wav` | 5.360 | 0.924 | 0.172 | Chinese | 今天天气不错，我们可以聊聊天，也可以听一段轻松的音乐。 |
| 19 | 7 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat1.wav` | 7.840 | 1.230 | 0.157 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 20 | 7 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat1.wav` | 7.840 | 1.226 | 0.156 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 21 | 7 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat1.wav` | 7.840 | 1.226 | 0.156 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 22 | 8 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat2.wav` | 8.400 | 1.230 | 0.146 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 23 | 8 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat2.wav` | 8.400 | 1.230 | 0.146 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 24 | 8 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat2.wav` | 8.400 | 1.230 | 0.146 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 25 | 9 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat3.wav` | 7.600 | 1.221 | 0.161 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 26 | 9 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat3.wav` | 7.600 | 1.221 | 0.161 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 27 | 9 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text3_repeat3.wav` | 7.600 | 1.226 | 0.161 | Chinese | 如果你感觉胸口闷、头晕或者呼吸不舒服，请及时告诉我，我会帮你联系家人或护理人员。 |
| 28 | 10 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat1.wav` | 6.560 | 1.189 | 0.181 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 29 | 10 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat1.wav` | 6.560 | 1.167 | 0.178 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 30 | 10 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat1.wav` | 6.560 | 1.171 | 0.179 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 31 | 11 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat2.wav` | 6.640 | 1.167 | 0.176 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 32 | 11 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat2.wav` | 6.640 | 1.171 | 0.176 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 33 | 11 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat2.wav` | 6.640 | 1.185 | 0.178 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 34 | 12 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat3.wav` | 6.240 | 1.167 | 0.187 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 35 | 12 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat3.wav` | 6.240 | 1.166 | 0.187 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 36 | 12 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/text4_repeat3.wav` | 6.240 | 1.167 | 0.187 | Chinese | 我记得你之前说过喜欢听川剧和老歌，今天要不要听一段轻松一点的内容？ |
| 37 | 13 | 1 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/warmup.wav` | 3.840 | 0.704 | 0.183 | Chinese | 你好，这是一次语音合成预热测试。 |
| 38 | 13 | 2 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/warmup.wav` | 3.840 | 0.695 | 0.181 | Chinese | 你好，这是一次语音合成预热测试。 |
| 39 | 13 | 3 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_outputs/warmup.wav` | 3.840 | 0.704 | 0.183 | Chinese | 你好，这是一次语音合成预热测试。 |

## 五、简要结论

本次 ASR 整体 RTF 为 **0.163**，说明识别速度快于实时语音输入。

如果前端采用 VAD 后整段识别，则用户实际等待时间大致由：VAD 等待时间 + ASR 识别耗时 + 后续 LLM/TTS 耗时共同决定。