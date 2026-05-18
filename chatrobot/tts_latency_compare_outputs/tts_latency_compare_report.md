# 四种 TTS 模式时延对比测试报告

生成时间：2026-05-18 14:11:32

## 一、测试模式

本次测试包含四种 TTS 模式：

1. 本地 Qwen3-TTS
2. 本地 CosyVoice2
3. DashScope API Qwen3-TTS
4. DashScope API CosyVoice2

## 二、测试环境

- Python：`3.12.12 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 20:16:04) [GCC 11.2.0]`
- Platform：`Linux-6.8.0-90-generic-x86_64-with-glibc2.35`
- PyTorch：`2.10.0+cu128`
- CUDA available：`True`
- CUDA device：`NVIDIA GeForce RTX 3090`
- PROJECT_ROOT：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot`
- 本地 Qwen3-TTS 模型：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/speech/Qwen3-TTS-12Hz-0.6B-CustomVoice`
- 本地 CosyVoice2 模型：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/speech/cosyvoice2`
- 输出目录：`/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs`
- 每条文本重复次数：`1`

## 三、总体对比结果

| 模式 | 状态 | 成功次数 | 初始化/加载耗时/s | 平均推理耗时/s | 平均音频时长/s | 平均 RTF | 整体 RTF | 最短推理/s | 最长推理/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 本地 Qwen3-TTS | success | 4 | 2.348 | 11.246 | 6.420 | 1.753 | 1.752 | 7.727 | 15.248 |
| 本地 CosyVoice2 | success | 4 | 17.139 | 23.030 | 24.000 | 0.955 | 0.960 | 15.165 | 32.168 |
| DashScope API Qwen3-TTS | success | 4 | 0.000 | 3.747 | 5.800 | 0.680 | 0.646 | 2.241 | 6.878 |
| DashScope API CosyVoice2 | success | 4 | 0.000 | 5.500 | 5.380 | 1.086 | 1.022 | 4.488 | 6.437 |

## 四、RTF 说明

RTF = 推理耗时 / 生成音频时长。

- RTF < 1：生成速度快于实时播放
- RTF = 1：接近实时播放
- RTF > 1：生成速度慢于实时播放

对于 API 模式，推理耗时包含网络请求、云端生成、音频返回等时间；对于本地模式，推理耗时主要反映本地模型推理时间。

## 五、逐模式详细结果

### 本地 Qwen3-TTS

- mode：`local_qwen3_tts`
- status：`success`
- load_time：`2.348` 秒

#### 配置信息

```json
{
  "mode": "local_qwen3_tts",
  "load_time": 2.348052518442273,
  "speaker": "aiden",
  "supported_speakers": [
    "aiden",
    "dylan",
    "eric",
    "ono_anna",
    "ryan",
    "serena",
    "sohee",
    "uncle_fu",
    "vivian"
  ],
  "supported_languages": [
    "auto",
    "chinese",
    "english",
    "french",
    "german",
    "italian",
    "japanese",
    "korean",
    "portuguese",
    "russian",
    "spanish"
  ]
}
```

#### Warmup

| 指标 | 数值 |
|---|---:|
| 推理耗时 | 7.062 秒 |
| 保存耗时 | 0.032 秒 |
| 音频时长 | 3.600 秒 |
| RTF | 1.962 |

#### 正式测试结果

| 文本编号 | 重复轮次 | 状态 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 输出文件 | 错误 |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | success | 21 | 7.727 | 0.045 | 4.400 | 1.756 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_qwen3_tts/text1_repeat1.wav` |  |
| 2 | 1 | success | 27 | 8.299 | 0.048 | 4.720 | 1.758 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_qwen3_tts/text2_repeat1.wav` |  |
| 3 | 1 | success | 40 | 13.709 | 0.044 | 7.840 | 1.749 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_qwen3_tts/text3_repeat1.wav` |  |
| 4 | 1 | success | 33 | 15.248 | 0.046 | 8.720 | 1.749 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_qwen3_tts/text4_repeat1.wav` |  |

### 本地 CosyVoice2

- mode：`local_cosyvoice2`
- status：`success`
- load_time：`17.139` 秒

#### 配置信息

```json
{
  "mode": "local_cosyvoice2",
  "load_time": 17.139439022168517,
  "speaker": "",
  "available_speakers": [],
  "sample_rate": 24000,
  "zero_shot_prompt_wav": "/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/models/CosyVoice/asset/zero_shot_prompt.wav",
  "zero_shot_prompt_text": "希望你以后能够做的比我还好呦。"
}
```

#### Warmup

| 指标 | 数值 |
|---|---:|
| 推理耗时 | 11.271 秒 |
| 保存耗时 | 0.043 秒 |
| 音频时长 | 12.800 秒 |
| RTF | 0.881 |

#### 正式测试结果

| 文本编号 | 重复轮次 | 状态 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 输出文件 | 错误 |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | success | 21 | 15.165 | 0.037 | 16.800 | 0.903 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_cosyvoice2/text1_repeat1.wav` |  |
| 2 | 1 | success | 27 | 22.644 | 0.047 | 21.600 | 1.048 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_cosyvoice2/text2_repeat1.wav` |  |
| 3 | 1 | success | 40 | 32.168 | 0.061 | 31.200 | 1.031 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_cosyvoice2/text3_repeat1.wav` |  |
| 4 | 1 | success | 33 | 22.145 | 0.054 | 26.400 | 0.839 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/local_cosyvoice2/text4_repeat1.wav` |  |

### DashScope API Qwen3-TTS

- mode：`dashscope_qwen3_tts`
- status：`success`
- load_time：`0.000` 秒

#### 配置信息

```json
{
  "mode": "dashscope_qwen3_tts",
  "synthesizer_class": "<class 'dashscope.audio.qwen_tts.speech_synthesizer.SpeechSynthesizer'>",
  "synthesizer_init_kwargs": {},
  "sdk_version": "qwen_tts",
  "load_time": 1.5404075384140015e-06,
  "model_name": "qwen3-tts-flash",
  "voice_name": "Cherry",
  "audio_format": "wav",
  "api_key": "sk-2416366818d84babbd9cde7992d126cf"
}
```

#### Warmup

| 指标 | 数值 |
|---|---:|
| 推理耗时 | 2.496 秒 |
| 保存耗时 | 0.001 秒 |
| 音频时长 | 3.200 秒 |
| RTF | 0.780 |

#### 正式测试结果

| 文本编号 | 重复轮次 | 状态 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 输出文件 | 错误 |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | success | 21 | 2.241 | 0.001 | 3.680 | 0.609 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_qwen3_tts/text1_repeat1.wav` |  |
| 2 | 1 | success | 27 | 6.878 | 0.001 | 5.360 | 1.283 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_qwen3_tts/text2_repeat1.wav` |  |
| 3 | 1 | success | 40 | 3.157 | 0.001 | 7.680 | 0.411 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_qwen3_tts/text3_repeat1.wav` |  |
| 4 | 1 | success | 33 | 2.713 | 0.002 | 6.480 | 0.419 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_qwen3_tts/text4_repeat1.wav` |  |

### DashScope API CosyVoice2

- mode：`dashscope_cosyvoice2`
- status：`success`
- load_time：`0.000` 秒

#### 配置信息

```json
{
  "mode": "dashscope_cosyvoice2",
  "synthesizer_class": "<class 'dashscope.audio.tts_v2.speech_synthesizer.SpeechSynthesizer'>",
  "synthesizer_init_kwargs": {
    "model": "cosyvoice-v2",
    "voice": "longxiaoxia_v2",
    "format": "WAV with 24000Hz sample rate, mono channel, 16"
  },
  "sdk_version": "tts_v2",
  "load_time": 0.00023391470313072205,
  "model_name": "cosyvoice-v2",
  "voice_name": "longxiaoxia_v2",
  "audio_format": "wav"
}
```

#### Warmup

| 指标 | 数值 |
|---|---:|
| 推理耗时 | 4.340 秒 |
| 保存耗时 | 0.001 秒 |
| 音频时长 | 3.250 秒 |
| RTF | 1.335 |

#### 正式测试结果

| 文本编号 | 重复轮次 | 状态 | 文本长度 | 推理耗时/s | 保存耗时/s | 音频时长/s | RTF | 输出文件 | 错误 |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1 | success | 21 | 5.331 | 0.001 | 3.450 | 1.545 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_cosyvoice2/text1_repeat1.wav` |  |
| 2 | 1 | success | 27 | 4.488 | 0.001 | 4.490 | 0.999 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_cosyvoice2/text2_repeat1.wav` |  |
| 3 | 1 | success | 40 | 6.437 | 0.001 | 7.410 | 0.869 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_cosyvoice2/text3_repeat1.wav` |  |
| 4 | 1 | success | 33 | 5.746 | 0.002 | 6.170 | 0.931 | `/mnt/data4/wca/chatrobot_rebuild_workspace/chatrobot/tts_latency_compare_outputs/dashscope_cosyvoice2/text4_repeat1.wav` |  |

## 六、简要结论

- 平均推理耗时最低的模式是：**DashScope API Qwen3-TTS**，平均推理耗时约为 **3.747 秒**。
- 整体 RTF 最低的模式是：**DashScope API Qwen3-TTS**，整体 RTF 约为 **0.646**。

实际聊天机器人体验还需要结合 LLM 首 token 时间、分句策略、音频流式播放、前端缓冲和数字人驱动耗时一起评估。