# MuseTalk 数字人不同步与无明显口型问题报告

生成时间：2026-05-21

## 结论摘要

当前问题不是一个单点前端 bug，而是两类问题叠加：

1. **TTS 与 MuseTalk 不是实时同步链路**  
   当前程序在收到 `tts_segment_end` 之后，才把已经生成完的音频片段提交给 vision_service 的 `/avatar/speak`。TTS 音频通常已经开始或已经播放，而 MuseTalk 此时才启动离线推理，因此天然会落后 TTS，无法做到“边说边驱动”。

2. **生成视频动作弱，且前端展示方式进一步放大了“没开口”的观感**  
   近期生成的视频确实是短视频，但分辨率等于原始真人照片 `2464x3280`，前端只在约 `112x112` 的头像区域展示。即使 MuseTalk 在局部生成了一些变化，嘴部像素在当前展示尺寸里也非常小。对一个 2.88 秒样例做帧差检查时，全画面有变化，但中下脸区域经过 `mpdecimate` 后几乎只剩 1 帧，说明用户看到“没有开口”是合理反馈。

## 运行证据

### 1. TTS 已完成后，MuseTalk 才启动

日志显示同一轮中：

- `logs/speech_service.log`：`qwen3_tts_realtime_060e793b4085e925.wav` 在 `2026-05-21 07:15:39.053` 完成，TTS 耗时约 `2308.91ms`，音频时长 `6.24s`。
- `digital_human_module/chatrobot_system/logs/vision_stdout.log`：MuseTalk 任务 `717bb110a6e24e97abd8391c27afcd8c` 在 `2026-05-21 07:15:41.150` 才启动。

这说明 MuseTalk 启动时间已经晚于 TTS 音频生成完成时间约 2.1 秒，更晚于前端可能开始播放 TTS 的时间。

### 2. 代码路径本身是“分句结束后提交数字人”

`cognitive_module/main.py` 中 `DigitalHumanSegmentEventStreamer.enqueue_from_tts_event()` 只处理 `tts_segment_end`：

- `tts_segment_end` 到达后读取 `audio_url`
- 再把该音频片段放入数字人队列
- `_request_segment()` 再向 vision_service 发 `/avatar/speak`

因此当前链路是：

```text
TTS 分句生成/播放
  -> tts_segment_end
  -> cognitive_service 提交 /avatar/speak
  -> vision_service 启动 MuseTalk 离线推理
  -> 生成 mp4
  -> 前端轮询或 WebSocket 收到 video_url 后播放
```

这不是实时口型驱动，而是“事后按片段生成视频”。

### 3. 视频长度短主要来自 TTS 分句长度

近期生成文件：

- `wangca_7e31a3f5.mp4`：`6.24s`，`156` 帧，`25fps`，分辨率 `2464x3280`
- `wangca_84e92ba8.mp4`：`2.88s`，`72` 帧，`25fps`，分辨率 `2464x3280`

对应 TTS 音频：

- `qwen3_tts_realtime_060e793b4085e925.wav`：`6.24s`
- `qwen3_tts_realtime_b0dd25f71a958390.wav`：`2.88s`

所以“只有两秒左右”并不一定表示裁剪失败，更可能表示当前只生成了某个短 TTS 分句的视频。问题在于：如果前端只播放某一个片段，或用户期待的是整轮回答的连续视频，就会显得像“只生成了两秒”。

### 4. 当前 MuseTalk 使用整张高分辨率照片

源图片：

- `record/digital_human_faces/wangca_1778909591_b1a830e273.jpg`
- 分辨率：`2464x3280`

生成视频也保持了 `2464x3280`。这会带来两个后果：

- 后端推理和视频编码更慢。
- 前端头像区域缩放后，嘴部动作变得非常不明显。

### 5. 生成动作可能确实集中不到嘴部

对 `wangca_84e92ba8.mp4` 做快速帧差检查：

- 全画面 `mpdecimate` 后保留约 `23/72` 帧，说明视频整体有变化。
- 近似中下脸区域裁剪后再 `mpdecimate` 只保留 `1/72` 帧，说明嘴部附近变化非常弱。

这支持当前观察：视频存在，但不像真人照片在清晰说话。

## 问题一：后端生成帧太慢且不同步

### 原因 A：MuseTalk official inference 是离线推理

当前 vision_service 调用的是 `/models/digital_human/MuseTalk` 下的 `scripts.inference`，并通过 YAML 写入 `video_path`、`audio_path`、`result_name`。这条路径会完整处理音频、检测/缓存坐标、生成帧、编码 mp4，然后才得到可播放结果。它本身不是低延迟逐帧流式架构。

### 原因 B：提交时机太晚

数字人任务在 `tts_segment_end` 之后才提交。即使 MuseTalk 推理只耗时几秒，也会落后于 TTS 播放；实际从日志看，生成耗时远超实时播放窗口。

### 原因 C：输入和输出分辨率过大

当前把整张 `2464x3280` 照片交给 MuseTalk，输出也保持该尺寸。对聊天窗口头像来说，这是过高成本，推理、帧扫描、编码、传输都被放大。

### 原因 D：前端与后端没有统一播放时钟

前端目前有两个独立媒介：

- TTS 音频流或音频片段
- MuseTalk 后生成的视频片段

如果 TTS 先播放、视频后到达，就没有共同的时钟源。即使视频内部带音频，也会和已经播放过的 TTS 脱节。

## 问题二：视频没有动作/没有说话

### 原因 A：嘴部区域太小，展示尺寸太小

视频是整张竖图，前端头像容器很小。嘴部只占全图很小比例，用户肉眼看到的更像整张照片轻微变化，而不是口型。

### 原因 B：人脸检测、bbox 或 mask 可能不稳定

日志中曾出现 DWPose 初始化失败并回退到 face_detection bbox 预处理的情况。若 DWPose/mmcv CUDA 扩展不可用，MuseTalk 可能仍然能出视频，但嘴部区域、jaw mask、融合边界不够准确，导致口型弱或错位。

### 原因 C：单张生活照不是 MuseTalk 最稳输入形态

单张照片可以生成，但如果照片没有经过人脸对齐、裁剪、嘴部区域归一化，模型可能把大部分变化限制在很小区域，或被全图背景/头发/座椅等无关区域稀释。

### 原因 D：当前前端仍按头像预览尺寸播放视频

即使后端生成了 mp4，前端仍把它放在头像区域里播放。对于调试和验收来说，这个尺寸不足以判断口型质量。

## 可行解决方案

### 方案 1：先把当前模式改名为“生成后播放”

这是最小改动，也是最诚实的产品语义。

- 前端状态文案使用“正在生成 MuseTalk 口型视频”“生成后播放”。
- 不再显示“实时驱动真人照片说话”。
- TTS 正常即时播放，MuseTalk 视频作为稍后回放或补充展示。

优点：实现成本最低。  
缺点：无法满足实时同步说话。

### 方案 2：同步优先，延迟播放 TTS，等待视频生成后播放 mp4

把每个 TTS 分句当作一个视频生成任务：

1. TTS 生成音频。
2. 暂不播放 TTS。
3. 提交 MuseTalk 生成视频。
4. 视频完成后，前端只播放 mp4 内嵌音频，跳过原始 TTS 播放。

优点：音画同步最好。  
缺点：用户会等待 MuseTalk 生成完成，首字延迟会很高。

### 方案 3：真正实时方案，接入 LiveTalking/WebRTC 或流式 MuseTalk 服务

如果目标是“边 TTS 边驱动真人照片说话”，需要让数字人服务消费音频流，而不是等完整 wav：

- TTS 按 chunk 产出 PCM。
- 后端同时把 PCM 推给数字人实时服务。
- 数字人服务通过 WebRTC 或视频帧流输出。
- 前端播放同一条实时媒体流，音频和视频共用时钟。

优点：符合“实时驱动”的目标。  
缺点：需要真实 LiveTalking/MuseTalk realtime runtime，不是当前 `scripts.inference` 路径能自然做到的。

### 方案 4：混合方案：前端即时粗口型，后台生成高质量视频

前端立即用音频 RMS/viseme 做轻量 mouth overlay 或 MediaPipe/landmark warping，让用户看到即时口型反馈；后台 MuseTalk 生成完成后替换为高质量回放。

优点：交互即时性好。  
缺点：前端口型是近似效果，不是 MuseTalk 真实生成。

### 方案 5：修正 MuseTalk 输入预处理，让嘴部动作可见

建议新增上传照片预处理流程：

- 检测人脸并裁剪到 MuseTalk 友好的正方形或半身尺寸，例如 `512x512`、`768x768` 或 `1024x1024`。
- 保证嘴部位于画面中下部合适区域。
- 保存两份资源：原图用于预览，规范化 face crop 用于 MuseTalk。
- 对生成视频使用同样尺寸输出，避免 `2464x3280` 的无效计算和展示缩放。

同时建议补齐 MuseTalk 依赖：

- 修复 `mmcv._ext` / DWPose 依赖，避免回退到弱 bbox。
- 用官方 demo 输入和同一 TTS 音频做对照，确认模型环境是否正常。
- 调参 `extra_margin`、`parsing_mode`、bbox shift 或 face crop 配置。

### 方案 6：前端增加验收和调试视图

- 视频生成完成后提供大尺寸预览，不只在头像框里播放。
- 生成视频使用 `object-fit: contain` 或统一人脸裁剪，避免嘴部被裁掉。
- 展示 `task_id`、分句序号、TTS 时长、视频时长、生成耗时。
- 如果正在等待 MuseTalk，明确显示“等待视频生成”，不要显示“正在说话”。

### 方案 7：加入自动质量检查

为每个生成任务写入元数据：

- `tts_done_at`
- `musetalk_start_at`
- `first_frame_at`
- `video_done_at`
- `audio_duration`
- `video_duration`
- `frame_count`
- `output_resolution`

并增加自动检测：

- `ffprobe` 检查视频时长是否等于音频时长。
- 对嘴部 ROI 做帧差检测，低于阈值时标记“疑似无口型动作”。
- 记录生成耗时/音频时长比，例如 `generation_time / audio_duration`，大于 1 就不能称为实时。

## 推荐落地顺序

1. **立即修前端语义和展示**：所有真人照片模式文案改为“生成后播放”；视频完成后显示大尺寸调试预览。
2. **改播放策略**：选择“即时 TTS + 稍后回放”或“等待视频 + 音画同步播放”，不要同时假装实时同步。
3. **加入照片预处理**：上传后生成 MuseTalk 专用 face crop，避免整张 `2464x3280` 照片进入推理。
4. **修 MuseTalk 环境依赖**：补齐 DWPose/mmcv，和官方 demo 做 A/B 对照。
5. **加质量门禁**：视频时长、生成耗时、嘴部 ROI 帧差都写入任务结果，前端据此提示质量状态。
6. **若必须实时**：不要继续包装 `scripts.inference`，应接入真正实时的 LiveTalking/WebRTC 音视频流。

## 当前判断

现阶段最可能的真实状态是：

- 后端已经能生成 mp4。
- mp4 时长通常等于对应 TTS 分句音频时长。
- 但生成是离线、慢速、滞后的，不能和已经播放的 TTS 同步。
- 生成视频里的嘴部动作非常弱，且前端小头像播放让它更像“照片不明意义地抖动”。

因此，下一步不应该只继续修前端播放，而要同时改三件事：**播放架构、输入预处理、MuseTalk 质量诊断**。
