# FlashHead 会话式分段推理实现报告

## 1. FlashHead 原始 streaming demo 能力位置

- 原始代码目录：`models/digital_human/SoulX-FlashHead-code/`
- streaming demo：`models/digital_human/SoulX-FlashHead-code/gradio_app_streaming.py`
- 关键能力：
  - `audio_dq = deque(...)` 保存跨 chunk 的音频上下文窗口；
  - 每个内部音频 chunk 调用 `get_audio_embedding(..., audio_start_idx, audio_end_idx)`；
  - 每个 chunk 顺序调用 `run_pipeline(pipeline, audio_embedding)`；
  - `FlashHeadPipeline.generate()` 会更新 `pipeline.latent_motion_frames`，用于下一段运动连续性；
  - demo 按若干内部 chunk 合并成视频片段并立即 `yield` 给前端。

## 2. 新增服务 API

实现文件：`digital_human_module/vision_server.py`

- `POST /flashhead/session/start`
  - 输入：`session_id`、`avatar_id` 或 `image_path`、`model_type`、`base_seed`、`use_face_crop`
  - 行为：初始化 FlashHead pipeline/base data/session 状态
  - 返回：`session_id`、采样率、fps、cache 状态等

- `POST /flashhead/session/push_audio_chunk`
  - 输入：`session_id`、`chunk_index`、`audio_chunk_path`/`audio_path`/`audio_url`/`audio_b64`
  - 行为：按 session 顺序恢复 `audio_dq`、`latent_motion_frames`、generator state，生成对应 `chunk_XXXX.mp4`
  - 返回：`video_chunk_path`、`video_chunk_url`、`chunk_index`

- `POST /flashhead/session/push_audio_chunk/upload`
  - raw binary 上传兼容接口，query 参数带 `session_id`、`chunk_index`、`filename`

- `GET /flashhead/session/{session_id}/chunks`
  - 返回后端维护的 `audio_chunk -> video_chunk` 映射，按 `chunk_index` 可排序播放

- `POST /flashhead/session/finish`
  - 输入：`session_id`、`merge`、`cleanup`
  - 行为：结束 session；可选合并完整 mp4；可选清理 chunk 音视频文件

## 3. ChatRobot 主链路调用方式

实现文件：`cognitive_module/main.py`

- 流式 TTS 每个落盘片段仍产生 `audio_meta` / `tts_segment_end`。
- `DigitalHumanSegmentEventStreamer` 对 FlashHead 模式改为：
  1. 首个片段前调用 `/flashhead/session/start`；
  2. 每个 TTS 小音频片段调用 `/flashhead/session/push_audio_chunk`；
  3. 每个成功结果继续向前端发送 `digital_human_segment`，保留 `segment_index`；
  4. 输入结束后调用 `/flashhead/session/finish`，当前主链路使用 `cleanup=false`，避免前端尚未播放完的 chunk URL 被删除。

前端 `frontend/index.html` 已有 `digitalHumanSegmentMap` / `digitalHumanSegmentQueue`，会按 `segment_index` 顺序播放；第一个 `digital_human_segment` 到达后即可播放，不等待完整回复全部生成。

## 4. 跨 chunk 状态缓存

已接入。

- 模型/pipeline：通过现有 `_FLASHHEAD_PIPELINES` 缓存，chunk 不重复加载模型。
- 音频上下文：session 保存并复用 streaming demo 同源的 `audio_dq`。
- 运动上下文：session 保存并恢复 `pipeline.latent_motion_frames`。
- 随机状态：session 保存并恢复 `pipeline.generator` state，避免多 session 串扰。
- 并发控制：FlashHead session chunk 在 ChatRobot 侧强制顺序提交，服务端用 `_FLASHHEAD_RUN_LOCK` 串行保护 pipeline 状态恢复和更新。

## 5. 当前 fallback 与限制

- `/vision/clone2d` 和 `/vision/generate` 仍保留为兼容入口，但聊天主链路的 FlashHead 分段模式不再依赖“整段音频输入、完整 mp4 输出”。
- 如果 `/flashhead/session/start` 或某个 chunk 失败，ChatRobot 会发送 `digital_human_segment_error`；若所有片段都失败且启用 `DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO`，仍可触发旧全量视频 fallback。
- 当前主链路 finish 不清理视频 chunk，因为前端还需要播放 URL；外部调用方确认播放完成后可调用 `finish(cleanup=true)` 或在主链路后续补充前端播放完成回调再清理。

## 6. 测试方式

- 静态编译：
  - `python3 -m py_compile digital_human_module/vision_server.py cognitive_module/main.py cognitive_module/tests/test_digital_human.py`
- 单测：
  - `python3 -m pytest cognitive_module/tests/test_digital_human.py -q`
  - 结果：`7 passed`

真实 TTS 小片段连续驱动测试建议：

1. 启动 vision_service，并设置 `DIGITAL_HUMAN_ENABLED=1`、FlashHead 代码与权重路径。
2. 调用 `/flashhead/session/start` 初始化头像。
3. 连续将 TTS 生成的短 wav 以 `chunk_index=0,1,2...` 调用 `/flashhead/session/push_audio_chunk`。
4. 每收到一个 `video_chunk_url` 就在前端按 `chunk_index` 入队播放。
5. 结束时调用 `/flashhead/session/finish`；需要完整 mp4 时设置 `merge=true`。
