# 2D 数字人功能接入报告

## 实现内容

- 后端聊天链路新增 `digital_human` 输出：
  - 流式链路会发送 `digital_human_start` / `digital_human_done` 事件；
  - 最终 `done` 事件和普通文本接口返回 `digital_human`、`digital_human_video_url`。
- cognitive_service 会调用 `vision_service:/vision/generate`，传入：
  - 回复文本；
  - 情绪；
  - TTS 音频 URL；
  - TTS 音频 URL 列表。
- vision_service 的 FlashHead 2D 入口支持多个 TTS wav 片段拼接后再驱动 2D 视频生成。
- 前端新增 2D 数字人舞台：
  - 有 `video_url` 时显示后端生成的视频；
  - 无视频或模型未启用时，使用浏览器 2D 形象随 TTS 音频 chunk 做口型动画。
- 前端 Nginx 新增 `/outputs/` 代理，用于访问 vision_service 生成的视频文件。

## 配置

- `DIGITAL_HUMAN_CLIENT_ENABLED=1`：cognitive_service 是否调用 vision_service。
- `DIGITAL_HUMAN_ENABLED=0/1`：vision_service 是否真正运行模型推理。
- `DIGITAL_HUMAN_MODE=flashhead_2d`：默认 2D 数字人模式。
- `DIGITAL_HUMAN_CLIENT_TIMEOUT=60`：cognitive_service 调用 vision_service 超时时间。

## 运行说明

默认配置下：

- cognitive_service 会调用 vision_service；
- vision_service 因 `DIGITAL_HUMAN_ENABLED=0` 不跑大模型；
- 前端仍会显示可用的浏览器 2D 数字人，并随 TTS 播放做口型动画。

要启用 FlashHead 真实视频生成，需要挂载 SoulX-FlashHead 代码、权重、wav2vec2、默认人物图片，并设置：

```bash
DIGITAL_HUMAN_ENABLED=1
DIGITAL_HUMAN_MODE=flashhead_2d
```

## 测试结果

- `python3 -m py_compile cognitive_module/main.py digital_human_module/vision_server.py cognitive_module/tests/test_digital_human.py`：通过
- `python3 -m unittest cognitive_module.tests.test_digital_human cognitive_module.tests.test_memory_cleanup`：5 个测试通过
- `python3 -m unittest cognitive_module.tests.test_tts_streaming_voice cognitive_module.tests.test_memory_cleanup cognitive_module.tests.test_digital_human`：18 个测试通过
- `python3 -m pytest tests/test_memory.py`：41 个测试通过
- 前端脚本语法检查：通过
- `docker compose config`：通过
- `docker compose build frontend vision_service`：通过

本地测试中 Redis / sentence_transformers 降级日志为既有环境提示，不影响本次 2D 数字人功能验证。
