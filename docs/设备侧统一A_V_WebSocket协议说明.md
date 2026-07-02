# 设备侧统一 A/V WebSocket 协议说明

本文档描述设备侧接入 `ws_av_clocked` 的第一版协议。它用于把数字人音频和视频放到同一个 WebSocket 会话里下发，客户端以音频为主时钟渲染画面。

## 1. 适用范围

- 新设备能力：`digital_human_transport=ws_av_clocked`
- 旧设备能力：`digital_human_transport=legacy`
- 统一播放入口：`/ws/av/{session_id}`
- 兼容播放入口：`/ws/avatar/{session_id}`
- 时钟策略：`clock_mode=audio_master`

`ws_av_clocked` 不要求 FlashHead 帧流自带声音。服务端会在同一个 WebSocket 里发送 PCM 音频块和 JPEG 视频帧，设备端用实际音频播放进度决定当前该显示哪一帧。

## 2. 设备初始化

新设备初始化时在 `elderInfo` 里声明传输能力：

```http
POST /api/device/session/init
Content-Type: application/json
secretKey: <secretKey>
```

```json
{
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "person_id": "debug:local_device_001",
  "elderInfo": {
    "name": "张三",
    "digital_human_transport": "ws_av_clocked"
  }
}
```

返回中会带回服务端保存后的能力：

```json
{
  "success": true,
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "person_id": "debug:local_device_001",
  "session_id": "debug:local_device_001",
  "digital_human_transport": "ws_av_clocked"
}
```

能力缺省时按 `legacy` 处理，避免旧设备被切到新协议。

## 3. 聊天事件入口

当设备能力为 `ws_av_clocked` 时，聊天流式事件会给出统一 A/V WebSocket 信息：

```json
{
  "type": "digital_human_start",
  "stream_mode": "ws_av_clocked",
  "clock_mode": "audio_master",
  "stream_url": "/ws/av/debug:local_device_001",
  "av_stream_url": "/ws/av/debug:local_device_001"
}
```

设备端应连接 `av_stream_url`。浏览器同源调试时可以直接连 `/ws/av/{session_id}`；设备直连时按部署拓扑换成 vision 服务域名或网关域名。

## 4. WebSocket 消息类型

同一个连接内有两类消息：

- JSON 文本消息：控制、状态、心跳。
- 二进制消息：PCM 音频块或 JPEG 视频帧。

连接成功后服务端会先发 `hello`：

```json
{
  "type": "hello",
  "session_id": "debug:local_device_001",
  "stream_mode": "ws_av_clocked",
  "clock_mode": "audio_master",
  "media_format": "binary",
  "audio_codec": "pcm_s16le",
  "video_codec": "jpeg",
  "sample_rate": 48000,
  "channels": 1,
  "fps": 25
}
```

字段以实际 `hello` 为准。当前实现通常为单声道 PCM 和 25fps JPEG 帧。

## 5. 二进制媒体头

每个二进制消息由固定 24 字节头部加 payload 组成：

```text
struct ws_av_v1_header {
  uint8   version;       // 当前为 1
  uint8   kind;          // 1=audio, 2=video
  uint16  channels;      // audio 为声道数，video 为 0
  uint32  sequence;      // 会话内递增序号
  uint32  pts_ms;        // 媒体时间，毫秒
  uint32  sample_rate;   // audio 为采样率，video 为 0
  uint32  frame_index;   // video 为帧号，audio 为 0
  uint32  payload_size;  // payload 字节数
}
```

头部使用 network byte order，也就是大端序。Python 解析格式为：

```python
struct.Struct("!BBHIIIII")
```

音频 payload 是 `pcm_s16le`，即有符号 16-bit 小端 PCM。当前 v1 头部没有单独放 64 位 `audio_start_sample`，客户端可按下面方式从时间戳换算：

```text
audio_start_sample = round(pts_ms * sample_rate / 1000)
```

如果后续需要完全避免毫秒舍入，可升级协议版本并增加显式 `audio_start_sample` 字段。

视频 payload 是 JPEG。视频时间轴使用：

```text
pts_ms = round(frame_index * 1000 / fps)
```

## 6. 客户端播放算法

设备端必须让音频做唯一主时钟。推荐流程：

1. 收到 audio 二进制帧后，把 PCM 写入音频播放器队列。
2. 音频播放器提供已经实际输出到设备的样本数 `played_samples`。
3. 当前音频时间：

```text
audio_time = played_samples / sample_rate
```

4. 当前目标视频帧：

```text
target_frame_index = round(audio_time * fps)
```

5. 视频缓冲中选择 `frame_index <= target_frame_index` 且最接近目标的帧渲染。
6. 小于已渲染帧的旧帧直接丢弃。
7. 如果视频还没追上目标帧，保持上一帧；不要让音频等待视频。

伪代码：

```python
while playing:
    played_samples = audio_player.played_samples()
    target = round(played_samples / sample_rate * fps)
    frame = video_buffer.pop_best_frame_at_or_before(target)
    if frame:
        render(frame)
    else:
        keep_last_frame()
```

## 7. 调试工具

浏览器调试页：

```text
/ws-av-debug.html
```

音箱端调试脚本：

```bash
python3 chatrobot/scripts/ws_av_device_debug_client.py \
  --url ws://127.0.0.1:8003/ws/av/debug:local_device_001 \
  --seconds 30 \
  --save-media \
  --output-dir /tmp/ws-av-debug
```

浏览器页会尝试播放 PCM 并在 canvas 上渲染 JPEG。Python 脚本不依赖第三方库，主要用于验证握手、二进制头解析、媒体到达顺序、音频主时钟目标帧计算，以及可选保存 PCM/JPEG 供离线检查。

## 8. 验收要点

- `vision /health` 中应能看到 `ws_av_clocked_ready=true`。
- `frontend_contract` 中应能看到 `digital_human.av_ws.url=/ws/av/{person_id}`。
- 新设备初始化后返回 `digital_human_transport=ws_av_clocked`。
- `/ws/av/{session_id}` 连接后先收到 `hello`，之后持续收到 JSON 心跳或二进制媒体。
- 设备端日志里能看到音频样本推进、目标帧推进、视频帧丢弃/保持行为。

同步策略固定为：音频不等视频，视频追随音频。
