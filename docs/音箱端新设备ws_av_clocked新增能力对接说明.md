# 音箱端新设备 ws_av_clocked 新增能力对接说明

本文档给音箱端开发使用，目标是说明：相对于当前 `legacy` 设备，支持数字人严格音画同步的新设备需要新增哪些能力。

配套协议细节见：

- `chatrobot/docs/设备侧统一A_V_WebSocket协议说明.md`
- `chatrobot/docs/设备侧secretKey对接请求格式.md`

## 1. 一句话结论

新设备不是要求换硬件型号，而是要求设备端软件支持 `ws_av_clocked`：

```text
一个 WebSocket 连接同时接收 PCM 音频和 JPEG 视频帧；
音频播放器提供实际已播放样本数；
视频渲染器根据音频播放进度选择要显示的帧。
```

最核心的新增能力是：

```text
音频做主时钟，视频永远追音频。
```

## 2. 相对旧设备的新增能力总表

| 能力项 | legacy 旧设备 | ws_av_clocked 新设备 |
|---|---|---|
| 设备能力声明 | 可不声明，默认 legacy | 初始化时声明 `digital_human_transport=ws_av_clocked` |
| 数字人播放入口 | 音频和画面可走不同链路 | 统一连接 `/ws/av/{session_id}` |
| WebSocket 处理 | 只需要兼容旧画面流或普通事件 | 同一连接内同时处理 JSON 文本和二进制媒体 |
| 音频输入 | 旧 `audio_chunk` 或旧 HTTP/本地链路 | 从 `/ws/av` 的 audio 二进制帧读取 `pcm_s16le` |
| 视频输入 | 旧 `/ws/avatar` 帧流或 mp4 fallback | 从 `/ws/av` 的 video 二进制帧读取 JPEG |
| 媒体头解析 | 不需要 | 必须解析固定 24 字节大端头 `!BBHIIIII` |
| 播放时钟 | 收到音频就播，收到画面就画 | 音频实际播放进度是唯一主时钟 |
| 音频进度 | 不强制提供精确播放位置 | 必须能得到 `played_samples` 或等价播放进度 |
| 视频缓冲 | FIFO 也可用 | 按 `frame_index` 缓冲、丢旧帧、保持上一帧 |
| 同步策略 | 并行播放，可能慢慢漂移 | 按 `target_frame_index` 锁到音频时间 |
| 采样率处理 | 可能写死 | 必须以服务端 `hello.sample_rate` 为准 |
| 降级策略 | 默认 legacy | 新协议失败时可回 legacy |

## 3. 不需要新增的能力

新设备不要求支持以下能力：

```text
WebRTC
MP4 播放
H264 解码
浏览器内核
音频内嵌在视频帧里
```

第一版只要求：

```text
WebSocket + PCM 播放 + JPEG 解码显示 + 音频主时钟调度
```

## 4. 设备初始化新增字段

设备初始化仍走原来的鉴权方式，Header 里带：

```http
secretKey: <secretKey>
```

新设备需要在初始化时声明：

```json
{
  "deviceSn": "SPEAKER-001",
  "person_id": "elder_001",
  "elderInfo": {
    "name": "张三",
    "digital_human_transport": "ws_av_clocked"
  }
}
```

服务端返回中应包含：

```json
{
  "success": true,
  "deviceSn": "SPEAKER-001",
  "person_id": "elder_001",
  "session_id": "elder_001",
  "digital_human_transport": "ws_av_clocked"
}
```

注意：

- 如果不声明，服务端按 `legacy` 处理。
- 如果声明了非法值，服务端会回退到 `legacy`。
- 设备侧不要在每次聊天请求里临时猜测模式，应以初始化保存的能力为准。

## 5. 聊天流事件新增处理

新设备发起语音聊天仍可使用现有聊天接口，例如：

```http
POST /api/chat/audio/stream
```

当服务端识别该 `deviceSn` 支持 `ws_av_clocked` 后，数字人事件会带统一播放入口：

```json
{
  "type": "digital_human_start",
  "stream_mode": "ws_av_clocked",
  "clock_mode": "audio_master",
  "stream_url": "/ws/av/elder_001",
  "av_stream_url": "/ws/av/elder_001"
}
```

音箱端新增要求：

- 看到 `stream_mode=ws_av_clocked` 后，连接 `av_stream_url`。
- 不再把旧 `audio_chunk` 和旧 `/ws/avatar` 当作主播放链路。
- 旧链路可以保留为 fallback，但新设备主链路应是 `/ws/av/{session_id}`。

## 6. WebSocket 连接能力

设备端需要实现 WebSocket client，连接：

```text
ws://<host>/ws/av/{session_id}
wss://<host>/ws/av/{session_id}
```

连接内消息分两类。

JSON 文本消息：

```text
hello
heartbeat
status
warning
end
```

二进制消息：

```text
audio media frame
video media frame
```

连接成功后，服务端会先发送 `hello`：

```json
{
  "type": "hello",
  "session_id": "elder_001",
  "stream_mode": "ws_av_clocked",
  "clock_mode": "audio_master",
  "media_format": "binary",
  "audio_codec": "pcm_s16le",
  "video_codec": "jpeg",
  "sample_rate": 24000,
  "channels": 1,
  "fps": 25
}
```

设备端必须以 `hello` 为准，不要写死采样率。当前远程实测 `sample_rate` 可能是 `24000`，后续配置变化时也可能不同。

## 7. 二进制媒体头解析能力

每个二进制 WebSocket 消息由两部分组成：

```text
24 字节 header + payload
```

header 格式：

```text
uint8   version
uint8   kind
uint16  channels
uint32  sequence
uint32  pts_ms
uint32  sample_rate
uint32  frame_index
uint32  payload_size
```

字节序：

```text
network byte order，大端
```

Python 结构表达：

```python
struct.Struct("!BBHIIIII")
```

字段含义：

| 字段 | audio | video |
|---|---|---|
| `version` | 当前为 `1` | 当前为 `1` |
| `kind` | `1` | `2` |
| `channels` | 音频声道数 | `0` |
| `sequence` | 会话内递增序号 | 会话内递增序号 |
| `pts_ms` | 音频块开始时间，毫秒 | 视频帧时间，毫秒 |
| `sample_rate` | 音频采样率 | `0` |
| `frame_index` | `0` | 视频帧号 |
| `payload_size` | PCM 字节数 | JPEG 字节数 |

设备端必须校验：

- `version == 1`
- `kind in {1, 2}`
- 实际 payload 长度等于 `payload_size`
- audio 的 `sample_rate > 0`
- video 的 `frame_index` 可用于排序

## 8. 音频播放新增能力

audio payload 格式：

```text
pcm_s16le
signed 16-bit little-endian PCM
channels 以 hello/channels/header/channels 为准
sample_rate 以 hello/sample_rate/header/sample_rate 为准
```

设备端需要新增或确认以下能力：

- 能把裸 PCM 写入本地音频播放设备。
- 能处理小块连续 PCM，不要求 WAV/MP3 容器。
- 能根据 `sample_rate` 配置音频输出。
- 能提供实际播放进度 `played_samples`。

`played_samples` 是从本轮播放开始，到当前真实播出的样本数，不是“已经收到的样本数”，也不是“已经写入队列的样本数”。

推荐优先级：

| 方案 | 同步效果 | 说明 |
|---|---|---|
| 音频驱动返回硬件播放位置 | 最好 | ALSA/AAudio/OpenSL/平台播放器若能返回实际 position，优先使用 |
| 播放 callback 累计已消费样本 | 较好 | 以音频输出线程实际消耗为准 |
| 用 wall clock 估算 | 可调试，不推荐量产 | 只能近似同步，设备卡顿时会漂移 |

音频缓冲建议：

- 启播前可缓冲 `80ms - 200ms` 音频，减少下溢。
- 音频播放一旦开始，不因为视频慢而暂停。
- 音频队列下溢时，可以短暂填静音，但要记录日志。

## 9. 视频解码与渲染新增能力

video payload 格式：

```text
JPEG image bytes
```

设备端需要新增或确认以下能力：

- 能解码 JPEG。
- 能把 JPEG 渲染到屏幕、LCD、framebuffer 或 UI surface。
- 能按 `frame_index` 存入视频缓冲，而不是收到就立即画。
- 能丢弃过期帧。
- 能在没有新目标帧时保持上一帧。

视频缓冲建议：

```text
按 frame_index 建立 map 或有序队列。
保留未来 0.5s - 2s 的帧即可。
已渲染帧之前的旧帧立即释放。
```

内存建议：

- JPEG payload 可以先按字节缓存，渲染前解码。
- 如果设备解码慢，可以接收后立刻异步解码成 bitmap。
- 缓冲达到上限时，优先丢最旧的未渲染帧。

## 10. 音频主时钟同步算法

核心公式：

```text
audio_time = played_samples / sample_rate
target_frame_index = round(audio_time * fps)
```

渲染规则：

- 如果存在 `frame_index <= target_frame_index` 的帧，渲染其中最接近目标的帧。
- 如果有多个旧帧，直接跳到最接近目标的那一帧，中间帧丢弃。
- 如果当前只有未来帧，保持上一帧。
- 不要让音频等视频。

伪代码：

```python
def render_tick():
    played_samples = audio_player.played_samples()
    audio_time = played_samples / sample_rate
    target = round(audio_time * fps)

    frame = video_buffer.take_best_frame_at_or_before(target)
    if frame is not None:
        renderer.draw(frame)
        video_buffer.drop_frames_before(frame.frame_index)
    else:
        renderer.keep_last_frame()
```

启动阶段建议：

```text
收到 hello 后初始化音频设备和视频缓冲。
收到第一批 audio 后进入 audio_ready。
收到第一批 video 后进入 video_ready。
音频缓冲达到最小启动阈值后开始播放。
视频可以在音频开始前显示首帧，但正式渲染节奏必须跟随音频 played_samples。
```

## 11. 异常与降级处理

设备侧建议实现以下处理：

| 场景 | 建议行为 |
|---|---|
| WebSocket 连接失败 | 重试 1-3 次，失败后回 legacy 或提示数字人不可用 |
| 收到未知 JSON 消息 | 记录日志，不中断播放 |
| 收到未知 `kind` | 丢弃该二进制帧并记录 |
| `payload_size` 不匹配 | 丢弃该帧并记录 |
| audio 队列下溢 | 填静音或短暂停顿，记录 underrun |
| video 帧持续落后 | 按策略丢旧帧追音频 |
| video 长时间没有帧 | 保持上一帧，音频继续 |
| 服务端 end | 播放完已排队音频后关闭会话 |

重连注意：

- 同一个 `session_id` 重连后，服务端会重新发 `hello`。
- 客户端应清空旧的音视频缓冲，重新建立主时钟。
- 不要把上一轮 `played_samples` 带到新连接。

## 12. 音箱端日志要求

为了联调定位音画不同步，设备端至少记录：

```text
session_id
stream_mode
clock_mode
hello.sample_rate
hello.channels
hello.fps
audio_chunks_received
audio_samples_received
played_samples
target_frame_index
video_frames_received
last_rendered_frame_index
dropped_video_frames
audio_underrun_count
payload_size_mismatch_count
ws_reconnect_count
```

建议每秒打一条简短状态日志，例如：

```text
av status session=elder_001 played_samples=24000 target_frame=25 rendered=24 audio_q_ms=180 video_q=12 dropped=3 underrun=0
```

## 13. 最小验收标准

音箱端完成后，至少通过以下验收：

1. 初始化接口返回 `digital_human_transport=ws_av_clocked`。
2. 聊天事件中能识别 `stream_mode=ws_av_clocked` 和 `av_stream_url`。
3. 能连接 `/ws/av/{session_id}` 并收到 `hello`。
4. 能正确解析 24 字节二进制头。
5. 能播放 audio payload 中的 `pcm_s16le`。
6. 能解码并显示 video payload 中的 JPEG。
7. 日志中能看到 `played_samples` 持续增长。
8. 日志中能看到 `target_frame_index` 随音频推进。
9. 视频落后时会丢旧帧追音频，不会越播越慢。
10. 视频超前时会保持上一帧，不会抢跑。
11. 音频不会因为视频慢而暂停。
12. WebSocket 断开时能释放缓冲并允许下一轮重连。

## 14. 调试工具

浏览器调试页：

```text
/ws-av-debug.html
```

音箱端协议调试脚本：

```bash
python3 chatrobot/scripts/ws_av_device_debug_client.py \
  --url ws://<host>:8003/ws/av/<session_id> \
  --seconds 30 \
  --save-media \
  --output-dir /tmp/ws-av-debug
```

调试脚本能验证：

- WebSocket 握手。
- `hello` 字段。
- JSON 心跳。
- 二进制 header 解析。
- audio/video 包到达情况。
- 估算 `target_frame_index`。
- 可选保存 `audio.pcm` 和 `frame_*.jpg`。

浏览器调试页能验证：

- PCM 能否播放。
- JPEG 能否渲染。
- 目标帧、已渲染帧、丢帧数是否正常增长。

## 15. 对接分工建议

服务端已提供：

```text
设备能力保存：digital_human_transport
统一 A/V WebSocket：/ws/av/{session_id}
JSON hello/heartbeat
二进制 audio/video 媒体帧
FlashHead JPEG 帧输出
PCM 音频镜像到 A/V WebSocket
```

音箱端需要实现：

```text
初始化时声明 ws_av_clocked
聊天事件中识别 av_stream_url
WebSocket JSON + binary 混合消息处理
24 字节媒体头解析
PCM 播放队列
实际 played_samples 获取
JPEG 解码和渲染
按音频主时钟的视频调度器
降级和重连
联调日志
```

## 16. 当前协议限制

当前 v1 header 中没有单独的 64 位 `audio_start_sample` 字段，只有 `pts_ms`。设备端如需估算音频块起始样本，可使用：

```text
audio_start_sample = round(pts_ms * sample_rate / 1000)
```

严格同步的主依据仍应是本地音频播放器的 `played_samples`，而不是服务端 `pts_ms`。

后续如果音箱端需要样本级包时间戳，可以升级到 v2 header，再增加显式 `audio_start_sample`。当前第一版对接先按 v1 实现。
