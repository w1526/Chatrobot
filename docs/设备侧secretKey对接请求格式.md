# 设备侧 secretKey 对接请求格式

## 一、现在最新的请求流程

现在设备侧只用一个鉴权字段：

```http
secretKey: <secretKey>
```

这个值必须等于我们后端 `.env` 里的：

```env
DEVICE_SECRET_KEY=<secretKey>
```

`deviceSn` 保留，但只作为设备标识，不参与鉴权。

## 1. 初始化 init

接口：

```http
POST /api/device/session/init
```

Header：

```http
Content-Type: application/json
secretKey: <secretKey>
```

Body：

```json
{
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "person_id": "debug:local_device_001",
  "elderInfo": {
    "name": "张三",
    "age": 78
  }
}
```

也可以把 `secretKey` 放 body 里：

```json
{
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "secretKey": "<secretKey>",
  "person_id": "debug:local_device_001"
}
```

返回示例：

```json
{
  "ok": true,
  "success": true,
  "token_type": "bearer",
  "access_token": "<secretKey>",
  "expires_at": 0,
  "deviceSn": "LOCAL-DEVICE-TEST-001",
  "person_id": "debug:local_device_001",
  "session_id": "debug:local_device_001"
}
```

这里的 `access_token` 只是兼容字段，值和 `secretKey` 一样。

## 2. 上传音频素材

接口：

```http
POST /api/tts/voice/upload
```

Header：

```http
secretKey: <secretKey>
```

FormData：

```text
deviceSn=LOCAL-DEVICE-TEST-001
person_id=debug:local_device_001
ref_text=本地测试音频素材
file=@voice.webm
```

curl 示例：

```bash
curl -X POST "$BASE/api/tts/voice/upload" \
  -H "secretKey: $SECRET" \
  -F "deviceSn=$DEVICE_SN" \
  -F "person_id=$PERSON_ID" \
  -F "ref_text=本地测试音频素材" \
  -F "file=@voice.webm;type=audio/webm"
```

## 3. 上传图片素材

接口：

```http
POST /api/digital-human/face/upload
```

Header：

```http
secretKey: <secretKey>
```

FormData：

```text
deviceSn=LOCAL-DEVICE-TEST-001
person_id=debug:local_device_001
file=@face.jpg
```

curl 示例：

```bash
curl -X POST "$BASE/api/digital-human/face/upload" \
  -H "secretKey: $SECRET" \
  -F "deviceSn=$DEVICE_SN" \
  -F "person_id=$PERSON_ID" \
  -F "file=@face.jpg;type=image/jpeg"
```

## 4. 语音聊天上传

如果是上传用户说话音频走聊天链路：

```http
POST /api/chat/audio/stream
```

Header：

```http
secretKey: <secretKey>
```

FormData：

```text
deviceSn=LOCAL-DEVICE-TEST-001
person_id=debug:local_device_001
file=@voice.webm
```

curl 示例：

```bash
curl -N -X POST "$BASE/api/chat/audio/stream" \
  -H "secretKey: $SECRET" \
  -F "deviceSn=$DEVICE_SN" \
  -F "person_id=$PERSON_ID" \
  -F "file=@voice.webm;type=audio/webm"
```

## 二、现在统一后的 POST Header 格式

JSON 接口：

```http
POST /api/xxx HTTP/1.1
Host: <host>:8002
Content-Type: application/json
secretKey: <secretKey>
```

文件上传接口：

```http
POST /api/xxx HTTP/1.1
Host: <host>:8002
Content-Type: multipart/form-data
secretKey: <secretKey>
```

实际使用 SDK 或 curl 时，`multipart/form-data` 的 boundary 通常由客户端自动生成，不建议手动写死。
