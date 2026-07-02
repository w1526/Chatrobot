#!/usr/bin/env python3
"""Minimal ws_av_clocked device-side debug client.

This script intentionally uses only the Python standard library so it can run
on small speaker images before the real device SDK is ready.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HEADER = struct.Struct("!BBHIIIII")
KIND_AUDIO = 1
KIND_VIDEO = 2
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _read_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _connect(url: str, timeout: float) -> socket.socket:
    parsed = urlparse(url)
    if parsed.scheme not in {"ws", "wss"}:
        raise ValueError("url must start with ws:// or wss://")

    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    raw = socket.create_connection((host, port), timeout=timeout)
    sock: socket.socket
    if parsed.scheme == "wss":
        sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
    else:
        sock = raw
    sock.settimeout(timeout)

    key = base64.b64encode(os.urandom(16)).decode("ascii")
    host_header = f"{host}:{port}" if parsed.port else host
    request = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    ).encode("ascii")
    sock.sendall(request)

    response = b""
    while b"\r\n\r\n" not in response:
        response += sock.recv(4096)
        if not response:
            raise ConnectionError("empty handshake response")

    header_text = response.split(b"\r\n\r\n", 1)[0].decode("iso-8859-1")
    if " 101 " not in header_text.split("\r\n", 1)[0]:
        raise ConnectionError(f"websocket handshake failed: {header_text}")
    expected_accept = base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
    if expected_accept not in header_text:
        raise ConnectionError("websocket accept key mismatch")
    return sock


def _send_frame(sock: socket.socket, opcode: int, payload: bytes = b"") -> None:
    first = 0x80 | (opcode & 0x0F)
    mask_bit = 0x80
    length = len(payload)
    if length < 126:
        header = bytes([first, mask_bit | length])
    elif length <= 0xFFFF:
        header = bytes([first, mask_bit | 126]) + struct.pack("!H", length)
    else:
        header = bytes([first, mask_bit | 127]) + struct.pack("!Q", length)
    mask = os.urandom(4)
    masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    sock.sendall(header + mask + masked)


def _read_frame(sock: socket.socket) -> tuple[int, bytes]:
    first, second = _read_exact(sock, 2)
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    if length == 126:
        length = struct.unpack("!H", _read_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _read_exact(sock, 8))[0]
    mask = _read_exact(sock, 4) if masked else b""
    payload = _read_exact(sock, length) if length else b""
    if masked:
        payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
    return opcode, payload


def _decode_media(payload: bytes) -> tuple[dict[str, Any], bytes]:
    if len(payload) < HEADER.size:
        raise ValueError(f"binary frame shorter than header: {len(payload)}")
    version, kind, channels, sequence, pts_ms, sample_rate, frame_index, payload_size = HEADER.unpack(payload[: HEADER.size])
    body = payload[HEADER.size :]
    header = {
        "version": version,
        "kind": "audio" if kind == KIND_AUDIO else "video" if kind == KIND_VIDEO else f"unknown:{kind}",
        "channels": channels,
        "sequence": sequence,
        "pts_ms": pts_ms,
        "sample_rate": sample_rate,
        "frame_index": frame_index,
        "payload_size": payload_size,
    }
    if len(body) != payload_size:
        header["payload_size_actual"] = len(body)
    return header, body


def _write_jsonl(path: Path | None, item: dict[str, Any]) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve() if args.save_media and args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "events.ndjson" if output_dir else None
    audio_path = output_dir / "audio.pcm" if output_dir else None

    sock = _connect(args.url, args.timeout)
    print(f"connected url={args.url}")
    print("protocol=ws_av_clocked clock_mode=audio_master endpoint=/ws/av/")

    started_at = time.monotonic()
    first_audio_at: float | None = None
    sample_rate = 48000
    fps = 25
    audio_chunks = 0
    audio_samples_received = 0
    video_frames = 0
    last_video_frame = -1
    dropped_estimate = 0
    next_status_at = started_at + args.status_every

    audio_file = audio_path.open("ab") if audio_path and args.save_media else None
    try:
        while True:
            now = time.monotonic()
            if args.seconds > 0 and now - started_at >= args.seconds:
                break

            opcode, payload = _read_frame(sock)
            if opcode == 0x8:
                print("server closed websocket")
                break
            if opcode == 0x9:
                _send_frame(sock, 0xA, payload)
                continue
            if opcode == 0x1:
                text = payload.decode("utf-8", errors="replace")
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    event = {"type": "text", "raw": text}
                if event.get("type") == "hello":
                    sample_rate = int(event.get("sample_rate") or sample_rate)
                    fps = int(event.get("fps") or fps)
                _write_jsonl(events_path, {"kind": "control", "event": event})
                print(f"control {json.dumps(event, ensure_ascii=False)}")
                continue
            if opcode != 0x2:
                continue

            header, body = _decode_media(payload)
            _write_jsonl(events_path, {"kind": "media", "header": header})
            if header["kind"] == "audio":
                sample_rate = int(header.get("sample_rate") or sample_rate)
                channels = max(1, int(header.get("channels") or 1))
                chunk_samples = len(body) // 2 // channels
                audio_chunks += 1
                audio_samples_received += chunk_samples
                if first_audio_at is None:
                    first_audio_at = time.monotonic()
                if audio_file:
                    audio_file.write(body)
            elif header["kind"] == "video":
                video_frames += 1
                frame_index = int(header.get("frame_index") or 0)
                if output_dir and args.save_media:
                    (output_dir / f"frame_{frame_index:06d}.jpg").write_bytes(body)
                if frame_index <= last_video_frame:
                    dropped_estimate += 1
                last_video_frame = max(last_video_frame, frame_index)

            if time.monotonic() >= next_status_at:
                if first_audio_at is None:
                    played_samples = 0
                else:
                    elapsed = max(0.0, time.monotonic() - first_audio_at)
                    played_samples = min(audio_samples_received, int(elapsed * sample_rate))
                target_frame = round(played_samples / max(1, sample_rate) * fps)
                print(
                    "status "
                    f"audio_chunks={audio_chunks} "
                    f"audio_samples={audio_samples_received} "
                    f"played_samples~={played_samples} "
                    f"target_frame={target_frame} "
                    f"video_frames={video_frames} "
                    f"last_video_frame={last_video_frame} "
                    f"late_or_duplicate_frames={dropped_estimate}"
                )
                next_status_at = time.monotonic() + args.status_every
    finally:
        if audio_file:
            audio_file.close()
        try:
            _send_frame(sock, 0x8)
        except Exception:
            pass
        sock.close()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Debug a /ws/av/ ws_av_clocked stream from the device side.")
    parser.add_argument("--url", default="ws://127.0.0.1:8003/ws/av/default", help="ws:// or wss:// URL to /ws/av/{session_id}")
    parser.add_argument("--seconds", type=float, default=30.0, help="How long to listen. Use 0 to run until closed.")
    parser.add_argument("--timeout", type=float, default=10.0, help="Socket timeout in seconds.")
    parser.add_argument("--status-every", type=float, default=1.0, help="Print status every N seconds.")
    parser.add_argument("--save-media", action="store_true", help="Save audio.pcm, frame_*.jpg, and events.ndjson.")
    parser.add_argument("--output-dir", default="/tmp/ws-av-debug", help="Directory used when --save-media is set.")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
