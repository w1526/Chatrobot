#!/usr/bin/env python3
"""Smoke checks for the LiveTalking/WebRTC digital-human route."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests


def _json(resp: requests.Response) -> dict[str, Any]:
    try:
        return resp.json()
    except Exception:
        return {"text": resp.text[-1000:]}


def _post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    resp = requests.post(url, json=payload, timeout=timeout)
    data = _json(resp)
    data["_status_code"] = resp.status_code
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Check LiveTalking/WebRTC avatar readiness.")
    parser.add_argument("--vision-url", default="http://127.0.0.1:8003", help="vision_service base URL")
    parser.add_argument("--session-id", default=f"webrtc-smoke-{int(time.time())}", help="avatar session ID")
    parser.add_argument("--avatar-id", default="musetalk_avatar1", help="LiveTalking avatar ID")
    parser.add_argument("--offer-sdp-file", default="", help="Optional local WebRTC offer SDP file")
    parser.add_argument("--audio-path", default="", help="Optional audio path visible inside vision_service")
    parser.add_argument("--require-ready", action="store_true", help="Fail if health does not report webrtc_ready=true")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    base = args.vision_url.rstrip("/")
    report: dict[str, Any] = {"vision_url": base, "session_id": args.session_id}

    health_resp = requests.get(f"{base}/health", timeout=args.timeout)
    health = _json(health_resp)
    report["health"] = health
    if args.require_ready and not bool(health.get("webrtc_ready")):
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2

    init_payload = {
        "session_id": args.session_id,
        "avatar_id": args.avatar_id,
        "backend": "livetalking_musetalk",
        "stream_mode": "webrtc",
    }
    report["avatar_init"] = _post_json(f"{base}/avatar/init", init_payload, args.timeout)

    if args.offer_sdp_file:
        offer_path = Path(args.offer_sdp_file)
        offer_payload = {
            "type": "offer",
            "sdp": offer_path.read_text(encoding="utf-8"),
            "session_id": args.session_id,
        }
        report["avatar_offer"] = _post_json(f"{base}/avatar/offer", offer_payload, args.timeout)
    else:
        report["avatar_offer"] = {"skipped": True, "reason": "pass --offer-sdp-file to proxy a browser offer"}

    if args.audio_path:
        speak_payload = {
            "session_id": args.session_id,
            "avatar_id": args.avatar_id,
            "audio_path": args.audio_path,
            "stream_mode": "webrtc",
        }
        report["avatar_speak"] = _post_json(f"{base}/avatar/speak", speak_payload, args.timeout)
    else:
        report["avatar_speak"] = {"skipped": True, "reason": "pass --audio-path to send audio to LiveTalking"}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

