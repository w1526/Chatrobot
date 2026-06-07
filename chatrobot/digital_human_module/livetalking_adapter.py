"""Small HTTP adapter for an external LiveTalking runtime.

The adapter gives Docker Compose a stable `livetalking_service:8010` target
without pretending to be a realtime engine. Configure LIVETALKING_UPSTREAM_URL
to a real LiveTalking process that exposes /offer and /humanaudio.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response


UPSTREAM_URL = os.getenv("LIVETALKING_UPSTREAM_URL", "").strip().rstrip("/")
LIVETALKING_DIR = Path(os.getenv("LIVETALKING_DIR", "/models/digital_human/LiveTalking"))
TIMEOUT = max(3, int(os.getenv("LIVETALKING_ADAPTER_TIMEOUT", "30")))

app = FastAPI(title="LiveTalking Adapter")


def _repo_found() -> bool:
    return (LIVETALKING_DIR / "app.py").exists()


def _upstream_ready() -> bool:
    if not UPSTREAM_URL:
        return False
    for path in ("/health", "/"):
        try:
            resp = requests.get(f"{UPSTREAM_URL}{path}", timeout=3)
            if resp.status_code < 500:
                return True
        except Exception:
            continue
    return False


def _status() -> Dict[str, Any]:
    ready = _upstream_ready()
    return {
        "ok": ready,
        "status": "ready" if ready else "unavailable",
        "service": "livetalking_adapter",
        "upstream_url_configured": bool(UPSTREAM_URL),
        "upstream_ready": ready,
        "livetalking_dir": str(LIVETALKING_DIR),
        "livetalking_repo_found": _repo_found(),
        "message": (
            "LiveTalking upstream is reachable."
            if ready
            else "Set LIVETALKING_UPSTREAM_URL to a running LiveTalking service."
        ),
    }


@app.get("/")
@app.get("/health")
async def health() -> Dict[str, Any]:
    return _status()


def _unavailable() -> JSONResponse:
    return JSONResponse(_status(), status_code=503)


async def _proxy(request: Request, path: str) -> Response:
    if not _upstream_ready():
        return _unavailable()
    body = await request.body()
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() in {"content-type", "accept"}
    }
    try:
        resp = requests.request(
            request.method,
            f"{UPSTREAM_URL}{path}",
            params=dict(request.query_params),
            data=body,
            headers=headers,
            timeout=TIMEOUT,
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "status": "error", "message": str(exc)}, status_code=502)
    content_type = resp.headers.get("content-type", "application/json")
    return Response(content=resp.content, status_code=resp.status_code, media_type=content_type)


@app.post("/offer")
async def offer(request: Request) -> Response:
    return await _proxy(request, "/offer")


@app.post("/humanaudio")
async def humanaudio(request: Request) -> Response:
    return await _proxy(request, "/humanaudio")

