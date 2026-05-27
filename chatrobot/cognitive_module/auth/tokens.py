"""Small signed bearer token helper used by the local auth service."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    padded = raw + "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _signature(data: str, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), data.encode("ascii"), hashlib.sha256).digest()
    return _b64url_encode(digest)


def create_token(payload: dict[str, Any], secret: str) -> str:
    header = {"alg": "HS256", "typ": "CHATROBOT"}
    left = "{}.{}".format(
        _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")),
        _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")),
    )
    return "{}.{}".format(left, _signature(left, secret))


def parse_token(token: str, secret: str) -> dict[str, Any]:
    parts = str(token or "").split(".")
    if len(parts) != 3:
        raise ValueError("invalid_token")
    left = "{}.{}".format(parts[0], parts[1])
    if not hmac.compare_digest(_signature(left, secret), parts[2]):
        raise ValueError("invalid_token_signature")
    payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    exp = float(payload.get("exp") or 0)
    if exp and exp < time.time():
        raise ValueError("token_expired")
    return payload


def token_hash(token: str) -> str:
    return hashlib.sha256(str(token or "").encode("utf-8")).hexdigest()
