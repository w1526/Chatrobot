"""Shared logging helpers for rebuild services."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


LOG_DIR = Path(os.getenv("CHATROBOT_LOG_DIR", "/app/logs"))
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    LOG_DIR = Path("/tmp/chatrobot_logs")
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _build_logger() -> logging.Logger:
    log = logging.getLogger("chatrobot")
    log.setLevel(logging.INFO)
    if log.handlers:
        return log
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    log.addHandler(stream)
    try:
        file_handler = logging.FileHandler(LOG_DIR / "chatrobot.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        log.addHandler(file_handler)
    except Exception:
        pass
    return log


logger = _build_logger()


def _append(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
    except Exception as exc:  # pragma: no cover
        logger.warning("log append failed path=%s err=%s", path, exc)


def write_search_trace(text: str) -> None:
    _append(LOG_DIR / "search_pipeline.log", _stamp() + "\n" + str(text))


def write_memory_retrieval_log(
    session_id: str,
    phase: str,
    query: str,
    memories: Sequence[Any] | None = None,
    merged: Sequence[Any] | None = None,
) -> None:
    lines = [
        _stamp(),
        f"session={session_id} phase={phase} query={query}",
        f"memories={list(memories or [])}",
    ]
    if merged is not None:
        lines.append(f"merged={list(merged)}")
    _append(LOG_DIR / "memory_retrieval.log", "\n".join(lines))


def write_node_timing_trace(
    source: str,
    session_id: str,
    user_text: str,
    pipeline_wall_ms: float,
    timing_md: str,
    *,
    first_token_ms: float | None = None,
) -> None:
    lines = [
        _stamp(),
        f"source={source} session={session_id} wall_ms={pipeline_wall_ms:.2f}",
        f"first_token_ms={first_token_ms:.2f}" if first_token_ms is not None else "first_token_ms=",
        f"user={user_text}",
        str(timing_md),
    ]
    _append(LOG_DIR / "node_timing.log", "\n".join(lines))


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()

