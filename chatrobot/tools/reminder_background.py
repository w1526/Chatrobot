"""Lightweight background polling for due Reminder notifications."""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime
from typing import Any

try:
    from .reminder_tool import ReminderTool
except Exception:  # pragma: no cover - support direct imports
    from reminder_tool import ReminderTool


logger = logging.getLogger(__name__)


class ReminderBackgroundScheduler:
    """Small in-process due-check scheduler.

    The scheduler only queues notifications when ReminderTool says
    ``should_speak=true``. Silent/no-action checks are intentionally dropped.
    """

    def __init__(self, reminder_tool: ReminderTool, interval_seconds: int = 60) -> None:
        self.reminder_tool = reminder_tool
        self.interval_seconds = max(5, int(interval_seconds or 60))
        self._sessions: set[tuple[str, str]] = set()
        self._notifications: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def register_session(self, user_id: str, session_id: str) -> None:
        resolved_user_id = str(user_id or session_id or "default_user")
        resolved_session_id = str(session_id or resolved_user_id or "default_session")
        with self._lock:
            self._sessions.add((resolved_user_id, resolved_session_id))

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="reminder-background-check", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def check_once(self, now: datetime | None = None) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions)
        emitted: list[dict[str, Any]] = []
        for user_id, session_id in sessions:
            result = self.reminder_tool.execute(
                "check_due",
                {"user_id": user_id, "session_id": session_id, "now": now},
            )
            if not result.get("should_speak"):
                continue
            item = {
                "user_id": user_id,
                "session_id": session_id,
                "action": "check_due",
                "should_speak": True,
                "message_hint": result.get("message_hint"),
                "reminders": list(result.get("reminders") or []),
                "reason": result.get("reason") or "",
                "checked_at": ((result.get("data") or {}) if isinstance(result.get("data"), dict) else {}).get("checked_at"),
            }
            with self._lock:
                bucket = self._notifications[session_id]
                bucket.append(item)
                del bucket[:-20]
            emitted.append(item)
        return emitted

    def drain(self, session_id: str) -> list[dict[str, Any]]:
        resolved_session_id = str(session_id or "default_session")
        with self._lock:
            items = list(self._notifications.get(resolved_session_id) or [])
            self._notifications[resolved_session_id] = []
        return items

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.check_once()
            except Exception as exc:  # pragma: no cover - defensive background guard
                logger.exception("reminder background check failed: %s", exc)
