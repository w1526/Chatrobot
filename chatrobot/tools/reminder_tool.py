"""MCP Reminder Tool facade for the external tool layer.

This wraps the stage 1-4 Reminder modules behind one structured tool surface.
It has no ASR/TTS/digital-human dependencies and can be called by the existing
ReACT action executor.
"""
from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

try:
    from .reminder_checker import check_due_reminders, get_startup_reminder_status
    from .reminder_models import Reminder
    from .reminder_session_state import (
        ReminderSessionState,
        get_pending_clarification,
        handle_reminder_clarification,
        handle_reminder_completion_confirmation,
        is_completion_confirmation,
        set_pending_clarification,
    )
    from .reminder_store import ReminderStore, get_default_store
    from .reminder_time_parser import DEFAULT_TIMEZONE, parse_chinese_reminder_time
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_checker import check_due_reminders, get_startup_reminder_status
    from reminder_models import Reminder
    from reminder_session_state import (
        ReminderSessionState,
        get_pending_clarification,
        handle_reminder_clarification,
        handle_reminder_completion_confirmation,
        is_completion_confirmation,
        set_pending_clarification,
    )
    from reminder_store import ReminderStore, get_default_store
    from reminder_time_parser import DEFAULT_TIMEZONE, parse_chinese_reminder_time


HEALTH_HINTS = ("吃药", "服药", "量血压", "复诊", "看医生", "去医院", "降压药", "血糖")
CREATE_HINTS = ("提醒我", "帮我提醒", "记得提醒", "叫我", "设个提醒", "创建提醒", "闹钟", "待办", "备忘")
QUERY_PATTERNS = (
    r"(今天|明天|后天)?.{0,8}(有什么|还有什么|哪些|查).{0,6}(提醒|事情|待办)",
    r"我还有什么(提醒|事情|待办)",
    r"最近有什么(提醒|事情|待办)",
)
CANCEL_HINTS = ("取消", "不用提醒", "不要提醒", "别提醒", "不用再提醒")


class ReminderTool:
    """Unified Reminder tool entrypoint."""

    def __init__(self, store: ReminderStore | None = None, state: ReminderSessionState | None = None) -> None:
        self.store = store
        self.state = state

    def execute(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = dict(payload or {})
        resolved_action = str(action or "").strip()
        try:
            if resolved_action == "create":
                return self.create(payload)
            if resolved_action == "query":
                return self.query(payload)
            if resolved_action == "cancel":
                return self.cancel(payload)
            if resolved_action == "complete":
                return self.complete(payload)
            if resolved_action == "check_due":
                return self.check_due(payload)
            if resolved_action == "startup_check":
                return self.startup_check(payload)
            if resolved_action == "handle_clarification":
                return self.handle_clarification(payload)
            if resolved_action == "dispatch_text":
                return self.dispatch_text(payload)
            return _tool_result(False, resolved_action or "unknown", reason="unsupported_action")
        except Exception as exc:  # pragma: no cover - tool failures must be structured
            return _tool_result(False, resolved_action or "unknown", reason=str(exc), data={"error": str(exc)})

    def dispatch_text(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, text, now = _common_payload(payload)
        completion = handle_reminder_completion_confirmation(
            user_id,
            session_id,
            text,
            state=self.state,
            store=self._store(),
        )
        if completion.get("handled"):
            return _from_helper_result("complete", completion)

        pending = self._get_pending(user_id, session_id)
        if pending and _looks_like_time_answer(text):
            return self.handle_clarification(payload)

        if _looks_like_cancel(text):
            return self.cancel(payload)
        if _looks_like_query(text):
            return self.query(payload)
        if _looks_like_create(text):
            return self.create(payload)

        return _tool_result(False, "dispatch_text", should_speak=False, reason="not_reminder_request")

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, text, now = _common_payload(payload)
        parsed = parse_chinese_reminder_time(text, now=now, timezone=str(payload.get("timezone") or DEFAULT_TIMEZONE))
        content = _extract_content(text)
        if not content:
            return _tool_result(
                True,
                "create",
                reason="missing_content",
                message_hint="你希望我提醒你做什么事情？",
                data={"need_clarification": True, "missing_field": "content", "time_parse": parsed},
            )
        if not parsed.get("success"):
            if parsed.get("need_clarification") and parsed.get("missing_field") == "time":
                self._set_pending(user_id, session_id, {
                    "type": "create_reminder",
                    "content": content,
                    "title": f"{content}提醒",
                    "raw_user_input": text,
                    "date_text": parsed.get("date_text"),
                    "time_text": parsed.get("time_text"),
                    "timezone": str(payload.get("timezone") or DEFAULT_TIMEZONE),
                    "missing_field": "time",
                    "priority": "high" if _is_health_content(content) else "normal",
                    "confirm_required": _is_health_content(content),
                    "source": "text",
                })
                date_text = parsed.get("date_text") or ""
                return _tool_result(
                    True,
                    "create",
                    reason="missing_time",
                    message_hint=f"好的，我可以{date_text}提醒您{content}。您希望我几点提醒呢？",
                    data={"need_clarification": True, "missing_field": "time", "time_parse": parsed},
                )
            return _tool_result(
                True,
                "create",
                reason=parsed.get("reason") or "time_parse_failed",
                message_hint="我还没听清提醒时间，请您说得再具体一点。",
                data={"need_clarification": True, "time_parse": parsed},
            )

        priority = str(payload.get("priority") or ("high" if _is_health_content(content) else "normal"))
        confirm_required = bool(payload.get("confirm_required", _is_health_content(content)))
        reminder = self._store().create_reminder(
            user_id=user_id,
            title=str(payload.get("title") or f"{content}提醒"),
            content=content,
            raw_user_input=text,
            remind_at=str(parsed["remind_at"]),
            timezone=str(payload.get("timezone") or DEFAULT_TIMEZONE),
            priority=priority,
            confirm_required=confirm_required,
            source=str(payload.get("source") or "text"),
        )
        return _tool_result(
            True,
            "create",
            reminders=[_reminder_summary(reminder)],
            message_hint=f"好的，我会在{_format_for_speech(reminder.remind_at)}提醒您{content}。",
            data={"reminder": reminder.to_dict(), "time_parse": parsed},
        )

    def query(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, _session_id, text, now = _common_payload(payload)
        start_time, end_time, date_label = _date_range_from_text(text, now)
        reminders = self._store().query_reminders(user_id, status=("pending", "triggered"), start_time=start_time, end_time=end_time)
        summaries = [_reminder_summary(item) for item in reminders]
        if not reminders:
            message = f"{date_label}没有待提醒的事情。" if date_label else "现在没有待提醒的事情。"
        else:
            joined = "，".join(f"{_format_for_speech(item.remind_at)}{item.content}" for item in reminders[:3])
            message = f"{date_label}有{len(reminders)}条提醒：{joined}。" if date_label else f"您还有{len(reminders)}条提醒：{joined}。"
        return _tool_result(True, "query", reminders=summaries, message_hint=message, data={"count": len(reminders), "date_label": date_label})

    def cancel(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, _session_id, text, now = _common_payload(payload)
        start_time, end_time, _date_label = _date_range_from_text(text, now)
        content = _extract_content(text, remove_cancel=True)
        candidates = self._store().query_reminders(user_id, status=("pending", "triggered"), start_time=start_time, end_time=end_time)
        matched = _match_reminders(candidates, content)
        if not matched:
            return _tool_result(True, "cancel", reason="not_found", message_hint="我没有找到要取消的提醒。", data={"query_content": content})
        cancelled = self._store().cancel_reminder(user_id, matched[0].id)
        reminders = [_reminder_summary(cancelled)] if cancelled is not None else []
        content_text = (cancelled.content if cancelled else content) or "这条"
        return _tool_result(True, "cancel", reminders=reminders, message_hint=f"好的，我已经取消{content_text}提醒。")

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, text, _now = _common_payload(payload)
        reminder_id = str(payload.get("reminder_id") or "").strip()
        if reminder_id:
            reminder = self._store().complete_reminder(user_id, reminder_id)
            if reminder is None:
                return _tool_result(False, "complete", reason="reminder_not_found", message_hint="没有找到可完成的提醒。")
            return _tool_result(True, "complete", reminders=[_reminder_summary(reminder)], message_hint=f"好的，我已经帮您把{reminder.content}标记为完成。")
        completion = handle_reminder_completion_confirmation(user_id, session_id, text, state=self.state, store=self._store())
        return _from_helper_result("complete", completion)

    def handle_clarification(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, text, now = _common_payload(payload)
        result = handle_reminder_clarification(user_id, session_id, text, now=now, state=self.state, store=self._store())
        return _from_helper_result("handle_clarification", result)

    def check_due(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, _text, now = _common_payload(payload)
        result = check_due_reminders(user_id, session_id, now=now, store=self._store(), state=self.state)
        return _check_result("check_due", result)

    def startup_check(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id, session_id, _text, now = _common_payload(payload)
        result = get_startup_reminder_status(user_id, session_id, now=now, store=self._store(), state=self.state)
        return _check_result("startup_check", result)

    def _store(self) -> ReminderStore:
        return self.store or get_default_store()

    def _get_pending(self, user_id: str, session_id: str) -> Optional[dict[str, Any]]:
        if self.state is not None:
            return self.state.get_pending_clarification(user_id, session_id)
        return get_pending_clarification(user_id, session_id)

    def _set_pending(self, user_id: str, session_id: str, payload: dict[str, Any]) -> None:
        if self.state is not None:
            self.state.set_pending_clarification(user_id, session_id, payload)
        else:
            set_pending_clarification(user_id, session_id, payload)


def _common_payload(payload: dict[str, Any]) -> tuple[str, str, str, datetime | None]:
    user_id = str(payload.get("user_id") or payload.get("session_id") or "default_user")
    session_id = str(payload.get("session_id") or user_id or "default_session")
    text = str(payload.get("text") or payload.get("raw_text") or payload.get("query") or "")
    now = payload.get("now")
    return user_id, session_id, text, now if isinstance(now, datetime) else None


def _looks_like_create(text: str) -> bool:
    raw = str(text or "")
    return any(hint in raw for hint in CREATE_HINTS)


def _looks_like_query(text: str) -> bool:
    raw = str(text or "")
    return any(re.search(pattern, raw) for pattern in QUERY_PATTERNS)


def _looks_like_cancel(text: str) -> bool:
    raw = str(text or "")
    return "提醒" in raw and any(hint in raw for hint in CANCEL_HINTS)


def _looks_like_time_answer(text: str) -> bool:
    raw = str(text or "").strip()
    return bool(re.search(r"(早上|上午|中午|下午|晚上)?([0-9一二两三四五六七八九十]{1,3})点|半小时后|分钟后|小时后", raw))


def looks_like_reminder_tool_request(text: str) -> bool:
    raw = str(text or "")
    return (
        _looks_like_create(raw)
        or _looks_like_query(raw)
        or _looks_like_cancel(raw)
        or is_completion_confirmation(raw)
        or _looks_like_time_answer(raw)
    )


def _is_health_content(content: str) -> bool:
    return any(hint in str(content or "") for hint in HEALTH_HINTS)


def _extract_content(text: str, *, remove_cancel: bool = False) -> str:
    raw = str(text or "").strip()
    if remove_cancel:
        for hint in CANCEL_HINTS + ("把那个", "把", "了"):
            raw = raw.replace(hint, "")
    raw = re.sub(r"(今天|明天|后天|今日|明日)?(早上|上午|中午|下午|晚上)?", "", raw, count=1)
    raw = re.sub(r"([0-9一二两三四五六七八九十]{1,3})点(半|[0-9一二两三四五六七八九十]{1,3}分?)?", "", raw)
    raw = re.sub(r"(半|[0-9一二两三四五六七八九十]{1,4})(分钟|分|小时|钟头)后", "", raw)
    raw = re.sub(r"[0-9]{4}年[0-9]{1,2}月[0-9]{1,2}日?", "", raw)
    raw = re.sub(r"[0-9]{1,2}月[0-9]{1,2}日?", "", raw)
    for token in ("提醒我", "帮我提醒", "记得提醒", "叫我", "提醒", "设个", "创建", "闹钟", "待办", "备忘", "我", "一下", "的"):
        raw = raw.replace(token, "")
    return raw.strip(" ，。！？!?,.")[:80]


def _date_range_from_text(text: str, now: datetime | None) -> tuple[str | None, str | None, str]:
    current = _coerce_now(now)
    raw = str(text or "")
    target = None
    label = ""
    if "后天" in raw:
        target = current.date() + timedelta(days=2)
        label = "后天"
    elif "明天" in raw or "明日" in raw:
        target = current.date() + timedelta(days=1)
        label = "明天"
    elif "今天" in raw or "今日" in raw:
        target = current.date()
        label = "今天"
    else:
        m = re.search(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日?", raw)
        if m:
            target = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
            label = m.group(0)
        else:
            m = re.search(r"([0-9]{1,2})月([0-9]{1,2})日?", raw)
            if m:
                target = datetime(current.year, int(m.group(1)), int(m.group(2))).date()
                label = m.group(0)
    if target is None:
        return None, None, ""
    tz = current.tzinfo or ZoneInfo(DEFAULT_TIMEZONE)
    start = datetime.combine(target, time.min, tzinfo=tz).isoformat()
    end = datetime.combine(target, time.max.replace(microsecond=0), tzinfo=tz).isoformat()
    return start, end, label


def _coerce_now(now: datetime | None) -> datetime:
    tz = ZoneInfo(DEFAULT_TIMEZONE)
    current = now or datetime.now(tz)
    if current.tzinfo is None:
        return current.replace(tzinfo=tz)
    return current.astimezone(tz)


def _match_reminders(candidates: list[Reminder], content: str) -> list[Reminder]:
    if not content:
        return candidates[:1]
    return [item for item in candidates if content in item.content or item.content in content]


def _from_helper_result(action: str, result: dict[str, Any]) -> dict[str, Any]:
    success = bool(result.get("success"))
    handled = bool(result.get("handled"))
    reminder = result.get("reminder") if isinstance(result.get("reminder"), dict) else None
    reminders = [_reminder_payload_summary(reminder)] if reminder else []
    return _tool_result(
        handled,
        action,
        should_speak=handled,
        reason=str(result.get("reason") or ""),
        reminders=reminders,
        message_hint=str(result.get("message_hint") or ("好的，我已经帮您标记为完成了。" if success else "")) or None,
        data=result,
    )


def _check_result(action: str, result: dict[str, Any]) -> dict[str, Any]:
    return _tool_result(
        True,
        action,
        should_speak=bool(result.get("should_speak")),
        reason=str(result.get("reason") or ""),
        reminders=list(result.get("reminders") or []),
        message_hint=result.get("message_hint"),
        data=result,
    )


def _tool_result(
    success: bool,
    action: str,
    *,
    should_speak: bool = True,
    reason: str | None = None,
    reminders: list[dict[str, Any]] | None = None,
    message_hint: str | None = None,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "success": bool(success),
        "ok": bool(success),
        "action_type": "mcp_reminder",
        "action": action,
        "should_speak": bool(should_speak),
        "reason": reason,
        "reminders": list(reminders or []),
        "message_hint": message_hint,
        "data": dict(data or {}),
        "result": message_hint or reason or "",
        "side_effect": "reminder_store",
    }


def _reminder_summary(reminder: Reminder | None) -> dict[str, Any]:
    if reminder is None:
        return {}
    return {
        "id": reminder.id,
        "content": reminder.content,
        "remind_at": reminder.remind_at,
        "priority": reminder.priority,
        "confirm_required": reminder.confirm_required,
        "status": reminder.status,
    }


def _reminder_payload_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": payload.get("id", ""),
        "content": payload.get("content", ""),
        "remind_at": payload.get("remind_at", ""),
        "priority": payload.get("priority", ""),
        "confirm_required": bool(payload.get("confirm_required")),
        "status": payload.get("status", ""),
    }


def _format_for_speech(value: str) -> str:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)
    if dt.tzinfo is not None:
        dt = dt.astimezone(ZoneInfo(DEFAULT_TIMEZONE))
    return f"{dt.year}年{dt.month}月{dt.day}日{dt.hour:02d}点{dt.minute:02d}分"
