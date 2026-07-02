"""Chinese time parsing for the MCP Reminder Tool.

Stage 2 scope: parse reminder time expressions only. This module has no
side effects and does not create reminders or touch the ReACT/MCP flow.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo


DEFAULT_TIMEZONE = "Asia/Shanghai"
PERIOD_DEFAULTS = {
    "早上": (9, 0),
    "上午": (9, 0),
    "中午": (12, 0),
    "下午": (15, 0),
    "晚上": (20, 0),
}
PERIODS = tuple(PERIOD_DEFAULTS.keys())

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def parse_chinese_reminder_time(
    text: str,
    now: datetime | None = None,
    timezone: str = DEFAULT_TIMEZONE,
) -> dict[str, Any]:
    """Parse common Chinese reminder time expressions into a concrete datetime.

    The return shape is intentionally dict-based for easy handoff to later MCP
    tool layers.
    """
    try:
        tz = ZoneInfo(timezone or DEFAULT_TIMEZONE)
    except Exception:
        tz = ZoneInfo(DEFAULT_TIMEZONE)
        timezone = DEFAULT_TIMEZONE

    current = _coerce_now(now, tz)
    raw_text = str(text or "")
    normalized = _normalize_text(raw_text)
    if not normalized:
        return _failure("输入为空", normalized_text=normalized)

    relative = _parse_relative_time(normalized, current)
    if relative is not None:
        remind_at, time_text = relative
        return _success(remind_at, date_text=None, time_text=time_text, normalized_text=_format_normalized(remind_at))

    target_date, date_text = _parse_date(normalized, current)
    parsed_time = _parse_time_of_day(normalized)
    if date_text and target_date is None:
        return _failure("日期不合法", date_text=date_text, normalized_text=normalized)
    if parsed_time is None:
        if date_text:
            return _clarify(
                "缺少具体提醒时间",
                missing_field="time",
                date_text=date_text,
                normalized_text=normalized,
            )
        return _clarify("未能识别提醒时间", missing_field="time", normalized_text=normalized)

    hour, minute, time_text = parsed_time
    if target_date is None:
        target_date = current.date()
        date_text = "今天"

    try:
        remind_at = datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            hour,
            minute,
            tzinfo=tz,
        )
    except ValueError as exc:
        return _failure(str(exc), date_text=date_text, time_text=time_text, normalized_text=normalized)

    return _success(
        remind_at,
        date_text=date_text,
        time_text=time_text,
        normalized_text=_format_normalized(remind_at),
    )


def _coerce_now(now: datetime | None, tz: ZoneInfo) -> datetime:
    current = now or datetime.now(tz)
    if current.tzinfo is None:
        return current.replace(tzinfo=tz)
    return current.astimezone(tz)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or "").translate(_FULLWIDTH_DIGITS).strip())


def _parse_relative_time(text: str, now: datetime) -> Optional[tuple[datetime, str]]:
    match = re.search(r"(半|[0-9]+|[零〇一二两三四五六七八九十]{1,4})(?:个)?(分钟|分|小时|钟头)后", text)
    if not match:
        return None

    raw_num = match.group(1)
    unit = match.group(2)
    time_text = match.group(0)
    if raw_num == "半" and unit in {"小时", "钟头"}:
        delta = timedelta(minutes=30)
    else:
        number = _parse_number(raw_num)
        if number is None or number <= 0:
            return None
        if unit in {"小时", "钟头"}:
            delta = timedelta(hours=number)
        else:
            delta = timedelta(minutes=number)
    return now + delta, time_text


def _parse_date(text: str, now: datetime):
    if "后天" in text:
        return now.date() + timedelta(days=2), "后天"
    if "明天" in text or "明日" in text:
        return now.date() + timedelta(days=1), "明天" if "明天" in text else "明日"
    if "今天" in text or "今日" in text:
        return now.date(), "今天" if "今天" in text else "今日"

    explicit_year = re.search(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日?", text)
    if explicit_year:
        year = int(explicit_year.group(1))
        month = int(explicit_year.group(2))
        day = int(explicit_year.group(3))
        try:
            return datetime(year, month, day).date(), explicit_year.group(0)
        except ValueError:
            return None, explicit_year.group(0)

    month_day = re.search(r"([0-9]{1,2})月([0-9]{1,2})日?", text)
    if month_day:
        month = int(month_day.group(1))
        day = int(month_day.group(2))
        year = now.year
        try:
            candidate = datetime(year, month, day).date()
        except ValueError:
            return None, month_day.group(0)
        if candidate < now.date():
            try:
                candidate = datetime(year + 1, month, day).date()
            except ValueError:
                return None, month_day.group(0)
        return candidate, month_day.group(0)

    return None, None


def _parse_time_of_day(text: str) -> Optional[tuple[int, int, str]]:
    explicit = re.search(
        r"(早上|上午|中午|下午|晚上)?([0-9]{1,2}|[零〇一二两三四五六七八九十]{1,4})点(半|[0-9]{1,2}分?|[零〇一二两三四五六七八九十]{1,4}分?)?",
        text,
    )
    if explicit:
        period = explicit.group(1) or ""
        raw_hour = explicit.group(2)
        raw_minute = explicit.group(3) or ""
        hour_value = _parse_number(raw_hour)
        if hour_value is None:
            return None
        minute = _parse_minute(raw_minute)
        if minute is None:
            return None
        hour = _apply_period(hour_value, period)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour, minute, explicit.group(0)

    for period, (hour, minute) in PERIOD_DEFAULTS.items():
        if period in text:
            return hour, minute, period
    return None


def _parse_minute(raw: str) -> Optional[int]:
    value = str(raw or "").strip()
    if not value:
        return 0
    if value == "半":
        return 30
    value = value.removesuffix("分")
    number = _parse_number(value)
    return number if number is not None else None


def _apply_period(hour: int, period: str) -> int:
    if period in {"下午", "晚上"} and 1 <= hour <= 11:
        return hour + 12
    if period == "中午" and hour == 0:
        return 12
    if period == "中午" and 1 <= hour <= 10:
        return hour + 12
    return hour


def _parse_number(raw: str) -> Optional[int]:
    value = str(raw or "").strip().translate(_FULLWIDTH_DIGITS)
    if not value:
        return None
    if value.isdigit():
        return int(value)
    if value in _CN_DIGITS:
        return _CN_DIGITS[value]
    if value == "十":
        return 10
    if value.startswith("十"):
        tail = value[1:]
        tail_value = _CN_DIGITS.get(tail)
        return 10 + tail_value if tail_value is not None else None
    if "十" in value:
        head, tail = value.split("十", 1)
        head_value = _CN_DIGITS.get(head)
        if head_value is None:
            return None
        if not tail:
            return head_value * 10
        tail_value = _CN_DIGITS.get(tail)
        if tail_value is None:
            return None
        return head_value * 10 + tail_value
    return None


def _success(remind_at: datetime, date_text: str | None, time_text: str | None, normalized_text: str) -> dict[str, Any]:
    return {
        "success": True,
        "remind_at": remind_at.replace(microsecond=0).isoformat(),
        "date_text": date_text,
        "time_text": time_text,
        "need_clarification": False,
        "missing_field": None,
        "reason": None,
        "normalized_text": normalized_text,
    }


def _clarify(
    reason: str,
    *,
    missing_field: str,
    date_text: str | None = None,
    time_text: str | None = None,
    normalized_text: str = "",
) -> dict[str, Any]:
    return {
        "success": False,
        "remind_at": None,
        "date_text": date_text,
        "time_text": time_text,
        "need_clarification": True,
        "missing_field": missing_field,
        "reason": reason,
        "normalized_text": normalized_text,
    }


def _failure(
    reason: str,
    *,
    date_text: str | None = None,
    time_text: str | None = None,
    normalized_text: str = "",
) -> dict[str, Any]:
    return {
        "success": False,
        "remind_at": None,
        "date_text": date_text,
        "time_text": time_text,
        "need_clarification": False,
        "missing_field": None,
        "reason": reason,
        "normalized_text": normalized_text,
    }


def _format_normalized(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M")
