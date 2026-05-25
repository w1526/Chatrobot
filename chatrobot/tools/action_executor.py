"""Action execution planner.

This module only creates action plans and local log-friendly results. It never
sends real notifications to family members or care centers.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

try:
    from .reminder_tool import ReminderTool, looks_like_reminder_tool_request
except Exception:  # pragma: no cover - support legacy direct imports
    from reminder_tool import ReminderTool, looks_like_reminder_tool_request


logger = logging.getLogger("chatrobot.tools.action_executor")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

HIGH_RISK_ALERT_LOG_PATH = Path(
    os.getenv("HIGH_RISK_ALERT_LOG_PATH", "/app/logs/high_risk_alerts.log")
)

SEVERE_TEXT_HINTS = (
    "救命",
    "喘不过气",
    "呼吸困难",
    "胸口闷",
    "胸口闷起",
    "心慌得厉害",
    "晕倒",
    "摔倒",
    "快不行",
    "喊120",
)


def _intent(state: Mapping[str, Any]) -> str:
    return str(state.get("intent") or "chat").strip()


def _text(state: Mapping[str, Any]) -> str:
    return str(state.get("normalized_text") or state.get("user_text") or state.get("raw_user_text") or "")


class ActionExecutor:
    """Map LLM/intent/Units context to a stable action contract."""

    def __init__(self, reminder_tool: ReminderTool | None = None) -> None:
        self._reminder_tool = reminder_tool or ReminderTool()

    def execute(self, state: Mapping[str, Any]) -> Dict[str, Any]:
        text = _text(state)
        intent = _intent(state)
        slots = dict(state.get("slots") or {})
        risk_level = str(state.get("risk_level") or "low")
        units_alerts = list(state.get("units_alerts") or [])
        explicit_action = bool(state.get("should_execute_action") or state.get("is_action_request"))

        if self._is_high_risk(text, intent, risk_level, units_alerts):
            return self._high_risk_plan(state, text, risk_level, units_alerts)

        if intent in {"set_reminder", "reminder", "reminder_create"} or looks_like_reminder_tool_request(text):
            return self._reminder_tool.dispatch_text(
                {
                    "user_id": state.get("user_id") or state.get("session_id") or "default_user",
                    "session_id": state.get("session_id") or state.get("user_id") or "default_session",
                    "text": text,
                }
            )

        if explicit_action and intent in {
            "query_weather",
            "weather_query",
            "news_query",
            "content_request",
            "music_query",
            "music_request",
            "story_request",
            "relaxing_content",
        }:
            return {
                "ok": True,
                "action_type": "mcp_content_service",
                "intent": intent,
                "slots": slots,
                "severity": "normal",
                "result": "需要调用内容服务获取天气/新闻/音乐/故事或舒缓内容。",
                "side_effect": "none",
            }

        if intent in {"contact_family"}:
            return {
                "ok": True,
                "action_type": "notification_stub",
                "intent": intent,
                "slots": slots,
                "severity": "medium",
                "result": "已生成联系家属的本地占位动作；不会真实发送通知。",
                "side_effect": "local_log_only",
            }

        return {
            "ok": True,
            "action_type": "normal_action",
            "intent": intent,
            "slots": slots,
            "severity": "normal",
            "result": "普通对话动作，无外部副作用。",
            "side_effect": "none",
        }

    @staticmethod
    def _is_high_risk(text: str, intent: str, risk_level: str, units_alerts: list[Any]) -> bool:
        if intent in {"emergency", "emergency_detection"}:
            return True
        if risk_level.lower() in {"high", "critical", "emergency"}:
            return True
        if units_alerts:
            severe_alerts = [
                alert
                for alert in units_alerts
                if str((alert or {}).get("severity", "")).lower() in {"high", "critical"}
                or str(alert).lower().find("critical") >= 0
            ]
            if severe_alerts:
                return True
        return any(hint in text for hint in SEVERE_TEXT_HINTS)

    def _high_risk_plan(
        self,
        state: Mapping[str, Any],
        text: str,
        risk_level: str,
        units_alerts: list[Any],
    ) -> Dict[str, Any]:
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "session_id": state.get("session_id", ""),
            "user_id": state.get("user_id", state.get("session_id", "")),
            "risk_level": risk_level,
            "user_text": text,
            "units_alerts": units_alerts,
            "action": "notify_family_and_care_center_stub",
            "real_notification_sent": False,
        }
        self._write_local_alert(payload)
        return {
            "ok": True,
            "action_type": "high_risk_intervention",
            "severity": "high",
            "notify_family": True,
            "notify_care_center": True,
            "real_notification_sent": False,
            "result": "检测到高风险信号，已生成通知家属/护理中心的本地占位记录；未真实发送。",
            "alert_payload": payload,
            "side_effect": "local_log_only",
        }

    @staticmethod
    def _reminder_plan(slots: Mapping[str, Any]) -> Dict[str, Any]:
        time_value = str(slots.get("time") or "").strip()
        content = str(slots.get("reminder_content") or slots.get("task") or "").strip()
        if not time_value or not content:
            return {
                "ok": False,
                "action_type": "reminder",
                "severity": "normal",
                "result": "提醒动作缺少时间或内容，需要先追问澄清。",
                "missing": [k for k, v in {"time": time_value, "reminder_content": content}.items() if not v],
                "side_effect": "none",
            }
        return {
            "ok": True,
            "action_type": "reminder",
            "severity": "normal",
            "reminder": {"time": time_value, "content": content},
            "result": f"已创建提醒计划：{time_value} 提醒你{content}。",
            "side_effect": "memory_or_scheduler_stub",
        }

    @staticmethod
    def _write_local_alert(payload: Mapping[str, Any]) -> None:
        try:
            HIGH_RISK_ALERT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with HIGH_RISK_ALERT_LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
        except Exception as exc:  # pragma: no cover - log failure must not break chat flow
            logger.warning("high risk local alert write failed: %s", exc)
