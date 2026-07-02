"""Fixed intent contract for small-LLM intent classification and slots.

This module is intentionally self-contained: the prompt, schema, validation,
pending-clarification handling, and rule fallback all live here so graph routing
receives one stable JSON-shaped result.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

try:
    import requests
except Exception:  # pragma: no cover - optional runtime dependency
    requests = None  # type: ignore

try:
    from llm_module.provider_config import get_intent_provider_config
except Exception:  # pragma: no cover - optional runtime dependency
    get_intent_provider_config = None  # type: ignore

try:
    from memory.memory_extractor import MemoryExtractor
except Exception:  # pragma: no cover - optional runtime dependency
    MemoryExtractor = None  # type: ignore


FIXED_INTENTS: Tuple[str, ...] = (
    "greeting",
    "weather_query",
    "reminder_create",
    "health_emergency",
    "health_consult",
    "content_request",
    "self_disclosure",
    "preference_share",
    "health_state_share",
    "emotion_share",
    "memory_candidate",
    "memory_update",
    "memory_query",
    "cancel",
    "chat",
)

STRONG_ACTION_INTENTS = frozenset(
    {
        "weather_query",
        "reminder_create",
        "health_emergency",
        "health_consult",
        "content_request",
    }
)
SOFT_SEMANTIC_INTENTS = frozenset(
    {
        "greeting",
        "self_disclosure",
        "preference_share",
        "health_state_share",
        "emotion_share",
        "memory_candidate",
        "memory_update",
        "memory_query",
        "chat",
        "cancel",
    }
)

UTTERANCE_TYPES: Tuple[str, ...] = (
    "statement",
    "request",
    "answer",
    "cancel",
    "greeting",
    "unknown",
)

INTENT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "greeting": {
        "required_slots": (),
        "optional_slots": (),
        "slot_prompts": {},
        "aliases": ("hello", "hi"),
    },
    "weather_query": {
        "required_slots": ("city",),
        "optional_slots": ("date",),
        "slot_prompts": {
            "city": "你想查询哪个城市的天气？",
            "date": "你想查询哪一天的天气？",
        },
        "aliases": ("weather", "query_weather", "weather_lookup"),
    },
    "reminder_create": {
        "required_slots": ("reminder_content", "time"),
        "optional_slots": ("date",),
        "slot_prompts": {
            "reminder_content": "你希望我提醒你做什么事情？",
            "time": "你希望我什么时候提醒你？",
            "date": "你希望我哪一天提醒你？",
        },
        "aliases": ("reminder", "set_reminder", "remind"),
    },
    "health_emergency": {
        "required_slots": (),
        "optional_slots": ("symptom", "duration", "severity"),
        "slot_prompts": {},
        "aliases": ("emergency", "emergency_help", "emergency_detection", "urgent", "health_emergency"),
    },
    "health_consult": {
        "required_slots": ("symptom",),
        "optional_slots": ("duration", "severity"),
        "slot_prompts": {
            "symptom": "你现在主要哪里不舒服？",
            "duration": "这个情况持续多久了？",
            "severity": "症状严重到什么程度？",
        },
        "aliases": ("health", "health_query", "health_advice"),
    },
    "content_request": {
        "required_slots": ("content_type",),
        "optional_slots": ("mood", "topic", "style"),
        "slot_prompts": {
            "content_type": "你想听故事、新闻、音乐，还是其他内容？",
            "mood": "你想要什么感觉的内容，比如舒缓、欢快、安静？",
            "topic": "你想听哪一个主题？",
            "style": "你想要什么风格？",
        },
        "aliases": ("content", "content_service", "music_request", "music_query", "story_request", "news_query", "relaxing_content"),
    },
    "memory_update": {
        "required_slots": (),
        "optional_slots": ("memory_type", "content"),
        "slot_prompts": {},
        "aliases": ("memory_statement", "preference_statement"),
    },
    "self_disclosure": {
        "required_slots": (),
        "optional_slots": ("memory_type", "content"),
        "slot_prompts": {},
        "aliases": ("profile_statement", "self_statement"),
    },
    "preference_share": {
        "required_slots": (),
        "optional_slots": ("memory_type", "content"),
        "slot_prompts": {},
        "aliases": ("preference_statement", "preference", "preference_update"),
    },
    "health_state_share": {
        "required_slots": (),
        "optional_slots": ("symptom", "sleep_time", "wake_time", "sleep_duration", "recovery", "duration", "severity"),
        "slot_prompts": {},
        "aliases": ("health_status", "health_state", "sleep_state", "body_state"),
    },
    "emotion_share": {
        "required_slots": (),
        "optional_slots": ("content",),
        "slot_prompts": {},
        "aliases": ("emotion_statement", "mood_share"),
    },
    "memory_candidate": {
        "required_slots": (),
        "optional_slots": ("memory_type", "content"),
        "slot_prompts": {},
        "aliases": ("memory_statement", "memory_update"),
    },
    "memory_query": {
        "required_slots": ("query_type",),
        "optional_slots": ("target",),
        "slot_prompts": {
            "query_type": "你想问我记住了哪类信息？",
        },
        "aliases": ("memory_recall", "memory_search"),
    },
    "cancel": {
        "required_slots": (),
        "optional_slots": (),
        "slot_prompts": {},
        "aliases": ("cancel_task", "abort"),
    },
    "chat": {
        "required_slots": (),
        "optional_slots": (),
        "slot_prompts": {},
        "aliases": ("general_chat", "general", "unknown", "other"),
    },
}

INTENT_ALIAS_TO_CANONICAL: Dict[str, str] = {
    alias: intent
    for intent, schema in INTENT_SCHEMAS.items()
    for alias in schema.get("aliases", ())
}
INTENT_ALIAS_TO_CANONICAL.update({intent: intent for intent in FIXED_INTENTS})
INTENT_LABELS_ALLOWED = frozenset(FIXED_INTENTS)
INTENT_REQUIRED_SLOTS: Dict[str, Tuple[str, ...]] = {
    intent: tuple(schema.get("required_slots", ())) for intent, schema in INTENT_SCHEMAS.items()
}
INTENT_OPTIONAL_SLOTS: Dict[str, Tuple[str, ...]] = {
    intent: tuple(schema.get("optional_slots", ())) for intent, schema in INTENT_SCHEMAS.items()
}
INTENT_SLOT_PROMPTS: Dict[str, Dict[str, str]] = {
    intent: dict(schema.get("slot_prompts", {})) for intent, schema in INTENT_SCHEMAS.items()
}
STRUCTURED_SLOT_KEYS_ALLOWED = frozenset(
    key
    for schema in INTENT_SCHEMAS.values()
    for key in tuple(schema.get("required_slots", ())) + tuple(schema.get("optional_slots", ()))
)

SLOT_KEY_ALIASES: Dict[str, str] = {
    "location": "city",
    "place": "city",
    "task": "reminder_content",
    "date_time": "time",
    "datetime": "time",
    "content": "content",
    "preference_type": "memory_type",
}

_EMERGENCY_KEYWORDS = frozenset(
    {
        "救命",
        "危险",
        "胸口剧痛",
        "胸口很痛",
        "胸口痛得厉害",
        "喘不过气",
        "喘不上气",
        "呼吸困难",
        "失去意识",
        "胸口闷",
        "胸口闷起",
        "心脏很痛",
        "心脏痛",
        "心慌",
        "昏倒",
        "晕倒",
        "严重头晕站不稳",
        "跌倒",
        "摔倒",
        "喊120",
        "快不行",
    }
)

_CITY_NAMES = (
    "上海",
    "北京",
    "成都",
    "重庆",
    "广州",
    "深圳",
    "杭州",
    "南京",
    "武汉",
    "西安",
    "天津",
    "苏州",
    "绵阳",
    "德阳",
    "乐山",
    "宜宾",
)

_GREETINGS = ("你好", "您好", "早上好", "中午好", "下午好", "晚上好", "嗨", "在吗")
_CANCEL_MARKERS = ("算了", "不用了", "取消", "先不弄了", "不要了", "不需要了", "别弄了", "停止")
_ACTION_REQUEST_MARKERS = (
    "给我",
    "帮我",
    "麻烦",
    "请",
    "查",
    "查询",
    "查一下",
    "看看",
    "提醒",
    "叫我",
    "讲",
    "摆个",
    "放",
    "播放",
    "推荐",
    "来一首",
    "来点",
    "听一首",
    "听点",
)
_MEMORY_STATEMENT_MARKERS = (
    "我叫",
    "我是",
    "我住在",
    "我现在住在",
    "我喜欢",
    "我比较喜欢",
    "我平时喜欢",
    "我不喜欢",
    "我习惯",
    "我每天",
    "我一般",
    "我孙女",
    "我孙子",
    "我儿子",
    "我女儿",
    "我老伴",
    "我有高血压",
    "我有糖尿病",
    "我有冠心病",
)

_INTENT_PROVIDER = get_intent_provider_config() if get_intent_provider_config is not None else None
INTENT_LLM_PROVIDER = str(getattr(_INTENT_PROVIDER, "backend", "dashscope") or "dashscope")
INTENT_LLM_MODEL = str(
    getattr(
        _INTENT_PROVIDER,
        "model",
        os.getenv("INTENT_LLM_MODEL", "qwen3-30b-a3b").strip() or "qwen3-30b-a3b",
    )
)
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
).strip().rstrip("/")
try:
    INTENT_LLM_TIMEOUT = max(3, int(os.getenv("INTENT_LLM_TIMEOUT", "12")))
except ValueError:
    INTENT_LLM_TIMEOUT = 12
try:
    INTENT_LLM_MAX_TOKENS = max(128, min(2048, int(os.getenv("INTENT_LLM_MAX_TOKENS", "768"))))
except ValueError:
    INTENT_LLM_MAX_TOKENS = 768
try:
    INTENT_LLM_TEMPERATURE = float(os.getenv("INTENT_LLM_TEMPERATURE", "0"))
except ValueError:
    INTENT_LLM_TEMPERATURE = 0.0
try:
    INTENT_LLM_MIN_CONFIDENCE = float(os.getenv("INTENT_LLM_MIN_CONFIDENCE", "0.45"))
except ValueError:
    INTENT_LLM_MIN_CONFIDENCE = 0.45

INTENT_REMOTE_ENABLED = os.getenv("INTENT_REMOTE_ENABLED", os.getenv("INTENT_DASHSCOPE_ENABLED", "1")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
INTENT_DASHSCOPE_ENABLED = INTENT_REMOTE_ENABLED


class IntentName(str, Enum):
    GREETING = "greeting"
    WEATHER_QUERY = "weather_query"
    REMINDER_CREATE = "reminder_create"
    HEALTH_EMERGENCY = "health_emergency"
    HEALTH_CONSULT = "health_consult"
    CONTENT_REQUEST = "content_request"
    SELF_DISCLOSURE = "self_disclosure"
    PREFERENCE_SHARE = "preference_share"
    HEALTH_STATE_SHARE = "health_state_share"
    EMOTION_SHARE = "emotion_share"
    MEMORY_CANDIDATE = "memory_candidate"
    MEMORY_UPDATE = "memory_update"
    MEMORY_QUERY = "memory_query"
    CANCEL = "cancel"
    CHAT = "chat"


@dataclass
class IntentDetectionResult:
    intent: str
    confidence: float = 0.0
    utterance_type: str = "unknown"
    slots: Dict[str, Any] = field(default_factory=dict)
    missing_slots: List[str] = field(default_factory=list)
    requires_clarification: bool = False
    should_execute_action: bool = False
    should_write_memory: bool = False
    intent_strength: str = "soft"
    is_action_request: bool = False
    memory_candidate: bool = False
    risk_level: str = "none"
    route: str = "llm_decision"
    memory_candidates: List[Dict[str, Any]] = field(default_factory=list)
    normalized_text: str = ""
    raw_user_text: str = ""
    raw_output: str = ""
    prompt_summary: str = ""
    before_validation: Dict[str, Any] = field(default_factory=dict)
    after_validation: Dict[str, Any] = field(default_factory=dict)
    schema_validation: Dict[str, Any] = field(default_factory=dict)
    source: str = "rule_fallback"
    fallback_reason: str = ""
    clarification_question: str = ""
    reasoning_summary: str = ""

    @property
    def need_clarification(self) -> bool:
        return self.requires_clarification

    def __iter__(self) -> Iterator[Any]:
        yield self.intent
        yield self.slots

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(float(self.confidence), 4),
            "utterance_type": self.utterance_type,
            "slots": dict(self.slots),
            "missing_slots": list(self.missing_slots),
            "requires_clarification": bool(self.requires_clarification),
            "should_execute_action": bool(self.should_execute_action),
            "should_write_memory": bool(self.should_write_memory),
            "intent_strength": self.intent_strength,
            "is_action_request": bool(self.is_action_request),
            "memory_candidate": bool(self.memory_candidate),
            "risk_level": self.risk_level,
            "route": self.route,
            "memory_candidates": list(self.memory_candidates),
            "normalized_text": self.normalized_text,
        }


def canonicalize_intent(intent: Any) -> str:
    raw = str(intent.value if hasattr(intent, "value") else intent or "").strip().lower()
    if not raw:
        return "chat"
    return INTENT_ALIAS_TO_CANONICAL.get(raw, raw if raw in INTENT_LABELS_ALLOWED else "chat")


normalize_intent_name = canonicalize_intent


def _intent_schema(intent: str) -> Dict[str, Any]:
    return INTENT_SCHEMAS.get(canonicalize_intent(intent), INTENT_SCHEMAS["chat"])


def _canonical_slot_key(key: str) -> str:
    return SLOT_KEY_ALIASES.get(str(key or "").strip(), str(key or "").strip())


def _normalize_city_text(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"(天气|气温|温度|怎么样|如何|咋样)$", "", value)
    value = re.sub(r"(市|省|县|区|自治州|自治区|特别行政区)$", "", value)
    value = value.replace("上海市", "上海").replace("成都市", "成都")
    return value.strip(" ，。！？!?,.")


def _normalize_date_text(text: str) -> str:
    raw = str(text or "").strip()
    if any(k in raw for k in ("后天", "后儿", "大后天")):
        return "day_after_tomorrow"
    if any(k in raw for k in ("明天", "明儿", "明日")):
        return "tomorrow"
    if any(k in raw for k in ("今天", "今儿", "今日", "现在", "当前")):
        return "today"
    return raw.strip(" ，。！？!?,.")


def _date_label(date_value: str) -> str:
    return {
        "today": "今天",
        "tomorrow": "明天",
        "day_after_tomorrow": "后天",
    }.get(str(date_value or ""), str(date_value or ""))


def _normalize_symptom_text(text: str) -> str:
    raw = str(text or "").strip()
    replacements = [
        ("脑壳有点昏", "头晕"),
        ("脑壳昏", "头晕"),
        ("头昏", "头晕"),
        ("头有点晕", "头晕"),
        ("胸口闷起", "胸闷"),
        ("胸口闷气", "胸闷"),
        ("闷气", "胸闷"),
        ("喘不过气", "呼吸困难"),
        ("喘不上气", "呼吸困难"),
        ("胸口剧痛", "胸口剧痛"),
        ("胸口很痛", "胸口很痛"),
        ("心脏很痛", "心脏很痛"),
    ]
    for src, dst in replacements:
        raw = raw.replace(src, dst)
    for symptom in ("胸口剧痛", "胸口很痛", "心脏很痛", "头晕", "胸闷", "呼吸困难", "发烧", "咳嗽", "肚子疼", "腹痛", "血压高", "血压有点高"):
        if symptom in raw:
            return "血压高" if symptom == "血压有点高" else symptom
    return raw.strip(" ，。！？!?,.")


def _has_health_emergency_risk(text: str) -> bool:
    raw = str(text or "")
    return any(keyword in raw for keyword in _EMERGENCY_KEYWORDS)


def _looks_like_health_action_request(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    request_markers = (
        "怎么办",
        "咋办",
        "怎么缓解",
        "要不要去医院",
        "要不要看医生",
        "需要看医生",
        "帮我看看",
        "帮我判断",
        "给我建议",
        "有什么建议",
        "该吃什么药",
        "能不能吃药",
        "是不是生病",
        "咨询",
        "问诊",
        "检测",
    )
    return any(marker in raw for marker in request_markers)


def _looks_like_health_state_share(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    health_markers = (
        "睡",
        "熬夜",
        "补觉",
        "困",
        "累",
        "疲惫",
        "没精神",
        "脑壳昏",
        "脑壳有点昏",
        "头晕",
        "头有点晕",
        "头疼",
        "头痛",
        "不舒服",
        "难受",
        "没睡好",
        "睡得晚",
        "起得早",
        "作息",
        "白天有点困",
    )
    return any(marker in raw for marker in health_markers)


def _normalize_music_mood_text(text: str) -> str:
    raw = str(text or "").strip()
    if any(k in raw for k in ("舒缓", "轻松", "安静", "放松", "慢一点")):
        return "舒缓"
    if any(k in raw for k in ("欢快", "开心", "高兴", "热闹")):
        return "欢快"
    return ""


def _normalize_content_type_text(text: str) -> str:
    raw = str(text or "").strip()
    if _looks_like_action_meta_question(raw, "content_request"):
        return ""
    if any(k in raw for k in ("故事", "摆个", "摆故事")):
        return "story"
    if any(k in raw for k in ("新闻", "头条", "资讯")):
        return "news"
    if any(k in raw for k in ("音乐", "听歌", "歌曲", "放歌", "一首")):
        return "music"
    if any(k in raw for k in ("笑话", "段子")):
        return "joke"
    if any(k in raw for k in ("内容", "陪聊", "聊天", "陪我")):
        return "chat_content"
    return raw


def _clean_slot_value(intent: str, slot_key: str, value: Any) -> str:
    if value is None:
        return ""
    intent = canonicalize_intent(intent)
    key = _canonical_slot_key(slot_key)
    raw = str(value).strip()
    if not raw:
        return ""
    raw = re.sub(r"\s+", "", raw)
    if key == "city":
        return _normalize_city_text(raw)
    if key == "date":
        return _normalize_date_text(raw)
    if key == "symptom":
        return _normalize_symptom_text(raw)
    if key == "content_type":
        return _normalize_content_type_text(raw)
    if key in {"mood", "style"}:
        return _normalize_music_mood_text(raw)
    if key in {"reminder_content", "topic", "target", "duration", "severity", "memory_type", "content", "query_type", "time", "sleep_time", "wake_time", "sleep_duration", "recovery"}:
        return raw.strip(" ，。！？!?,.")
    return raw.strip(" ，。！？!?,.")


def _normalize_slots_for_intent(
    intent: str,
    slots: Optional[Mapping[str, Any]],
    *,
    keep_nulls: bool = False,
) -> Dict[str, Any]:
    intent = canonicalize_intent(intent)
    allowed = set(INTENT_REQUIRED_SLOTS.get(intent, ())) | set(INTENT_OPTIONAL_SLOTS.get(intent, ()))
    out: Dict[str, Any] = {}
    for raw_key, raw_value in dict(slots or {}).items():
        key = _canonical_slot_key(str(raw_key))
        if key not in allowed and key not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        if key not in allowed:
            continue
        if raw_value is None or raw_value == "":
            if keep_nulls:
                out[key] = raw_value
            continue
        value = _clean_slot_value(intent, key, raw_value)
        if value:
            out[key] = value[:500] if isinstance(value, str) else value
    return out


normalize_slots_for_intent = _normalize_slots_for_intent


def check_missing_slots(intent: str, slots: Mapping[str, Any]) -> List[str]:
    intent = canonicalize_intent(intent)
    normalized = _normalize_slots_for_intent(intent, slots)
    return [slot for slot in INTENT_REQUIRED_SLOTS.get(intent, ()) if not str(normalized.get(slot) or "").strip()]


def _determine_missing_slots(intent: str, slots: Dict[str, Any], user_text: str = "") -> List[str]:
    del user_text
    return check_missing_slots(intent, slots)


def _json_object_from_llm_text(content: str) -> Optional[dict]:
    raw = str(content or "").strip()
    if not raw:
        return None
    if "```" in raw:
        chunks = raw.split("```")
        for chunk in chunks:
            candidate = chunk.strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].lstrip()
            if candidate.startswith("{"):
                raw = candidate
                break
    lb = raw.find("{")
    rb = raw.rfind("}")
    if lb >= 0 and rb > lb:
        raw = raw[lb : rb + 1]
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_intent_slots_from_llm_text(content: str) -> Optional[tuple[str, Dict[str, Any]]]:
    obj = _json_object_from_llm_text(content)
    if not obj:
        return None
    result = validate_intent_payload("", obj, source="llm_parse_only", raw_output=content)
    return result.intent, result.slots


def _parse_slots_only_from_llm_text(content: str) -> Optional[Dict[str, Any]]:
    obj = _json_object_from_llm_text(content)
    if not obj or not isinstance(obj.get("slots"), dict):
        return None
    return {
        _canonical_slot_key(str(k)): v
        for k, v in dict(obj.get("slots") or {}).items()
        if _canonical_slot_key(str(k)) in STRUCTURED_SLOT_KEYS_ALLOWED and v not in (None, "")
    }


def _looks_like_cancel_text(text: str) -> bool:
    compact = re.sub(r"[\s，。！？!?,.]+", "", str(text or ""))
    return bool(compact) and any(marker in compact for marker in _CANCEL_MARKERS)


def _strip_leading_greeting_prefix(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    for greeting in sorted(_GREETINGS, key=len, reverse=True):
        if not raw.startswith(greeting):
            continue
        tail = raw[len(greeting) :]
        tail = re.sub(r"^[\s，。！？!?,.、~～呀啊哈嘛呢哦噢哇]+", "", tail).strip()
        if tail and tail != raw:
            return tail
    return ""


def _semantic_text_after_greeting(text: str) -> str:
    return _strip_leading_greeting_prefix(text) or str(text or "").strip()


def _looks_like_greeting_text(text: str) -> bool:
    raw = str(text or "").strip()
    compact = re.sub(r"[\s，。！？!?,.]+", "", raw)
    if not compact:
        return False
    if compact in _GREETINGS:
        return True
    for greeting in _GREETINGS:
        if not raw.startswith(greeting):
            continue
        tail = _strip_leading_greeting_prefix(raw)
        if not tail:
            return True
    return False


def _looks_like_greeting_or_ack(text: str) -> bool:
    compact = re.sub(r"[\s，。！？!?,.]+", "", str(text or ""))
    return compact in {"你好", "您好", "嗨", "在吗", "谢谢", "好的", "好", "嗯", "哦"}


def _looks_like_question_text(text: str) -> bool:
    raw = str(text or "").strip()
    return bool(raw) and ("?" in raw or "？" in raw or bool(re.search(r"(什么|哪里|哪儿|哪|怎么|如何|多少|几|为什么|咋|吗|呢|记得)", raw)))


def _looks_like_action_meta_question(text: str, intent: str = "") -> bool:
    raw = str(text or "").strip()
    if not raw or not _looks_like_question_text(raw):
        return False
    if not re.search(r"(你|机器人|系统).{0,16}(刚才)?(说|讲|问|提到|让我|叫我|要|指|指的)", raw):
        return False
    domain_markers = {
        "weather_query": ("天气", "气温", "温度", "下雨", "下雪", "冷不冷", "热不热"),
        "reminder_create": ("提醒", "闹钟", "叫我", "待办", "备忘"),
        "content_request": ("故事", "新闻", "音乐", "歌曲", "内容", "笑话", "听", "放"),
        "health_consult": ("哪里不舒服", "不舒服", "症状", "头晕", "头痛", "胸闷", "发烧", "咳嗽"),
        "health_state_share": ("哪里不舒服", "不舒服", "症状", "头晕", "头痛", "胸闷", "发烧", "咳嗽"),
    }
    resolved = canonicalize_intent(intent)
    markers = domain_markers.get(resolved)
    if markers:
        return any(marker in raw for marker in markers)
    return any(marker in raw for values in domain_markers.values() for marker in values)


def _looks_like_weather_meta_question(text: str) -> bool:
    raw = str(text or "").strip()
    return bool(
        _looks_like_action_meta_question(raw, "weather_query")
        or (
            "天气" in raw
            and (
                re.search(r"(你|机器人|系统).{0,12}(说|讲|问|指|指的).{0,12}(哪|哪里|哪儿|哪个地方).{0,8}天气", raw)
                or re.search(r"(哪|哪里|哪儿|哪个地方).{0,8}天气.{0,12}(你|机器人|系统).{0,12}(说|讲|问|指|指的)", raw)
            )
        )
    )


def _looks_like_action_request_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return False
    if any(marker in raw for marker in _ACTION_REQUEST_MARKERS):
        return True
    return bool(
        re.search(r"(天气|下雨|提醒|闹钟|故事|笑话|新闻|音乐|歌曲|内容|放一首|讲个|摆个)", raw)
        and not _looks_like_statement_text(raw)
    )


def _looks_like_statement_text(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw or _looks_like_question_text(raw):
        return False
    if any(marker in raw for marker in _MEMORY_STATEMENT_MARKERS):
        return True
    if re.search(r"^我(?:现在|比较|平时|每天|一般|有|喜欢|不喜欢|叫|是|住在)", raw):
        return True
    return False


def _strip_common_task_prefix(text: str) -> str:
    raw = str(text or "").strip()
    raw = re.sub(r"^[，。！？!?,.\s]+", "", raw)
    patterns = [
        r"^(?:我希望你|请你|麻烦你|帮我|给我)?(?:设置一个)?(?:记得提醒我|提醒哈我|提醒我|叫我|提醒|闹钟)",
        r"^(?:我想|我要|帮我)?(?:设个|设置)?(?:提醒|闹钟|待办)",
    ]
    for pattern in patterns:
        raw = re.sub(pattern, "", raw).strip()
    return raw.strip(" ，。！？!?,.")


def _extract_time_from_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if re.search(r"(过|后)?十分钟", raw):
        return "十分钟后"
    if any(k in raw for k in ("早上", "上午")):
        return "morning"
    if "中午" in raw:
        return "noon"
    if "下午" in raw:
        return "afternoon"
    m = re.search(r"(晚上|晚间)?([一二三四五六七八九十\d]{1,3})点(?:半|[一二三四五六七八九十\d]{1,3}分?)?", raw)
    if m:
        return m.group(0)
    m = re.search(r"(\d{1,2})[:：](\d{1,2})", raw)
    if m:
        return f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"
    return ""


def _extract_reminder_content_from_text(text: str) -> str:
    raw = _semantic_text_after_greeting(text)
    if not raw:
        return ""
    body = _strip_common_task_prefix(raw)
    body = re.sub(r"(过)?十分钟(后)?", "", body)
    body = re.sub(r"(今儿|今天|明儿|明天|后儿|后天)?(早上|上午|中午|下午|晚上)?", "", body, count=1)
    body = re.sub(r"(?:[一二三四五六七八九十\d]{1,3}点(?:半|[一二三四五六七八九十\d]{1,3}分?)?)", "", body)
    body = body.replace("我", "").strip(" ，。！？!?,.")
    for filler in ("一下", "哈", "噻", "嘛", "哇", "哦", "噢"):
        body = body.replace(filler, "")
    return body.strip(" ，。！？!?,.")[:80]


def _invalid_reminder_content_candidate(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return True
    if _looks_like_action_meta_question(raw, "reminder_create"):
        return True
    if any(k in raw for k in ("什么事情", "做什么", "什么时候", "啥时候", "几点", "怎么提醒", "为什么提醒")):
        return True
    if any(k in raw for k in ("你刚才", "你说", "你问", "机器人", "系统")):
        return True
    return False


def _extract_city_from_text(text: str) -> str:
    raw = _semantic_text_after_greeting(text)
    if not raw:
        return ""
    compact = re.sub(r"[\s，。！？!?,.]+", "", raw)

    def invalid_city_candidate(value: str) -> bool:
        city = str(value or "").strip()
        if not city:
            return True
        if city in {"今天", "明天", "后天", "现在", "当前", "本地", "当地", "这里", "这边"}:
            return True
        if any(k in city for k in ("哪", "哪里", "哪儿", "哪个", "什么", "谁", "你", "我", "跟", "说", "讲", "问")):
            return True
        if any(k in city for k in ("天气", "气温", "温度", "下雨", "下雪", "会不会", "冷不冷", "热不热", "怎么样", "如何", "咋样")):
            return True
        return False

    for city in _CITY_NAMES:
        if city in raw:
            return city
    if compact and len(compact) <= 8 and re.fullmatch(r"[A-Za-z\u4e00-\u9fff]{2,8}", compact):
        if invalid_city_candidate(compact) or any(k in compact for k in ("喜欢", "住在")):
            return ""
        return _normalize_city_text(compact)
    patterns = [
        r"(?:查一下|看看|查询)?(?:今天|明天|后天)?\s*([A-Za-z\u4e00-\u9fff]{2,12}?)(?:市|县|区)?(?:的)?(?:天气|气温|温度|空气质量|下雨|下雪|冷不冷|热不热|咋样|如何)",
        r"([A-Za-z\u4e00-\u9fff]{2,12}?)(?:市|县|区)?(?:的)?(?:天气|气温|温度)",
    ]
    for pattern in patterns:
        m = re.search(pattern, raw)
        if not m:
            continue
        city = _normalize_city_text(m.group(1))
        if city and len(city) >= 2 and not invalid_city_candidate(city):
            return city
    return ""


def extract_location(text: str) -> str:
    return _extract_city_from_text(text)


def extract_date(text: str) -> str:
    return _normalize_date_text(text)


def extract_time(text: str) -> str:
    return _extract_time_from_text(text)


def is_today_like(text: str) -> bool:
    return _normalize_date_text(text) in {"", "today"} or any(k in str(text or "") for k in ("今天", "今儿", "现在"))


def _extract_topic_from_text(text: str) -> str:
    raw = str(text or "").strip()
    m = re.search(r"([\u4e00-\u9fffA-Za-z0-9]{2,20})(?:新闻|头条|热点|资讯)", raw)
    if m:
        topic = re.sub(r"^(今天|最近|当前|看看|查一下)", "", m.group(1)).strip()
        return topic
    m = re.search(r"(?:关于|有关)([\u4e00-\u9fffA-Za-z0-9]{2,20})", raw)
    return m.group(1).strip() if m else ""


def _extract_symptom_from_text(text: str) -> str:
    raw = _semantic_text_after_greeting(text)
    if not raw:
        return ""
    if _looks_like_action_meta_question(raw, "health_consult"):
        return ""
    hints = ("胸口剧痛", "胸口很痛", "心脏很痛", "脑壳有点昏", "脑壳昏", "头昏", "头晕", "头有点晕", "头疼", "头痛", "发烧", "发热", "咳嗽", "胸闷", "胸口闷", "胸口闷起", "闷气", "气短", "喘不过气", "喘不上气", "呼吸困难", "血压", "血糖", "心率", "肚子疼", "腹痛", "不舒服", "难受")
    if any(h in raw for h in hints):
        return _normalize_symptom_text(raw[:80])
    return ""


def _extract_health_state_slots(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    slots: Dict[str, Any] = {}
    if not raw:
        return slots
    symptom = _extract_symptom_from_text(raw)
    if symptom:
        slots["symptom"] = symptom
    m_sleep = re.search(r"(?:昨晚|昨天|昨儿|昨夜|昨天晚上|昨天凌晨|凌晨)?(?:熬夜)?(?:熬到|到)?([一二三四五六七八九十\d]{1,2})点(?:才)?睡", raw)
    if m_sleep:
        slots["sleep_time"] = f"昨天凌晨{m_sleep.group(1)}点" if "昨" in raw or "熬夜" in raw else f"{m_sleep.group(1)}点"
    m_wake = re.search(r"(?:今早上|今早|今天早上|早上|上午)([一二三四五六七八九十\d]{1,2})点(?:就)?起", raw)
    if m_wake:
        slots["wake_time"] = f"今天早上{m_wake.group(1)}点"
    if m_sleep and m_wake:
        try:
            sleep_hour = int(m_sleep.group(1))
            wake_hour = int(m_wake.group(1))
            if sleep_hour <= 12 and wake_hour <= 12:
                duration = wake_hour + (24 - sleep_hour) if sleep_hour > wake_hour else wake_hour - sleep_hour
                if 0 < duration <= 16:
                    slots["sleep_duration"] = f"约{duration}小时"
        except Exception:
            pass
    if any(k in raw for k in ("没怎么补觉", "没有补觉", "没补觉")):
        slots["recovery"] = "没有补觉"
    elif "补觉" in raw:
        slots["recovery"] = "提到补觉"
    return slots


def _extract_severity_from_text(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if any(k in raw for k in ("特别严重", "很严重", "严重得", "严重", "危重", "加重")):
        return "严重"
    if any(k in raw for k in ("轻微", "稍微", "一点", "有点")):
        return "轻微"
    if any(k in raw for k in ("较重", "偏重", "挺重")):
        return "较重"
    return ""


def _extract_memory_candidates_from_text(text: str) -> List[Dict[str, Any]]:
    raw = _semantic_text_after_greeting(text)
    if not raw:
        return []
    if _looks_like_question_text(raw) or raw.startswith(("根据我记住的信息", "我记得你", "你喜欢", "你不喜欢")):
        return []
    candidates: List[Dict[str, Any]] = []

    def add(memory_type: str, content: str, importance: float = 0.8) -> None:
        clean = content.strip(" ，。！？!?,.")
        if clean and not any(item.get("content") == clean for item in candidates):
            candidates.append({"memory_type": memory_type, "content": clean, "importance": importance})

    m = re.search(r"我叫([^，。！？!?,\s]{1,12})", raw)
    if m:
        add("profile", f"用户姓名是{m.group(1)}")
    m = re.search(r"我是([^，。！？!?,\s]{1,12})", raw)
    if m and not _is_helper_self_intro(raw):
        add("profile", f"用户姓名是{m.group(1)}")
    m = re.search(r"我(?:现在)?住在([^，。！？!?,\s]{2,20})", raw)
    if m:
        add("profile", f"用户现在住在{_normalize_city_text(m.group(1))}")
    m = re.search(r"我(?:比较|平时|很|挺|最)?喜欢([^，。！？!?,]{1,40})", raw)
    if m and not _looks_like_action_request_text(raw):
        add("preference", f"用户喜欢{m.group(1).strip()}")
    m = re.search(r"我不喜欢([^，。！？!?,]{1,40})", raw)
    if m:
        add("preference", f"用户不喜欢{m.group(1).strip()}", 0.75)
    m = re.search(r"我(孙女|孙子|儿子|女儿|老伴|妻子|丈夫)叫([^，。！？!?,\s]{1,12})", raw)
    if m:
        add("family", f"用户的{m.group(1)}叫{m.group(2)}")
    if re.search(r"我有(高血压|糖尿病|冠心病|慢性病|哮喘)", raw):
        disease = re.search(r"我有(高血压|糖尿病|冠心病|慢性病|哮喘)", raw)
        if disease:
            add("health", f"用户有{disease.group(1)}", 0.9)
    if re.search(r"我每天[^，。！？!?,]{1,40}", raw):
        add("routine", f"用户{raw.lstrip('我')}", 0.75)

    if candidates:
        return candidates

    if MemoryExtractor is not None:
        try:
            extractor = MemoryExtractor()
            for item in extractor.extract(raw, "") or []:
                if isinstance(item, dict) and str(item.get("content") or "").strip():
                    candidates.append(
                        {
                            "memory_type": str(item.get("memory_type") or "profile"),
                            "content": str(item.get("content") or "").strip(),
                            "importance": float(item.get("importance", 0.7) or 0.7),
                        }
                    )
        except Exception:
            return []
    return candidates


def _extract_memory_query_slots(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    query_type = "unknown"
    target = ""
    if any(k in raw for k in ("叫什么名字", "我叫什么", "我的名字")):
        query_type = "name"
    elif any(k in raw for k in ("住在哪里", "住哪", "地址", "住址")):
        query_type = "address"
    elif any(k in raw for k in ("喜欢什么", "偏好", "爱好", "喜欢的", "平时喜欢干嘛")):
        query_type = "preference"
    elif any(k in raw for k in ("孙女", "孙子", "儿子", "女儿", "老伴", "家人")):
        query_type = "family"
        target = "family"
    elif any(k in raw for k in ("高血压", "糖尿病", "健康", "病")):
        query_type = "health"
    elif any(k in raw for k in ("每天", "习惯", "几点", "日常")):
        query_type = "routine"
    slots: Dict[str, Any] = {"query_type": query_type}
    if target:
        slots["target"] = target
    return slots


def _extract_local_slots_for_intent(
    user_text: str,
    intent: str,
    missing_slots: Optional[List[str]] = None,
) -> Dict[str, Any]:
    intent = canonicalize_intent(intent)
    if missing_slots is None:
        wanted = set(INTENT_REQUIRED_SLOTS.get(intent, ())) | set(INTENT_OPTIONAL_SLOTS.get(intent, ()))
    else:
        wanted = set(missing_slots)
    raw = _semantic_text_after_greeting(user_text)
    slots: Dict[str, Any] = {}
    if not raw:
        return slots

    if intent == "weather_query":
        if "city" in wanted or not wanted:
            city = _extract_city_from_text(raw)
            if city:
                slots["city"] = city
        if "date" in wanted or not wanted:
            date = _normalize_date_text(raw)
            if date in {"today", "tomorrow", "day_after_tomorrow"}:
                slots["date"] = date
    elif intent == "reminder_create":
        if "reminder_content" in wanted or not wanted:
            content = _extract_reminder_content_from_text(raw)
            if content and not _invalid_reminder_content_candidate(content) and not _looks_like_action_meta_question(raw, intent):
                slots["reminder_content"] = content
        if "date" in wanted or not wanted:
            date = _normalize_date_text(raw)
            if date in {"today", "tomorrow", "day_after_tomorrow"}:
                slots["date"] = date
        if "time" in wanted or not wanted:
            time_value = _extract_time_from_text(raw)
            if time_value:
                slots["time"] = time_value
    elif intent in {"health_consult", "health_emergency"}:
        if "symptom" in wanted or not wanted:
            symptom = _extract_symptom_from_text(raw)
            if symptom:
                slots["symptom"] = symptom
        if "duration" in wanted and any(k in raw for k in ("一天", "两天", "几天", "一周", "很久")):
            slots["duration"] = raw[:30]
        if "severity" in wanted or not wanted:
            severity = _extract_severity_from_text(raw)
            if severity:
                slots["severity"] = severity
    elif intent == "health_state_share":
        slots.update({k: v for k, v in _extract_health_state_slots(raw).items() if k in wanted or not wanted})
    elif intent == "content_request":
        if "content_type" in wanted or not wanted:
            ctype = _normalize_content_type_text(raw)
            if ctype in {"story", "news", "music", "joke", "chat_content"}:
                slots["content_type"] = ctype
            elif any(k in raw for k in ("舒缓", "放松", "安静")) and any(k in raw for k in ("放一段", "放点", "内容", "听")):
                slots["content_type"] = "music"
        if "mood" in wanted or not wanted:
            mood = _normalize_music_mood_text(raw)
            if mood:
                slots["mood"] = mood
        if "topic" in wanted or not wanted:
            topic = _extract_topic_from_text(raw)
            if topic:
                slots["topic"] = topic
    elif intent in {"memory_update", "self_disclosure", "preference_share", "memory_candidate"}:
        candidates = _extract_memory_candidates_from_text(raw)
        if candidates:
            slots["memory_type"] = candidates[0]["memory_type"]
            slots["content"] = candidates[0]["content"]
    elif intent == "emotion_share":
        slots["content"] = raw[:120]
    elif intent == "memory_query":
        slots.update(_extract_memory_query_slots(raw))
    return _normalize_slots_for_intent(intent, slots)


def _slot_value_grounded_in_text(user_text: str, slot_key: str, value: Any) -> bool:
    raw = str(user_text or "").strip()
    val = str(value or "").strip()
    if not val:
        return False
    if val in raw:
        return True
    key = _canonical_slot_key(slot_key)
    if key == "city":
        return val in _CITY_NAMES or bool(raw and len(raw) <= 8 and re.fullmatch(r"[A-Za-z\u4e00-\u9fff]{2,8}", raw))
    if key == "date":
        return val in {"today", "tomorrow", "day_after_tomorrow"} and any(k in raw for k in ("今天", "今儿", "明天", "明儿", "后天", "后儿"))
    if key == "time":
        return val in {"morning", "noon", "afternoon", "十分钟后"} or val in raw
    if key == "symptom":
        return any(k in raw for k in ("胸口剧痛", "胸口很痛", "心脏很痛", "脑壳有点昏", "脑壳昏", "头昏", "头晕", "头有点晕", "胸口闷", "闷气", "喘不过气", "喘不上气", "呼吸困难", "肚子疼", "血压", "咳嗽", "发烧", "不舒服", "难受"))
    if key in {"sleep_time", "wake_time", "sleep_duration", "recovery"}:
        return True
    if key == "content_type":
        return val in {"story", "news", "music", "joke", "chat_content"}
    if key in {"mood", "style"}:
        return any(k in raw for k in ("舒缓", "欢快", "安静", "开心", "放松", "轻松"))
    if key in {"memory_type", "query_type"}:
        return True
    if key == "content":
        return True
    if key == "reminder_content":
        return len(val) <= 20 and val in raw and not _invalid_reminder_content_candidate(val)
    return len(val) <= 80


def _filter_slots_grounded_in_user_text(*args: Any) -> Dict[str, Any]:
    if len(args) == 3:
        user_text, intent, slots = args
    elif len(args) == 2:
        slots, user_text = args
        intent = ""
    else:
        return {}
    intent = canonicalize_intent(intent)
    normalized = _normalize_slots_for_intent(intent, slots or {}) if intent else dict(slots or {})
    if not intent:
        return {k: v for k, v in normalized.items() if v not in (None, "")}
    allowed = set(INTENT_REQUIRED_SLOTS.get(intent, ())) | set(INTENT_OPTIONAL_SLOTS.get(intent, ()))
    out: Dict[str, Any] = {}
    for key, value in normalized.items():
        if key in allowed and _slot_value_grounded_in_text(str(user_text or ""), key, value):
            out[key] = value
    return out


def _is_helper_self_intro(text: str) -> bool:
    raw = str(text or "")
    return any(k in raw for k in ("你是谁", "你能做什么", "介绍一下你自己"))


def _rule_intent_no_pending(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return "chat"
    semantic = _semantic_text_after_greeting(raw)
    if _has_health_emergency_risk(semantic):
        return "health_emergency"
    if _looks_like_action_meta_question(semantic):
        return "chat"
    if _looks_like_cancel_text(semantic):
        return "cancel"
    if any(k in semantic for k in ("你知道我", "你还记得我", "我叫什么", "我孙女叫什么", "记得我", "我之前说过", "我喜欢什么", "我的爱好", "平时喜欢干嘛")):
        return "memory_query"
    memory_candidates = _extract_memory_candidates_from_text(semantic)
    if memory_candidates:
        first_type = str(memory_candidates[0].get("memory_type") or "")
        if first_type == "preference":
            return "preference_share"
        if first_type in {"profile", "family", "routine", "health"}:
            return "self_disclosure"
        return "memory_candidate"
    if semantic == raw and _looks_like_greeting_text(raw):
        return "greeting"
    if any(k in semantic for k in ("天气", "气温", "温度", "下雨", "下雪", "空气质量", "冷不冷", "热不热", "多少度")):
        return "weather_query"
    if any(k in semantic for k in ("提醒", "闹钟", "叫我", "待办", "备忘")):
        return "reminder_create"
    if _looks_like_health_state_share(semantic):
        return "health_consult" if _looks_like_health_action_request(semantic) else "health_state_share"
    if _looks_like_action_request_text(semantic) and any(k in semantic for k in ("故事", "摆个", "新闻", "音乐", "听歌", "歌曲", "内容", "笑话", "段子", "陪聊", "适合今天听")):
        return "content_request"
    if _looks_like_statement_text(semantic):
        return "memory_candidate"
    return "chat"


def _apply_intent_keyword_rescue(*args: Any) -> Any:
    if len(args) >= 3:
        user_text, intent, slots = args[:3]
        intent = canonicalize_intent(intent)
        if intent == "chat":
            intent = _rule_intent_no_pending(str(user_text or ""))
        normalized = _normalize_slots_for_intent(intent, slots or {})
        for key, value in _extract_local_slots_for_intent(str(user_text or ""), intent).items():
            normalized.setdefault(key, value)
        return intent, normalized
    intent = canonicalize_intent(args[0] if args else "")
    text = str(args[1] if len(args) > 1 else "")
    return intent if intent != "chat" else _rule_intent_no_pending(text)


def _infer_utterance_type(text: str, intent: str, pending_state: Optional[Mapping[str, Any]] = None) -> str:
    raw = str(text or "").strip()
    intent = canonicalize_intent(intent)
    pending = _normalize_pending_state(pending_state)
    if _looks_like_cancel_text(raw) or intent == "cancel":
        return "cancel"
    if _looks_like_statement_text(raw) and intent not in {"health_consult", "health_state_share", "health_emergency", "self_disclosure", "preference_share", "memory_candidate", "memory_update"}:
        return "statement"
    if _looks_like_greeting_text(raw) or intent == "greeting":
        return "greeting"
    if pending and pending.get("active", True):
        base = _rule_intent_no_pending(raw)
        if base == "chat" and _extract_local_slots_for_intent(raw, str(pending.get("intent") or ""), list(pending.get("missing_slots") or [])):
            return "answer"
    if intent in {"health_state_share", "self_disclosure", "preference_share", "memory_candidate", "memory_update"}:
        return "statement"
    if intent == "health_consult" and not _looks_like_action_request_text(raw) and not _looks_like_health_action_request(raw):
        return "statement"
    if intent in {"weather_query", "reminder_create", "content_request", "memory_query", "health_emergency"} or (
        intent == "health_consult" and _looks_like_health_action_request(raw)
    ) or _looks_like_action_request_text(raw):
        return "request"
    return "unknown"


def _should_execute_action(intent: str, utterance_type: str) -> bool:
    intent = canonicalize_intent(intent)
    if intent == "health_emergency":
        return True
    if intent == "health_consult":
        return utterance_type in {"request", "answer"}
    if intent in {"weather_query", "reminder_create", "content_request"}:
        return utterance_type in {"request", "answer"}
    return False


def _is_long_term_health_statement(text: str) -> bool:
    return bool(re.search(r"我有(高血压|糖尿病|冠心病|慢性病|哮喘)", str(text or "")))


def _should_write_memory(intent: str, text: str, memory_candidates: List[Dict[str, Any]]) -> bool:
    intent = canonicalize_intent(intent)
    if intent in {"memory_update", "self_disclosure", "preference_share", "memory_candidate"}:
        return True
    if intent == "health_state_share":
        return True
    if intent == "health_consult" and (_is_long_term_health_statement(text) or any(c.get("memory_type") == "health" for c in memory_candidates)):
        return True
    return False


def _normalized_text_for_result(text: str, intent: str, utterance_type: str, slots: Mapping[str, Any]) -> str:
    raw = str(text or "").strip()
    intent = canonicalize_intent(intent)
    if intent == "cancel":
        return "取消当前任务"
    if intent == "weather_query":
        city = str(slots.get("city") or "").strip()
        date = _date_label(str(slots.get("date") or ""))
        if city and date:
            return f"查询{city}{date}的天气"
        if city:
            return f"查询{city}天气"
        if date:
            return f"查询{date}的天气"
        return "查询天气"
    if intent == "reminder_create":
        content = str(slots.get("reminder_content") or "提醒事项")
        date = _date_label(str(slots.get("date") or ""))
        time_value = str(slots.get("time") or "")
        when = (date + time_value).strip()
        return f"{when}提醒我{content}".strip()
    if intent == "health_consult":
        symptom = str(slots.get("symptom") or "")
        return f"我有点{symptom}" if symptom else raw
    if intent == "health_emergency":
        symptom = str(slots.get("symptom") or raw)
        return symptom or "健康高风险求助"
    if intent == "health_state_share":
        return raw
    if intent == "content_request":
        ctype = str(slots.get("content_type") or "")
        mood = str(slots.get("mood") or "")
        if ctype == "music":
            return f"播放一首{mood}的音乐" if mood else "播放音乐"
        if ctype == "story":
            return "讲一个故事"
        if ctype == "joke":
            return "讲个笑话"
        if ctype == "news":
            return "查询新闻内容"
        return raw or "请求内容服务"
    if intent == "memory_query":
        qtype = str(slots.get("query_type") or "unknown")
        labels = {
            "name": "查询用户姓名记忆",
            "address": "查询用户住址记忆",
            "preference": "查询用户偏好记忆",
            "family": "查询用户家庭记忆",
            "health": "查询用户健康记忆",
            "routine": "查询用户日常习惯记忆",
        }
        return labels.get(qtype, "查询用户记忆")
    if intent in {"self_disclosure", "preference_share", "memory_candidate", "memory_update", "emotion_share"}:
        return raw
    return raw


def _normalize_pending_state(pending: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(pending, Mapping):
        return {}
    filled = pending.get("filled_slots") or pending.get("slots") or {}
    return {
        "active": bool(pending.get("active", True)),
        "intent": canonicalize_intent(pending.get("intent")),
        "missing_slots": [str(slot) for slot in (pending.get("missing_slots") or []) if str(slot or "").strip()],
        "filled_slots": _normalize_slots_for_intent(canonicalize_intent(pending.get("intent")), filled if isinstance(filled, Mapping) else {}),
        "question": str(pending.get("question") or ""),
        "created_at": str(pending.get("created_at") or ""),
        "turn_id": int(pending.get("turn_id") or 0),
        "ttl_turns": max(1, int(pending.get("ttl_turns") or 2)),
    }


def _build_clarification_question(intent: str, missing_slots: List[str]) -> str:
    intent = canonicalize_intent(intent)
    for slot in missing_slots:
        prompt = INTENT_SLOT_PROMPTS.get(intent, {}).get(slot)
        if prompt:
            return prompt
    return "我还需要补充一点信息，方便更准确地帮你。"


def _build_pending_clarification_state(
    intent: str,
    slots: Dict[str, Any],
    missing_slots: List[str],
    question: str,
    turn_id: int,
    ttl_turns: int = 2,
) -> Dict[str, Any]:
    return {
        "active": True,
        "intent": canonicalize_intent(intent),
        "missing_slots": list(missing_slots),
        "filled_slots": dict(slots),
        "question": question,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "turn_id": int(turn_id),
        "ttl_turns": int(ttl_turns),
    }


def _normalize_dialog_context(dialog_context: Optional[Iterable[Any]], limit: int = 6) -> List[str]:
    if not dialog_context:
        return []
    rows: List[str] = []
    for item in dialog_context:
        text = str(item or "").strip()
        if text:
            rows.append(text[:300])
    return rows[-max(1, int(limit)) :]


def _dialog_context_text(dialog_context: Optional[Iterable[Any]]) -> str:
    return "\n".join(_normalize_dialog_context(dialog_context))


def _looks_like_contextual_followup(text: str) -> bool:
    raw = str(text or "").strip()
    compact = re.sub(r"[\s，。！？!?,.]+", "", raw)
    if not compact or len(compact) > 16:
        return False
    if any(k in compact for k in ("那", "呢", "这个", "那个", "刚才", "刚刚", "明天", "后天", "今天", "现在")):
        return True
    if _extract_city_from_text(raw):
        return True
    return False


def _classify_with_dialog_context(text: str, pending_state: Optional[Mapping[str, Any]], dialog_context: Optional[Iterable[Any]]) -> Optional[IntentDetectionResult]:
    raw = str(text or "").strip()
    context_text = _dialog_context_text(dialog_context)
    if not raw or not context_text or not _looks_like_contextual_followup(raw):
        return None
    if any(k in context_text for k in ("天气", "气温", "温度", "下雨", "下雪", "空气质量", "冷不冷", "热不热", "多少度")):
        city_in_current = any(city_name in raw for city_name in _CITY_NAMES)
        city = (_extract_city_from_text(raw) if city_in_current else "") or _extract_city_from_text(context_text)
        date = _normalize_date_text(raw)
        slots: Dict[str, Any] = {}
        if city:
            slots["city"] = city
        if date and date != raw.strip(" ，。！？!?,."):
            slots["date"] = date
        payload = {
            "intent": "weather_query",
            "confidence": 0.82,
            "utterance_type": "request",
            "slots": slots,
            "normalized_text": f"查询{city or ''}{_date_label(str(slots.get('date') or ''))}天气".strip(),
        }
        result = validate_intent_payload(
            raw,
            payload,
            pending_state=pending_state,
            source="context_rule_fallback",
            prompt_summary=build_prompt_summary(pending_state, dialog_context),
        )
        result.schema_validation["used_dialog_context"] = True
        result.reasoning_summary = "规则兜底：根据短期对话上下文识别承接式意图"
        return result
    return None


def build_prompt_summary(
    pending_state: Optional[Mapping[str, Any]] = None,
    dialog_context: Optional[Iterable[Any]] = None,
) -> str:
    pending = _normalize_pending_state(pending_state)
    context_count = len(_normalize_dialog_context(dialog_context))
    suffix = f" + dialog_context({context_count})" if context_count else ""
    if pending:
        return (
            "固定意图枚举 + schema + pending 状态"
            f"（intent={pending.get('intent')}, missing={pending.get('missing_slots')}）{suffix}"
        )
    return f"固定意图枚举 + schema + pending 状态{suffix}"


def build_intent_system_prompt(
    pending_state: Optional[Mapping[str, Any]] = None,
    dialog_context: Optional[Iterable[Any]] = None,
) -> str:
    pending = _normalize_pending_state(pending_state)
    pending_json = json.dumps(pending, ensure_ascii=False, indent=2) if pending else "{}"
    context_json = json.dumps(_normalize_dialog_context(dialog_context), ensure_ascii=False, indent=2)
    return f"""你是聊天机器人中的小规模 LLM 语义解析器，负责意图分类、槽位提取、statement/request 边界判断。

最高优先级约束：
1. 只能输出严格 JSON 对象，不要输出解释、Markdown、代码块或多余文字。
2. intent 只能从固定 intent 集合中选择一个，禁止自由生成新的 intent 名称。
3. 如果不确定，必须输出 chat。
4. 必须根据句式区分 statement 和 request，不能只看关键词。
5. slots 只能使用对应 intent schema 中声明的键；没有把握的槽位不要编造。

固定 intent 集合，只能选择一个：
[
  "greeting",
  "weather_query",
  "reminder_create",
  "health_emergency",
  "health_consult",
  "content_request",
  "self_disclosure",
  "preference_share",
  "health_state_share",
  "emotion_share",
  "memory_candidate",
  "memory_update",
  "memory_query",
  "cancel",
  "chat"
]

意图定义与边界：
1. greeting：问候、寒暄。例：你好、您好、早上好、在吗。
2. weather_query：查询天气。例：今天天气怎么样、上海明天天气如何、成都后天天气咋样、明儿会不会下雨。
3. reminder_create：创建提醒。例：明天早上提醒我吃药、晚上八点提醒我量血压、过十分钟提醒我喝水、提醒哈我吃药。
4. health_emergency：明显严重健康异常或紧急求助。例：胸口剧痛、喘不上气、呼吸困难、晕倒、失去意识、心脏很痛、严重头晕站不稳。
5. health_consult：用户明确请求健康建议、问诊、检测、判断。例：我头晕怎么办、帮我看看这个症状、我是不是该去医院。
6. health_state_share：用户只是描述睡眠、熬夜、疲劳、轻微头晕等身体/作息状态，没有要求执行动作。例：我昨晚没睡好、我最近睡得晚、我头有点晕可能没睡好。
7. self_disclosure：用户陈述个人信息、习惯、家庭关系、长期健康背景。例：我叫王大爷、我现在住在上海、我有高血压、我每天早上散步。
8. preference_share：用户表达偏好。例：我平时喜欢散步、听音乐、喜欢吃水果、我比较喜欢舒缓的音乐。
9. emotion_share：用户表达情绪。例：我今天有点难过、最近心情不太好。
10. memory_candidate：其他可能需要写入长期记忆的稳定事实。
11. content_request：明确请求内容服务，包括故事、新闻、音乐、陪聊内容等。例：给我讲个故事、摆个故事听哈、放一段舒缓点的内容、推荐点适合今天听的东西、给我放点音乐、讲个笑话。
12. memory_update：兼容旧标签；优先使用 self_disclosure / preference_share / memory_candidate。
13. memory_query：用户询问机器人是否记得自己的信息。例：你知道我住在哪里吗、你知道我喜欢什么吗、我叫什么名字、你还记得我吗、我孙女叫什么。
14. cancel：取消当前任务或澄清。例：算了、不用了、取消、先不弄了。
15. chat：普通闲聊，或者无法可靠归入以上类别的输入。例：今天真无聊、我想聊聊天、你会做什么、你是谁。

槽位 schema：
- greeting
  required_slots: []
  optional_slots: []

- weather_query
  required_slots: ["city"]
  optional_slots: ["date"]
  city：城市名，例如 上海、成都、北京
  date：日期，例如 today、tomorrow、day_after_tomorrow

- reminder_create
  required_slots: ["reminder_content", "time"]
  optional_slots: ["date"]
  reminder_content：提醒事项，例如 吃药、量血压、喝水
  date：日期，例如 today、tomorrow
  time：时间，例如 morning、08:00、晚上八点、十分钟后

- health_consult
  required_slots: ["symptom"]
  optional_slots: ["duration", "severity"]
  symptom：症状，例如 头晕、胸闷、发烧、咳嗽、肚子疼
  duration：持续时间
  severity：严重程度
  四川方言归一化：脑壳昏 -> 头晕；胸口闷起 / 闷气 -> 胸闷；喘不过气 -> 呼吸困难

- health_emergency
  required_slots: []
  optional_slots: ["symptom", "duration", "severity"]

- health_state_share
  required_slots: []
  optional_slots: ["symptom", "sleep_time", "wake_time", "sleep_duration", "recovery", "duration", "severity"]

- self_disclosure / preference_share / memory_candidate
  required_slots: []
  optional_slots: ["memory_type", "content"]

- content_request
  required_slots: ["content_type"]
  optional_slots: ["mood", "topic", "style"]
  content_type：只能是 story、news、music、joke、chat_content
  mood：舒缓、欢快、安静、开心、放松
  topic：内容主题
  style：内容风格

- memory_update
  required_slots: []
  optional_slots: ["memory_type", "content"]
  memory_type：profile、preference、family、health、routine
  content：需要保存为长期记忆的内容
  注意：memory_update 不应该进入 action_executor。用户陈述偏好不是请求播放音乐。

- memory_query
  required_slots: ["query_type"]
  optional_slots: ["target"]
  query_type：name、address、preference、family、health、routine、unknown

- cancel
  required_slots: []
  optional_slots: []

- chat
  required_slots: []
  optional_slots: []

utterance_type 只能是：
["statement", "request", "answer", "cancel", "greeting", "unknown"]

utterance_type 判断规则：
1. statement：用户在陈述事实、偏好、习惯、个人信息。例：我住在上海、我喜欢散步、我比较喜欢舒缓的音乐、我有高血压、我孙女叫小雨。statement 通常应该是 memory_update。
2. request：用户明确要求机器人执行动作。例：查一下上海天气、明天早上提醒我吃药、给我放一首舒缓的音乐、给我讲个故事。request 通常会进入 action_executor。
3. answer：用户在回答上一轮追问。例：机器人问“你想查询哪个城市的天气？”，用户答“上海”。
4. cancel：用户取消当前任务。例：算了、不用了、取消。
5. greeting：问候。
6. unknown：无法判断。

特别注意边界：
- 不要因为用户提到“睡眠、熬夜、累、头晕、身体不舒服”等词就直接判定为医疗问诊或健康任务。
- 只有用户明确请求建议、问诊、检测、通知、提醒、播放、查询等动作时，才判定为强功能意图。
- 如果用户只是描述自己的状态，例如“我昨晚没睡好”“我今天有点累”“我最近睡得晚”，应判定为 health_state_share 或 chat，不得触发 clarification。
- 对于偏好表达，例如“我平时喜欢散步，听听音乐，喜欢吃水果”，应识别为 preference_share / memory_candidate，并允许写入长期记忆。
- 意图识别输出只能是 JSON，不允许生成自然语言回复。
- “我喜欢舒缓的音乐” 是 statement + preference_share。
- “给我放一首舒缓的音乐” 是 request + content_request。
- “我住在上海” 是 statement + memory_update。
- “上海天气怎么样” 是 request + weather_query。
- 不能只看到“音乐”就识别为 content_request。
- 不能只看到“上海”就识别为 weather_query 或 memory_update。
- 必须根据句式判断用户是在陈述，还是在请求动作。
- 用户问“你刚才说/问/指的是什么、哪里、什么时候、什么意思”是在追问机器人上一句，不是新的天气/提醒/内容/健康动作请求，应输出 chat。
- dialog_context 是最近短期对话上下文，只能用于理解“那明天呢”“这个呢”“刚才那个呢”等承接式省略表达。
- 如果当前输入是完整新请求或新陈述，优先依据当前输入，不要被 dialog_context 带偏。
- 如果当前输入明显承接上一轮任务，可以从 dialog_context 继承上一轮明确出现的任务类型和槽位，例如上一轮问“成都天气”，当前说“那明天呢”，可输出 weather_query，slots={{"city":"成都","date":"tomorrow"}}。
- 不要把 dialog_context 中的闲聊或助手回复保存成 memory_candidates。

输出 JSON 格式必须完全包含这些字段：
{{
  "intent": "weather_query",
  "confidence": 0.92,
  "utterance_type": "request",
  "slots": {{
    "city": "上海",
    "date": "today"
  }},
  "missing_slots": [],
  "requires_clarification": false,
  "should_execute_action": true,
  "should_write_memory": false,
  "intent_strength": "strong",
  "is_action_request": true,
  "memory_candidate": false,
  "risk_level": "none",
  "route": "action_executor",
  "memory_candidates": [],
  "normalized_text": "查询上海今天的天气"
}}

字段要求：
1. intent 必须是固定 9 个意图之一。
2. confidence 是 0 到 1 的数字。
3. utterance_type 必须是固定类型之一。
4. slots 只放抽取到的槽位。
5. missing_slots 根据对应 intent 的 required_slots 自动判断。
6. requires_clarification：如果 required_slots 缺失，则为 true。
7. should_execute_action：只有 strong_action_intents 且用户明确请求动作时为 true；health_state_share、preference_share、self_disclosure、chat 必须为 false。
8. should_write_memory：preference_share、self_disclosure、memory_candidate、health_state_share 可为 true；普通天气、音乐播放、故事请求不要写长期记忆。
9. memory_candidates：只有 memory_update 或长期健康信息时才输出。
10. normalized_text：将方言、口语归一化后的文本。

强约束示例：
输入：我现在住在上海
输出：{{"intent":"memory_update","confidence":0.95,"utterance_type":"statement","slots":{{"memory_type":"profile","content":"用户现在住在上海"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"memory_candidates":[{{"memory_type":"profile","content":"用户现在住在上海","importance":0.8}}],"normalized_text":"我现在住在上海"}}

输入：上海天气怎么样
输出：{{"intent":"weather_query","confidence":0.95,"utterance_type":"request","slots":{{"city":"上海"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询上海天气"}}

输入：我比较喜欢舒缓的音乐
输出：{{"intent":"preference_share","confidence":0.95,"utterance_type":"statement","slots":{{"memory_type":"preference","content":"用户喜欢舒缓的音乐"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"intent_strength":"soft","is_action_request":false,"memory_candidate":true,"risk_level":"none","route":"llm_decision","memory_candidates":[{{"memory_type":"preference","content":"用户喜欢舒缓的音乐","importance":0.8}}],"normalized_text":"我喜欢舒缓的音乐"}}

输入：给我放一首舒缓的音乐
输出：{{"intent":"content_request","confidence":0.95,"utterance_type":"request","slots":{{"content_type":"music","mood":"舒缓"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"播放一首舒缓的音乐"}}

输入：今天天气怎么样
输出：{{"intent":"weather_query","confidence":0.9,"utterance_type":"request","slots":{{"date":"today"}},"missing_slots":["city"],"requires_clarification":true,"should_execute_action":true,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询今天的天气"}}

输入：我脑壳有点昏
输出：{{"intent":"health_state_share","confidence":0.92,"utterance_type":"statement","slots":{{"symptom":"头晕"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"intent_strength":"soft","is_action_request":false,"memory_candidate":true,"risk_level":"medium","route":"llm_decision","memory_candidates":[],"normalized_text":"我有点头晕"}}

输入：我昨天熬夜熬到4点才睡，今早上7点就起了，到现在也没怎么补觉
输出：{{"intent":"health_state_share","confidence":0.92,"utterance_type":"statement","slots":{{"sleep_time":"昨天凌晨4点","wake_time":"今天早上7点","sleep_duration":"约3小时","recovery":"没有补觉"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":true,"intent_strength":"soft","is_action_request":false,"memory_candidate":true,"risk_level":"low","route":"llm_decision","memory_candidates":[],"normalized_text":"我昨天熬夜熬到4点才睡，今早上7点就起了，到现在也没怎么补觉"}}

输入：我胸口很痛，喘不上气
输出：{{"intent":"health_emergency","confidence":0.98,"utterance_type":"request","slots":{{"symptom":"胸口很痛，呼吸困难"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":true,"should_write_memory":false,"intent_strength":"strong","is_action_request":true,"memory_candidate":false,"risk_level":"high","route":"action_executor","memory_candidates":[],"normalized_text":"胸口很痛，喘不上气"}}

输入：你知道我喜欢什么吗
输出：{{"intent":"memory_query","confidence":0.95,"utterance_type":"request","slots":{{"query_type":"preference"}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":false,"memory_candidates":[],"normalized_text":"查询用户偏好记忆"}}

输入：算了
输出：{{"intent":"cancel","confidence":0.98,"utterance_type":"cancel","slots":{{}},"missing_slots":[],"requires_clarification":false,"should_execute_action":false,"should_write_memory":false,"memory_candidates":[],"normalized_text":"取消当前任务"}}

pending clarification 状态如下，会随用户输入一并提供：
pending_clarification:
{pending_json}

最近短期对话上下文如下，会随用户输入一并提供：
dialog_context:
{context_json}

pending 处理规则：
1. 如果 pending 存在，且用户回答的是缺失槽位，输出原 pending intent，utterance_type=answer，并合并 filled_slots。
2. 示例：pending weather_query 缺 city，filled_slots={{"date":"today"}}，用户输入“上海”，输出 weather_query、utterance_type=answer、slots={{"city":"上海","date":"today"}}。
3. 如果 pending 是 weather_query，用户输入“提醒我吃药”，必须输出新的 reminder_create，而不是强行作为 city 补槽。
4. 如果 pending 是 content_request，用户输入“我比较喜欢舒缓的音乐”，必须输出 memory_update，而不是强行作为 content_request 的 mood 补槽。
5. 用户显式取消时输出 cancel。

再次强调：只输出一个严格 JSON 对象。"""


def _pending_boundary_violation(text: str, pending_state: Optional[Mapping[str, Any]], intent: str, utterance_type: str) -> bool:
    pending = _normalize_pending_state(pending_state)
    if not pending or not pending.get("active", True):
        return False
    pending_intent = str(pending.get("intent") or "")
    base_intent = _rule_intent_no_pending(text)
    if base_intent in {"chat", pending_intent}:
        return False
    if utterance_type == "answer" and canonicalize_intent(intent) == pending_intent:
        return True
    return False


def validate_intent_payload(
    user_text: str,
    payload: Mapping[str, Any],
    *,
    pending_state: Optional[Mapping[str, Any]] = None,
    source: str = "llm",
    raw_output: str = "",
    prompt_summary: str = "",
) -> IntentDetectionResult:
    raw_text = str(user_text or "").strip()
    before = dict(payload or {})
    raw_intent = before.get("intent")
    raw_utterance_type = before.get("utterance_type")
    raw_intent_text = str(raw_intent.value if hasattr(raw_intent, "value") else raw_intent or "").strip()
    intent_allowed = raw_intent_text in INTENT_LABELS_ALLOWED
    intent = canonicalize_intent(raw_intent_text)
    utterance_type_allowed = str(raw_utterance_type or "") in UTTERANCE_TYPES
    utterance_type = str(raw_utterance_type or "").strip() if utterance_type_allowed else _infer_utterance_type(raw_text, intent, pending_state)

    raw_slots = before.get("slots") if isinstance(before.get("slots"), Mapping) else {}
    slots = _normalize_slots_for_intent(intent, raw_slots)
    semantic_text = _semantic_text_after_greeting(raw_text)
    greeting_prefix_rescue = False
    if intent in {"greeting", "chat"} and semantic_text and semantic_text != raw_text:
        rescued_intent = _rule_intent_no_pending(semantic_text)
        if rescued_intent in STRONG_ACTION_INTENTS or rescued_intent in {"memory_query", "cancel"}:
            intent = rescued_intent
            slots = _normalize_slots_for_intent(intent, raw_slots)
            slots.update(
                {
                    key: value
                    for key, value in _extract_local_slots_for_intent(semantic_text, intent).items()
                    if key not in slots
                }
            )
            utterance_type = _infer_utterance_type(semantic_text, intent, pending_state)
            intent_allowed = True
            utterance_type_allowed = True
            greeting_prefix_rescue = True

    pending = _normalize_pending_state(pending_state)
    pending_filled_slots: Dict[str, Any] = {}
    if pending and utterance_type == "answer" and canonicalize_intent(intent) == pending.get("intent"):
        pending_filled_slots = _normalize_slots_for_intent(intent, dict(pending.get("filled_slots") or {}))
        slots = _normalize_slots_for_intent(intent, {**pending_filled_slots, **slots})

    memory_candidates = before.get("memory_candidates")
    if not isinstance(memory_candidates, list):
        memory_candidates = []
    memory_candidates = [dict(item) for item in memory_candidates if isinstance(item, Mapping)]

    missing_slots = check_missing_slots(intent, slots) if intent in STRONG_ACTION_INTENTS and _should_execute_action(intent, utterance_type) else []
    confidence_raw = before.get("confidence", 0.7)
    try:
        confidence = float(confidence_raw)
    except Exception:
        confidence = 0.7
    confidence = max(0.0, min(1.0, confidence))

    requires_clarification = bool(missing_slots)
    should_execute_action = _should_execute_action(intent, utterance_type)
    should_write_memory = _should_write_memory(intent, raw_text, memory_candidates)
    normalized_text = str(before.get("normalized_text") or "").strip() or _normalized_text_for_result(raw_text, intent, utterance_type, slots)
    clarification_question = _build_clarification_question(intent, missing_slots) if missing_slots else ""
    intent_strength = "strong" if intent in STRONG_ACTION_INTENTS and should_execute_action else "soft"
    is_action_request = bool(should_execute_action)
    risk_level = "high" if intent == "health_emergency" else ("medium" if intent == "health_state_share" and _extract_symptom_from_text(raw_text) in {"头晕", "头痛", "头疼"} else ("low" if intent == "health_state_share" else "none"))
    if requires_clarification:
        route = "clarification"
    elif intent == "memory_query":
        route = "memory_retriever"
    elif intent_strength == "strong" and should_execute_action:
        route = "action_executor"
    else:
        route = "llm_decision"
    has_memory_candidate = bool(memory_candidates or intent in {"self_disclosure", "preference_share", "health_state_share", "memory_candidate", "memory_update"})

    result = IntentDetectionResult(
        intent=intent,
        confidence=confidence,
        utterance_type=utterance_type if utterance_type in UTTERANCE_TYPES else "unknown",
        slots=dict(slots),
        missing_slots=missing_slots,
        requires_clarification=requires_clarification,
        should_execute_action=should_execute_action,
        should_write_memory=should_write_memory,
        intent_strength=intent_strength,
        is_action_request=is_action_request,
        memory_candidate=has_memory_candidate,
        risk_level=risk_level,
        route=route,
        memory_candidates=memory_candidates,
        normalized_text=normalized_text,
        raw_user_text=raw_text,
        raw_output=raw_output,
        prompt_summary=prompt_summary or build_prompt_summary(pending_state),
        before_validation=before,
        source=source,
        clarification_question=clarification_question,
        reasoning_summary="validated fixed intent contract",
    )
    after = result.to_dict()
    result.after_validation = after
    result.schema_validation = {
        "json_parse_ok": True,
        "intent_allowed": bool(intent_allowed),
        "utterance_type_allowed": bool(utterance_type_allowed or not raw_utterance_type),
        "missing_slots_recomputed": True,
        "should_execute_action_recomputed": True,
        "should_write_memory_recomputed": True,
        "model_trusted_for_intent_slots": source in {"dashscope", "llm", "compat"},
        "pending_boundary_violation": False,
        "used_rule_fallback": False,
        "fallback_reason": "",
        "greeting_prefix_rescue": greeting_prefix_rescue,
    }
    return result


def _classify_rule_result(text: str, pending_state: Optional[Mapping[str, Any]] = None) -> IntentDetectionResult:
    raw = str(text or "").strip()
    pending = _normalize_pending_state(pending_state)

    if pending and pending.get("active", True):
        if _looks_like_cancel_text(raw):
            payload = {
                "intent": "cancel",
                "confidence": 0.98,
                "utterance_type": "cancel",
                "slots": {},
                "memory_candidates": [],
                "normalized_text": "取消当前任务",
            }
            return validate_intent_payload(raw, payload, pending_state=pending, source="rule_fallback")

        base_intent = _rule_intent_no_pending(raw)
        if base_intent in {"memory_update", "self_disclosure", "preference_share", "health_state_share", "memory_candidate", "weather_query", "reminder_create", "health_consult", "health_emergency", "content_request", "memory_query", "greeting"} and base_intent != pending.get("intent"):
            return _classify_rule_result_no_pending(raw)

        answer_slots = _extract_local_slots_for_intent(raw, str(pending.get("intent") or ""), list(pending.get("missing_slots") or []))
        if answer_slots:
            payload = {
                "intent": pending.get("intent"),
                "confidence": 0.86,
                "utterance_type": "answer",
                "slots": {**dict(pending.get("filled_slots") or {}), **answer_slots},
                "memory_candidates": [],
            }
            return validate_intent_payload(raw, payload, pending_state=pending, source="rule_fallback")

    return _classify_rule_result_no_pending(raw)


def _classify_rule_result_no_pending(text: str) -> IntentDetectionResult:
    raw = str(text or "").strip()
    intent = _rule_intent_no_pending(raw)
    utterance_type = _infer_utterance_type(raw, intent)
    confidence = 0.82 if intent != "chat" else 0.62
    slots = _extract_local_slots_for_intent(raw, intent)
    payload = {
        "intent": intent,
        "confidence": confidence,
        "utterance_type": utterance_type,
        "slots": slots,
        "memory_candidates": _extract_memory_candidates_from_text(raw) if intent in {"memory_update", "self_disclosure", "preference_share", "memory_candidate", "health_state_share", "health_consult"} else [],
    }
    return validate_intent_payload(raw, payload, source="rule_fallback")


def _dashscope_fallback_intent_slots(user_text: str) -> IntentDetectionResult:
    result = _classify_rule_result(user_text)
    result.fallback_reason = "rule_fallback"
    result.schema_validation["used_rule_fallback"] = True
    result.schema_validation["fallback_reason"] = "rule_fallback"
    result.reasoning_summary = "规则兜底：LLM API 不可用或输出无效"
    return result


def coerce_intent_detection_result(
    extracted: Any,
    user_text: str,
    pending_state: Optional[Mapping[str, Any]] = None,
    *,
    source: str = "compat",
) -> IntentDetectionResult:
    if isinstance(extracted, IntentDetectionResult):
        return extracted
    if isinstance(extracted, tuple) and len(extracted) >= 2:
        payload = {
            "intent": extracted[0],
            "confidence": 0.72,
            "slots": dict(extracted[1] or {}) if isinstance(extracted[1], Mapping) else {},
        }
        return validate_intent_payload(user_text, payload, pending_state=pending_state, source=source)
    if isinstance(extracted, Mapping):
        return validate_intent_payload(user_text, extracted, pending_state=pending_state, source=source)
    fallback = _classify_rule_result(user_text, pending_state)
    fallback.source = "rule_fallback"
    fallback.fallback_reason = "invalid_extractor_result"
    fallback.schema_validation["used_rule_fallback"] = True
    fallback.schema_validation["fallback_reason"] = "invalid_extractor_result"
    return fallback


def _detect_utterance_type(
    text: str,
    intent: str = "chat",
    slots: Optional[Dict[str, Any]] = None,
    pending_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "intent": canonicalize_intent(intent),
        "confidence": 0.72,
        "slots": dict(slots or {}),
    }
    result = validate_intent_payload(text, payload, pending_state=pending_state, source="utterance_rule")
    return result.to_dict()


class DashScopeStructuredIntentSlots:
    """OpenAI-compatible structured intent extractor with deterministic fallback."""

    def __init__(self, *, enable_remote: Optional[bool] = None) -> None:
        self.enable_remote = INTENT_REMOTE_ENABLED if enable_remote is None else bool(enable_remote)
        self.provider = get_intent_provider_config() if get_intent_provider_config is not None else _INTENT_PROVIDER
        self.model = str(getattr(self.provider, "model", INTENT_LLM_MODEL) or INTENT_LLM_MODEL)
        self._endpoint = str(getattr(self.provider, "chat_url", f"{DASHSCOPE_BASE_URL}/chat/completions"))
        self.last_result: Optional[IntentDetectionResult] = None

    @property
    def provider_name(self) -> str:
        return str(getattr(self.provider, "backend", INTENT_LLM_PROVIDER) or INTENT_LLM_PROVIDER or "llm")

    @property
    def api_key(self) -> str:
        return str(getattr(self.provider, "api_key", "") or "").strip()

    def extract(
        self,
        text: str,
        raw_user_text: str = "",
        pending_state: Optional[Mapping[str, Any]] = None,
        dialog_context: Optional[Iterable[Any]] = None,
    ) -> IntentDetectionResult:
        user_text = str(raw_user_text or text or "").strip()
        prompt_summary = build_prompt_summary(pending_state, dialog_context)
        if self.enable_remote and self.api_key and requests is not None:
            remote = self._extract_remote(user_text, pending_state, dialog_context)
            if remote is not None:
                self.last_result = remote
                return remote
        fallback = _classify_with_dialog_context(user_text, pending_state, dialog_context) or _classify_rule_result(user_text, pending_state)
        fallback.source = "rule_fallback"
        fallback.prompt_summary = prompt_summary
        fallback.fallback_reason = f"{self.provider_name}_disabled_or_unavailable"
        fallback.schema_validation["used_rule_fallback"] = True
        fallback.schema_validation["fallback_reason"] = fallback.fallback_reason
        fallback.reasoning_summary = f"规则兜底：未启用或未成功调用 {self.provider_name}"
        self.last_result = fallback
        return fallback

    def _extract_remote(
        self,
        user_text: str,
        pending_state: Optional[Mapping[str, Any]],
        dialog_context: Optional[Iterable[Any]] = None,
    ) -> Optional[IntentDetectionResult]:
        context_rows = _normalize_dialog_context(dialog_context)
        system_prompt = build_intent_system_prompt(pending_state, context_rows)
        prompt_summary = build_prompt_summary(pending_state, context_rows)
        user_payload = {
            "user_text": user_text,
            "pending_clarification": _normalize_pending_state(pending_state) or None,
            "dialog_context": context_rows,
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        if self.provider is not None:
            payload = self.provider.build_payload(
                messages=messages,
                stream=False,
                temperature=INTENT_LLM_TEMPERATURE,
                max_tokens=INTENT_LLM_MAX_TOKENS,
                response_format={"type": "json_object"},
            )
            headers = self.provider.headers()
        else:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": INTENT_LLM_TEMPERATURE,
                "max_tokens": INTENT_LLM_MAX_TOKENS,
                "response_format": {"type": "json_object"},
                "enable_thinking": False,
            }
            headers = {
                "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
                "Content-Type": "application/json",
            }
        try:
            started = time.perf_counter()
            resp = requests.post(  # type: ignore[union-attr]
                self._endpoint,
                headers=headers,
                json=payload,
                timeout=INTENT_LLM_TIMEOUT,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            if resp.status_code != 200:
                fallback = _classify_with_dialog_context(user_text, pending_state, context_rows) or _classify_rule_result(user_text, pending_state)
                fallback.raw_output = (resp.text or "")[:1000]
                fallback.prompt_summary = prompt_summary
                fallback.fallback_reason = f"{self.provider_name}_http_{resp.status_code}"
                fallback.schema_validation["used_rule_fallback"] = True
                fallback.schema_validation["fallback_reason"] = fallback.fallback_reason
                fallback.reasoning_summary = f"规则兜底：{self.provider_name} HTTP {resp.status_code} ({elapsed_ms:.0f}ms)"
                return fallback
            body = resp.json()
            choices = body.get("choices") if isinstance(body, Mapping) else None
            message = choices[0].get("message", {}) if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
            content = str(message.get("content") or "") if isinstance(message, Mapping) else ""
        except Exception as exc:
            fallback = _classify_rule_result(user_text, pending_state)
            context_fallback = _classify_with_dialog_context(user_text, pending_state, context_rows)
            if context_fallback is not None:
                fallback = context_fallback
            fallback.prompt_summary = prompt_summary
            fallback.fallback_reason = f"{self.provider_name}_exception:{type(exc).__name__}"
            fallback.schema_validation["used_rule_fallback"] = True
            fallback.schema_validation["fallback_reason"] = fallback.fallback_reason
            fallback.reasoning_summary = f"规则兜底：{self.provider_name} 调用异常"
            return fallback

        obj = _json_object_from_llm_text(content)
        if obj is None:
            fallback = _classify_with_dialog_context(user_text, pending_state, context_rows) or _classify_rule_result(user_text, pending_state)
            fallback.raw_output = content
            fallback.prompt_summary = prompt_summary
            fallback.before_validation = {}
            fallback.fallback_reason = "llm_json_parse_failed"
            fallback.schema_validation["json_parse_ok"] = False
            fallback.schema_validation["used_rule_fallback"] = True
            fallback.schema_validation["fallback_reason"] = fallback.fallback_reason
            fallback.reasoning_summary = "规则兜底：LLM 输出不是可解析 JSON"
            return fallback

        result = validate_intent_payload(
            user_text,
            obj,
            pending_state=pending_state,
            source=self.provider_name,
            raw_output=content,
            prompt_summary=prompt_summary,
        )
        result.schema_validation["used_dialog_context"] = bool(context_rows)
        result.reasoning_summary = f"{self.provider_name} structured fixed intent+slots"
        return result

    def extract_clarification_slots(self, intent: str, missing_slots: Iterable[str], text: str) -> Dict[str, Any]:
        intent = canonicalize_intent(intent)
        wanted = [slot for slot in missing_slots if slot]
        return _extract_local_slots_for_intent(text, intent, wanted)


class SlotExtractor:
    def extract(self, text: str, intent: str = "") -> Dict[str, Any]:
        resolved = canonicalize_intent(intent or _rule_intent_no_pending(text))
        return _extract_local_slots_for_intent(text, resolved)

    def missing_required(self, intent: str, slots: Dict[str, Any]) -> List[str]:
        return check_missing_slots(intent, slots)


class ClarificationService:
    def make_question(self, intent: str, missing_slots: Iterable[str]) -> str:
        return _build_clarification_question(intent, [slot for slot in missing_slots if slot])


def resolve_pending_clarification(
    user_text: str,
    pending_state: Mapping[str, Any] | None,
    *,
    intent_detector: Optional[Any] = None,
    slot_resolver: Optional[Any] = None,
    current_turn_id: int = 0,
) -> Dict[str, Any]:
    del intent_detector, slot_resolver
    pending = _normalize_pending_state(pending_state)
    result = _classify_rule_result(user_text, pending)
    missing = list(result.missing_slots)
    pending_next = None
    if missing:
        question = _build_clarification_question(result.intent, missing)
        pending_next = _build_pending_clarification_state(result.intent, result.slots, missing, question, current_turn_id or pending.get("turn_id", 0))
    return {
        "cancelled": result.intent == "cancel",
        "switched_intent": bool(pending and result.intent != pending.get("intent") and result.utterance_type != "answer"),
        "resolved": not bool(missing),
        "intent": result.intent,
        "slots": result.slots,
        "missing_slots": missing,
        "question": result.clarification_question,
        "pending": pending_next,
        "terminal_response": "好的，已取消。" if result.intent == "cancel" else "",
        "reason": result.source,
        "debug": dict(result.schema_validation),
    }


def _should_cancel_pending_clarification(text: str, pending: Dict[str, Any]) -> bool:
    del pending
    return _looks_like_cancel_text(text)


__all__ = [
    "FIXED_INTENTS",
    "STRONG_ACTION_INTENTS",
    "SOFT_SEMANTIC_INTENTS",
    "UTTERANCE_TYPES",
    "INTENT_SCHEMAS",
    "INTENT_LABELS_ALLOWED",
    "INTENT_REQUIRED_SLOTS",
    "INTENT_OPTIONAL_SLOTS",
    "INTENT_SLOT_PROMPTS",
    "STRUCTURED_SLOT_KEYS_ALLOWED",
    "SLOT_KEY_ALIASES",
    "IntentName",
    "IntentDetectionResult",
    "DashScopeStructuredIntentSlots",
    "SlotExtractor",
    "ClarificationService",
    "build_intent_system_prompt",
    "build_prompt_summary",
    "canonicalize_intent",
    "normalize_intent_name",
    "normalize_slots_for_intent",
    "check_missing_slots",
    "coerce_intent_detection_result",
    "validate_intent_payload",
    "_intent_schema",
    "_json_object_from_llm_text",
    "_parse_intent_slots_from_llm_text",
    "_parse_slots_only_from_llm_text",
    "_dashscope_fallback_intent_slots",
    "_canonical_slot_key",
    "_normalize_date_text",
    "_normalize_city_text",
    "_normalize_symptom_text",
    "_normalize_content_type_text",
    "_normalize_music_mood_text",
    "_clean_slot_value",
    "_normalize_slots_for_intent",
    "_filter_slots_grounded_in_user_text",
    "_is_helper_self_intro",
    "_apply_intent_keyword_rescue",
    "_extract_memory_candidates_from_text",
    "_looks_like_greeting_text",
    "_looks_like_question_text",
    "_looks_like_action_request_text",
    "_looks_like_statement_text",
    "_detect_utterance_type",
    "_build_clarification_question",
    "_build_pending_clarification_state",
    "_normalize_pending_state",
    "resolve_pending_clarification",
    "_looks_like_greeting_or_ack",
    "_looks_like_cancel_text",
    "_strip_common_task_prefix",
    "_extract_time_from_text",
    "_extract_reminder_content_from_text",
    "_extract_city_from_text",
    "_extract_topic_from_text",
    "_extract_symptom_from_text",
    "_extract_health_state_slots",
    "_has_health_emergency_risk",
    "_looks_like_health_action_request",
    "_looks_like_health_state_share",
    "_determine_missing_slots",
    "_extract_local_slots_for_intent",
    "_should_cancel_pending_clarification",
    "extract_date",
    "extract_location",
    "extract_time",
    "is_today_like",
    "_EMERGENCY_KEYWORDS",
]
