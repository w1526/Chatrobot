"""Mem0-style long-term memory extraction for Chinese chat turns."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

try:
    from . import memory_config
except Exception:  # pragma: no cover - supports direct module imports in ad-hoc scripts
    memory_config = None  # type: ignore


logger = logging.getLogger(__name__)


LOW_VALUE_EXACT = {
    "",
    "好",
    "好的",
    "嗯",
    "嗯嗯",
    "谢谢",
    "哈哈",
    "呵呵",
    "哦",
    "行",
    "收到",
    "知道了",
    "你好",
    "您好",
}

LOW_VALUE_PATTERNS = (
    re.compile(r"^[。！？,.，!?\s]+$"),
    re.compile(r"^(测试|test|试一下|随便说说|临时测试)$", re.IGNORECASE),
    re.compile(r"^(讲个|说个).{0,10}(故事|笑话)"),
    re.compile(r"^(.{0,10})?(天气|气温|温度).{0,20}(怎么样|如何|咋样|呢)[？?]?$"),
    re.compile(r"^(.{0,10})?(新闻|股价|汇率|时间).{0,20}(怎么样|如何|呢)[？?]?$"),
)

NON_MEMORY_KEYWORDS = (
    "天气",
    "新闻",
    "股价",
    "汇率",
    "讲个故事",
    "说个故事",
    "讲个笑话",
    "导航到",
)

QUESTION_HINTS = (
    "什么",
    "哪",
    "怎么",
    "多少",
    "几",
    "为什么",
    "咋",
    "吗",
    "呢",
    "是否",
    "可不可以",
    "行不行",
)

ACTION_REQUEST_HINTS = (
    "播放",
    "放一首",
    "放点",
    "来一首",
    "来点",
    "推荐",
    "找一首",
    "听一首",
    "给我放",
    "给我推荐",
    "讲个",
    "查一下",
    "提醒我",
    "帮我",
    "我想听",
    "我想看",
    "我想知道",
)

STATEMENT_HINTS = (
    "我喜欢",
    "我比较喜欢",
    "我平时喜欢",
    "我不喜欢",
    "我不太喜欢",
    "我爱听",
    "我常听",
    "我习惯",
    "我住在",
    "我现在住在",
    "我叫",
    "我是",
    "我今年",
    "我有",
    "我每天",
    "我一般",
    "你记住",
    "帮我记",
    "帮我记一下",
    "平时喜欢",
)

NAME_STOPWORDS = {"一下", "一个", "这个", "那个", "什么", "怎么", "是不是"}
FAMILY_ROLES = ("老伴", "爱人", "妻子", "老婆", "丈夫", "老公", "儿子", "女儿", "孙子", "孙女", "外孙", "外孙女")
HEALTH_TERMS = (
    "高血压",
    "糖尿病",
    "冠心病",
    "高血糖",
    "高血脂",
    "失眠",
    "胃病",
    "关节炎",
    "头晕",
    "心脏病",
    "哮喘",
    "腰痛",
)

DIALECT_REPLACEMENTS = {
    "安逸": "舒服",
    "巴适": "舒服",
    "摆龙门阵": "聊天",
    "莫得": "没有",
    "瓜兮兮": "糊涂",
    "雄起": "加油",
}

ALLOWED_MEMORY_TYPES = {
    "profile",
    "identity",
    "family",
    "health",
    "health_state",
    "routine",
    "habit",
    "preference",
    "goal",
    "place",
    "reminder_preference",
    "schedule_preference",
    "style_preference",
    "other",
}

LLM_BAD_CONTENT_HINTS = (
    "用户询问",
    "用户问",
    "用户想知道",
    "用户请求",
    "用户要求",
    "用户让助手",
    "用户让机器人",
    "用户需要助手",
    "用户需要机器人",
    "用户想查询",
    "用户想播放",
    "用户想听一首",
    "用户想看",
)

LLM_EXTRACT_PROMPT = """你是一个 Mem0 风格的长期记忆抽取器。请只从本轮用户原话中抽取值得长期保存的、稳定的用户事实。

要求：
1. 只保存和用户本人长期相关的事实，例如身份、住址、家庭成员、健康情况、长期偏好、习惯日程、提醒偏好、沟通风格、长期目标、常去地点。
2. 不要保存问题、命令、临时请求、天气/新闻/播放/讲故事/查询类任务。
3. 不要保存助手回复里的内容，除非用户原话已经明确表达。
4. 不要编造，不确定就返回空数组。
5. content 必须用简体中文，最好以“用户...”开头，表达成独立事实。
6. memory_type 只能使用：profile, family, health, health_state, routine, preference, goal, place, reminder_preference, style_preference, other。

只输出 JSON，不要解释，不要 Markdown。格式：
{{"memories":[{{"content":"用户喜欢听川剧","memory_type":"preference","importance":0.82,"confidence":0.9,"reason":"user_stated_preference"}}]}}

用户原话：{user_text}
助手回复：{assistant_text}
"""


def normalize_memory_text(text: str) -> str:
    normalized = str(text or "").strip()
    normalized = re.sub(r"\s+", "", normalized)
    for src, dst in DIALECT_REPLACEMENTS.items():
        normalized = normalized.replace(src, dst)
    return normalized


def is_low_value_text(text: str) -> bool:
    t = normalize_memory_text(text)
    if t in LOW_VALUE_EXACT:
        return True
    if len(t) <= 2 and t not in {"成都", "吃药", "散步", "川剧", "京剧"}:
        return True
    return any(pattern.search(t) for pattern in LOW_VALUE_PATTERNS)


def is_question_like_text(text: str) -> bool:
    raw = normalize_memory_text(text)
    if not raw:
        return False
    if "?" in raw or "？" in raw:
        return True
    raw_for_question = raw.replace("没怎么", "").replace("不怎么", "")
    return any(hint in raw_for_question for hint in QUESTION_HINTS)


def _split_clauses(text: str) -> List[str]:
    raw_parts = re.split(r"[，。,；;！!？?\n]+", normalize_memory_text(text))
    return [part.strip() for part in raw_parts if part.strip()]


def _split_items(text: str) -> List[str]:
    parts = re.split(r"[，,、和及与还有跟/]+", text)
    return [part.strip() for part in parts if part.strip()]


def _collapse_reduplication(text: str) -> str:
    raw = str(text or "").strip()
    m = re.match(r"^(.+?)\1+(.+)$", raw)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    return raw


def _normalize_preference_item(text: str) -> str:
    item = normalize_memory_text(text)
    if not item or is_question_like_text(item) or item.startswith(("根据我记住的信息", "我记得你", "你喜欢", "你不喜欢")):
        return ""
    item = re.sub(r"[吧呢啊呀哦嘛哈啦]+$", "", item)
    item = re.sub(r"^(?:也|还|就|都|比较|有点|稍微|挺|蛮|很|特别)", "", item)
    item = re.sub(r"^(?:喜欢|爱听|爱|常听|常看)+", "", item)
    item = re.sub(r"^吃(?=[A-Za-z\u4e00-\u9fff0-9])", "", item)
    item = re.sub(r"^(?:散散|走走|看看|听听)+", lambda m: m.group(0)[: len(m.group(0)) // 2], item)
    item = _collapse_reduplication(item)
    item = item.strip("的是个些点")
    if not item or item in {"什么", "啥", "哪些", "什么东西"}:
        return ""
    return item


def _fact_key(memory_type: str, content: str) -> str:
    payload = f"{memory_type}|{content}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:24]


def _coerce_float(value: Any, default: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _json_object_from_llm_text(content: str) -> Optional[dict]:
    raw = str(content or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _default_llm_call(prompt: str) -> Tuple[str, str]:
    try:
        from llm_module.llm_client import call_llm_with_retry
    except Exception:
        try:
            from llm_client import call_llm_with_retry  # type: ignore
        except Exception as exc:  # pragma: no cover - import depends on deployment layout
            return "", f"llm_import_failed {exc}"
    try:
        return call_llm_with_retry(prompt, retries=1)
    except TypeError:
        return call_llm_with_retry(prompt)  # type: ignore[misc]


def _build_memory(
    content: str,
    memory_type: str,
    importance: float,
    confidence: float,
    reason: str,
    source: str = "rule_extractor",
) -> Dict[str, Any]:
    return {
        "content": content,
        "memory_type": memory_type,
        "importance": round(float(importance), 3),
        "metadata": {
            "source": source,
            "confidence": round(float(confidence), 3),
            "fact_key": _fact_key(memory_type, content),
        },
        "reason": reason,
    }


class MemoryExtractor:
    """Extract stable, user-specific long-term memories from user text.

    The extraction path mirrors the useful part of Mem0: use an LLM to propose
    stable facts from the dialogue turn, then pass those candidates through local
    safety filters and deterministic rule extraction before storage handles
    embedding, upsert and retrieval.
    """

    def __init__(
        self,
        llm_call: Optional[Callable[[str], Tuple[str, str] | str]] = None,
        enable_llm: Optional[bool] = None,
        min_llm_confidence: Optional[float] = None,
    ) -> None:
        config_enabled = bool(getattr(memory_config, "MEMORY_LLM_EXTRACT_ENABLED", True))
        env_enabled = os.getenv("MEMORY_LLM_EXTRACT_ENABLED")
        if env_enabled is not None:
            config_enabled = env_enabled.strip().lower() in {"1", "true", "yes", "on"}
        self.enable_llm = config_enabled if enable_llm is None else bool(enable_llm)
        default_min = float(getattr(memory_config, "MEMORY_LLM_EXTRACT_MIN_CONFIDENCE", 0.55))
        self.min_llm_confidence = _coerce_float(min_llm_confidence, default_min)
        self._llm_call = llm_call or _default_llm_call

    def extract(self, user_text: str, assistant_text: str = "") -> List[Dict[str, Any]]:
        text = normalize_memory_text(user_text)
        if is_low_value_text(text):
            return []
        if text.startswith(("根据我记住的信息", "我记得你", "你喜欢", "你不喜欢")):
            return []

        statement_like = self._looks_like_statement(text)
        action_request_like = self._looks_like_action_request(text)

        if is_question_like_text(text):
            return []
        if action_request_like and not statement_like:
            return []
        if any(keyword in text for keyword in NON_MEMORY_KEYWORDS) and not statement_like:
            return []

        extracted: List[Dict[str, Any]] = []
        seen = set()

        for record in self._extract_with_llm(text, normalize_memory_text(assistant_text)):
            key = self._dedupe_key(record)
            if key in seen:
                continue
            seen.add(key)
            extracted.append(record)

        for record in self._extract_from_text(text):
            key = self._dedupe_key(record)
            if key in seen:
                continue
            seen.add(key)
            extracted.append(record)

        for clause in _split_clauses(text):
            for record in self._extract_from_clause(clause):
                key = self._dedupe_key(record)
                if key in seen:
                    continue
                seen.add(key)
                extracted.append(record)

        return extracted

    @staticmethod
    def _dedupe_key(record: Mapping[str, Any]) -> tuple[str, str]:
        memory_type = str(record.get("memory_type") or "")
        metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
        fact_key = str((metadata or {}).get("fact_key") or "")
        if fact_key:
            return memory_type, fact_key
        return memory_type, normalize_memory_text(str(record.get("content") or ""))

    def _extract_with_llm(self, user_text: str, assistant_text: str = "") -> List[Dict[str, Any]]:
        if not self.enable_llm:
            return []
        prompt = LLM_EXTRACT_PROMPT.format(
            user_text=json.dumps(user_text, ensure_ascii=False),
            assistant_text=json.dumps(assistant_text or "", ensure_ascii=False),
        )
        try:
            raw_result = self._llm_call(prompt)
            raw = raw_result[0] if isinstance(raw_result, tuple) else str(raw_result or "")
        except Exception as exc:
            logger.warning("memory llm extraction failed: %s", exc)
            return []
        obj = _json_object_from_llm_text(raw)
        if not obj:
            return []
        candidates = obj.get("memories")
        if not isinstance(candidates, list):
            return []
        records: List[Dict[str, Any]] = []
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            record = self._record_from_llm_candidate(candidate, user_text)
            if record:
                records.append(record)
        return records

    def _record_from_llm_candidate(self, candidate: Mapping[str, Any], user_text: str) -> Optional[Dict[str, Any]]:
        content = normalize_memory_text(str(candidate.get("content") or ""))
        content = re.sub(r"^(?:我)(?=喜欢|不喜欢|有|住在|现在住在|每天|平时|叫|是)", "用户", content)
        if content and not content.startswith("用户") and not any(content.startswith(prefix) for prefix in ("妹妹", "爸爸", "妈妈", "老伴", "妻子", "丈夫", "儿子", "女儿")):
            content = f"用户{content}"
        memory_type = normalize_memory_text(str(candidate.get("memory_type") or "other")).lower()
        if memory_type not in ALLOWED_MEMORY_TYPES:
            memory_type = "other"
        importance = _coerce_float(candidate.get("importance"), 0.75)
        confidence = _coerce_float(candidate.get("confidence"), 0.75)
        reason = str(candidate.get("reason") or "llm_extractor").strip()[:80] or "llm_extractor"
        if not self._is_safe_llm_record(content, memory_type, confidence, user_text):
            return None
        return _build_memory(content, memory_type, importance, confidence, reason, source="llm_extractor")

    def _is_safe_llm_record(self, content: str, memory_type: str, confidence: float, user_text: str) -> bool:
        if not content or len(content) < 4 or len(content) > 120:
            return False
        if memory_type not in ALLOWED_MEMORY_TYPES:
            return False
        if confidence < self.min_llm_confidence:
            return False
        if is_low_value_text(content) or is_question_like_text(content):
            return False
        if any(hint in content for hint in LLM_BAD_CONTENT_HINTS):
            return False
        if content.startswith(("助手", "机器人", "系统")):
            return False
        if not self._has_source_support(content, user_text):
            return False
        return True

    @staticmethod
    def _has_source_support(content: str, user_text: str) -> bool:
        source_text = normalize_memory_text(user_text)
        source = set(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", source_text))
        if not source:
            return False
        factual = normalize_memory_text(content)
        factual = re.sub(r"^(用户|用户的|本人|我)", "", factual)
        anchor_text = factual
        for token in (
            "用户",
            "的",
            "现在",
            "目前",
            "长期",
            "最近",
            "平时",
            "一般",
            "通常",
            "经常",
            "每天",
            "比较",
            "不太",
            "特别",
            "喜欢",
            "不喜欢",
            "爱听",
            "爱看",
            "爱",
            "常听",
            "常看",
            "听",
            "看",
            "吃",
            "喝",
            "住在",
            "住",
            "姓名",
            "名字",
            "叫",
            "是",
            "有",
            "提到",
            "情况",
            "状态",
            "偏好",
            "目标",
            "提醒",
            "还有",
            "以及",
            "和",
            "及",
            "与",
            "也",
        ):
            anchor_text = anchor_text.replace(token, "")
        anchor_parts = [part for part in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", anchor_text) if len(part) >= 2]
        if anchor_parts:
            if any(part in source_text for part in anchor_parts):
                return True
            anchor_bigrams = {
                part[idx : idx + 2]
                for part in anchor_parts
                for idx in range(0, max(0, len(part) - 1))
            }
            if anchor_bigrams:
                supported = sum(1 for bigram in anchor_bigrams if bigram in source_text)
                if supported == 0:
                    return False
                if len(anchor_bigrams) >= 3 and supported / len(anchor_bigrams) < 0.5:
                    return False
        chars = [ch for ch in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", factual) if ch not in {"的", "是", "在", "有", "和", "也", "都"}]
        if not chars:
            return False
        overlap = sum(1 for ch in chars if ch in source) / max(1, len(chars))
        if overlap >= 0.45:
            return True
        stable_markers = ("喜欢", "不喜欢", "住", "叫", "高血压", "糖尿病", "每天", "平时", "提醒", "上学", "放学", "小学")
        return any(marker in factual and marker in user_text for marker in stable_markers)

    @staticmethod
    def _looks_like_statement(text: str) -> bool:
        return any(hint in text for hint in STATEMENT_HINTS)

    @staticmethod
    def _looks_like_action_request(text: str) -> bool:
        raw = normalize_memory_text(text)
        if any(hint in raw for hint in ACTION_REQUEST_HINTS):
            return True
        if raw.startswith(("给我", "帮我", "请")) and any(k in raw for k in ("音乐", "歌", "故事", "天气", "新闻", "提醒", "内容")):
            return True
        return False

    def _extract_from_text(self, text: str) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        family_school_routine = self._extract_family_school_routine(text)
        if family_school_routine:
            records.append(_build_memory(family_school_routine, "routine", 0.86, 0.88, "family_school_routine"))

        # 先做一次全局偏好扫描，便于把「我平时喜欢散散步，听听音乐」拆成多条记忆。
        for match in re.finditer(
            r"(?:^|[，；;。！？\n])(?:我|咱|俺|也|还)?(?P<prefix>现在|平时|平常|一般|通常|比较|更|很|挺|蛮|特别)?(?P<verb>喜欢|爱|爱听|常听|常看)(?P<body>[^。！？\n]+)",
            text,
        ):
            prefix = match.group("prefix") or ""
            body = match.group("body") or ""
            items = _split_items(body)
            for idx, item in enumerate(items):
                normalized = _normalize_preference_item(item)
                if not normalized:
                    continue
                # 句首的修饰语优先作用于第一项，后续项用中性表达，避免把同一句里的所有项都写成“平时喜欢”。
                if idx == 0 and prefix in {"比较", "更", "很", "挺", "蛮", "特别"}:
                    content = f"用户比较喜欢{normalized}"
                else:
                    content = f"用户喜欢{normalized}"
                records.append(_build_memory(content, "preference", 0.82, 0.9, "preference"))

        for match in re.finditer(
            r"(?:^|[，；;。！？\n])(?:我|咱|俺|也|还)?(?P<prefix>不太|不|很不|特别不)(?P<verb>喜欢|爱|爱听|常听|常看)(?P<body>[^。！？\n]+)",
            text,
        ):
            body = match.group("body") or ""
            items = _split_items(body)
            for idx, item in enumerate(items):
                normalized = _normalize_preference_item(item)
                if not normalized:
                    continue
                prefix = match.group("prefix") or ""
                if idx == 0 and prefix == "不太":
                    content = f"用户不太喜欢{normalized}"
                else:
                    content = f"用户不喜欢{normalized}"
                records.append(_build_memory(content, "preference", 0.82, 0.9, "preference"))

        for match in re.finditer(
            r"(?:^|[，；;。！？\n])(?:我|咱|俺|也|还)?(?:讨厌|很讨厌|特别讨厌)(?P<body>[^。！？\n]+)",
            text,
        ):
            body = match.group("body") or ""
            items = _split_items(body)
            for item in items:
                normalized = _normalize_preference_item(item)
                if not normalized:
                    continue
                records.append(_build_memory(f"用户不喜欢{normalized}", "preference", 0.82, 0.9, "preference"))

        return records

    @staticmethod
    def _extract_family_school_routine(text: str) -> str:
        raw = normalize_memory_text(text)
        if not any(token in raw for token in ("送我妹妹上学", "送妹妹上学", "接她放学", "接妹妹放学", "接我妹妹放学")):
            return ""
        role = "妹妹" if "妹妹" in raw else "家人"
        parts: List[str] = []
        for clause in _split_clauses(raw):
            send = re.search(
                rf"(?P<time>每天(?:早上|上午|中午|下午|晚上)?[零一二三四五六七八九十两\d点半:：时分]{{0,12}}).*?(?:送(?:我)?{role}|送她|送孩子|送小孩).*?上学",
                clause,
            )
            if send:
                parts.append(f"用户{send.group('time')}送{role}上学")
            pickup = re.search(
                rf"(?P<time>每天(?:早上|上午|中午|下午|晚上)?[零一二三四五六七八九十两\d点半:：时分]{{0,12}}).*?(?:接(?:我)?{role}|接她|接孩子|接小孩).*?放学",
                clause,
            )
            if pickup:
                parts.append(f"用户{pickup.group('time')}接{role}放学")
        if role != "家人" and re.search(rf"{role}(?:现在)?上小学", raw):
            parts.append(f"{role}现在上小学")
        if not parts:
            return ""
        return "，".join(parts)

    def _extract_from_clause(self, clause: str) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []

        name = self._extract_name(clause)
        if name:
            records.append(_build_memory(f"用户姓名是{name}", "profile", 0.95, 0.95, "name"))

        age = self._extract_age(clause)
        if age:
            records.append(_build_memory(f"用户今年{age}岁", "profile", 0.86, 0.9, "age"))

        residence = self._extract_residence(clause)
        if residence:
            if re.match(r"^(?:我现在住在|我目前住在|我长期住在|我一直住在)", clause):
                records.append(_build_memory(f"用户现在住在{residence}", "profile", 0.8, 0.9, "residence"))
            else:
                records.append(_build_memory(f"用户住在{residence}", "profile", 0.7, 0.86, "residence"))

        for role, person_name in self._extract_family(clause):
            records.append(
                _build_memory(
                    f"用户的{role}叫{person_name}",
                    "family",
                    0.82,
                    0.9,
                    "family_relation",
                )
            )

        for disease in self._extract_health(clause):
            records.append(_build_memory(f"用户有{disease}", "health", 0.92, 0.92, "health_condition"))

        health_state = self._extract_health_state(clause)
        if health_state:
            records.append(_build_memory(health_state, "health_state", 0.72, 0.82, "health_state"))

        routine = "" if any(token in clause for token in ("上学", "放学")) and any(token in clause for token in ("妹妹", "她", "孩子", "小孩")) else self._extract_routine(clause)
        if routine:
            records.append(_build_memory(f"用户{routine}", "routine", 0.9, 0.88, "routine"))

        for preference in self._extract_preferences(clause):
            content, importance, confidence = preference
            records.append(_build_memory(content, "preference", importance, confidence, "preference"))

        goal = self._extract_goal(clause)
        if goal:
            records.append(_build_memory(goal, "goal", 0.78, 0.82, "goal"))

        place = self._extract_common_place(clause)
        if place:
            records.append(_build_memory(place, "place", 0.68, 0.78, "common_place"))

        reminder = self._extract_reminder_preference(clause)
        if reminder:
            records.append(_build_memory(reminder, "reminder_preference", 0.76, 0.8, "reminder_preference"))

        style = self._extract_style_preference(clause)
        if style:
            records.append(_build_memory(style, "style_preference", 0.74, 0.8, "style_preference"))

        return records

    @staticmethod
    def _extract_name(clause: str) -> str:
        for pattern in (
            r"^(?:我叫|我名叫|我的名字叫|大家叫我)([A-Za-z\u4e00-\u9fff]{2,12})$",
            r"^(?:我是)([A-Za-z\u4e00-\u9fff]{2,12})$",
        ):
            match = re.search(pattern, clause)
            if not match:
                continue
            candidate = match.group(1).strip()
            if candidate in NAME_STOPWORDS or any(word in candidate for word in ("哪里", "谁", "什么")):
                continue
            if candidate.endswith(("人", "的", "吗")):
                continue
            return candidate
        return ""

    @staticmethod
    def _extract_age(clause: str) -> str:
        match = re.search(r"^我今年([一二三四五六七八九十两\d]{1,3})岁?$", clause)
        if not match:
            return ""
        return match.group(1).strip()

    @staticmethod
    def _extract_residence(clause: str) -> str:
        if "天气" in clause:
            return ""
        for pattern in (
            r"^(?:我现在住在|我目前住在|我长期住在|我一直住在)([A-Za-z\u4e00-\u9fff]{2,16})$",
            r"^(?:我住在|我家在|我在|我就住在|我目前在)([A-Za-z\u4e00-\u9fff]{2,16})$",
            r"^(?:我是)([A-Za-z\u4e00-\u9fff]{2,16})人$",
        ):
            match = re.search(pattern, clause)
            if match:
                return match.group(1).strip().rstrip("省市县区")
        return ""

    @staticmethod
    def _extract_family(clause: str) -> List[tuple[str, str]]:
        found: List[tuple[str, str]] = []
        for role in FAMILY_ROLES:
            match = re.search(rf"^(?:我)?(?:的)?{role}(?:名字)?(?:叫|是)([A-Za-z\u4e00-\u9fff]{{1,12}})$", clause)
            if match:
                found.append((role, match.group(1).strip()))
        return found

    @staticmethod
    def _extract_health(clause: str) -> List[str]:
        found: List[str] = []
        for term in HEALTH_TERMS:
            if re.search(rf"(?:我有|我一直有|我得了|我患有){term}", clause):
                found.append(term)
        if "血压高" in clause and "高血压" not in found:
            found.append("高血压")
        if "血糖高" in clause and "高血糖" not in found:
            found.append("高血糖")
        return found

    @staticmethod
    def _extract_health_state(clause: str) -> str:
        raw = normalize_memory_text(clause)
        if any(token in raw for token in ("胸口剧痛", "喘不上气", "呼吸困难", "晕倒", "失去意识")):
            return ""
        if re.search(r"(最近|这段时间|这几天|平时|经常|总是).{0,8}(睡不好|失眠|睡得晚|熬夜)", raw):
            return "用户最近睡眠状态不太好"
        if re.search(r"(昨天|昨晚).{0,12}(熬夜|四点|4点|没睡好|睡得晚).{0,24}(困|没怎么补觉|没补觉)?", raw):
            return "用户最近有熬夜和睡眠不足的情况"
        if re.search(r"(血压有点高|血压偏高|血压高)", raw):
            return "用户提到血压有点高"
        if re.search(r"(平时|最近|经常|容易|总是).{0,8}头晕", raw):
            return "用户平时容易头晕"
        return ""

    @staticmethod
    def _extract_routine(clause: str) -> str:
        if any(token in clause for token in ("喜欢", "爱听", "常听", "讨厌", "不喜欢", "平时喜欢", "比较喜欢")):
            return ""
        if re.search(
            r"^(?:我)?(?:每天|平时|一般|通常|经常)(?:早上|上午|中午|下午|晚上)?[零一二三四五六七八九十两\d点半:：时分]{0,12}.*(?:吃药|吃降压药|量血压|散步|锻炼|睡觉|起床)$",
            clause,
        ):
            normalized = re.sub(r"^我", "", clause).strip()
            return normalized
        if re.search(
            r"^(?:我)?(?:每天|平时|一般|通常|经常)(?:早上|上午|中午|下午|晚上)?[零一二三四五六七八九十两\d点半:：时分]{0,12}(?:都要|要)?(?:送|接).{1,8}(?:上学|放学)$",
            clause,
        ):
            normalized = re.sub(r"^我", "", clause).strip()
            normalized = normalized.replace("都要", "")
            normalized = normalized.replace("要送", "送").replace("要接", "接")
            normalized = normalized.replace("我妹妹", "妹妹").replace("她", "妹妹")
            return normalized
        return ""

    @staticmethod
    def _extract_preferences(clause: str) -> List[tuple[str, float, float]]:
        results: List[tuple[str, float, float]] = []
        raw = normalize_memory_text(clause)

        pos = re.search(r"^(?:我|咱|俺|也|还)?(?P<prefix>平时|平常|一般|通常|比较|更|很|挺|蛮|特别)?(?P<verb>喜欢|爱|爱听|常听|常看)(?P<body>[^。！？\n]{1,40})$", raw)
        if pos:
            prefix = pos.group("prefix") or ""
            body = _normalize_preference_item(pos.group("body") or "")
            if body:
                if prefix in {"比较", "更", "很", "挺", "蛮", "特别"}:
                    results.append((f"用户比较喜欢{body}", 0.82, 0.9))
                else:
                    results.append((f"用户喜欢{body}", 0.82, 0.9))

        neg = re.search(r"^(?:我|咱|俺|也|还)?(?P<prefix>不太|不|很不|特别不)(?P<verb>喜欢|爱|爱听|常听|常看)(?P<body>[^。！？\n]{1,40})$", raw)
        if neg:
            prefix = neg.group("prefix") or ""
            body = _normalize_preference_item(neg.group("body") or "")
            if body:
                if prefix == "不太":
                    results.append((f"用户不太喜欢{body}", 0.82, 0.9))
                else:
                    results.append((f"用户不喜欢{body}", 0.82, 0.9))

        dislike = re.search(r"^(?:我|咱|俺|也|还)?(?:讨厌|很讨厌|特别讨厌)(?P<body>[^。！？\n]{1,40})$", raw)
        if dislike:
            body = _normalize_preference_item(dislike.group("body") or "")
            if body:
                results.append((f"用户不喜欢{body}", 0.82, 0.9))

        return results

    @staticmethod
    def _extract_goal(clause: str) -> str:
        match = re.search(r"^我(?:想|希望|准备|打算|计划)(.{2,24})$", clause)
        if not match:
            return ""
        goal = match.group(1).strip()
        if any(word in goal for word in ("知道", "问", "看看", "查一下")):
            return ""
        return f"用户长期目标是{goal}"

    @staticmethod
    def _extract_common_place(clause: str) -> str:
        match = re.search(r"^我(?:经常|常常|平时常|总爱)去([A-Za-z\u4e00-\u9fff]{2,20})$", clause)
        if not match:
            return ""
        return f"用户常去{match.group(1).strip()}"

    @staticmethod
    def _extract_reminder_preference(clause: str) -> str:
        match = re.search(r"^我(?:喜欢|希望|最好)你?(提前.{1,12})提醒我", clause)
        if match:
            return f"用户提醒偏好是{match.group(1).strip()}提醒"
        if "提醒我吃药" in clause:
            return "用户需要吃药提醒"
        return ""

    @staticmethod
    def _extract_style_preference(clause: str) -> str:
        if re.search(r"(说慢一点|说慢点|慢慢说)", clause):
            return "用户偏好机器人说话慢一点"
        if re.search(r"(不要太正式|别太正式)", clause):
            return "用户偏好机器人说话不要太正式"
        if re.search(r"(用四川话|用四川方言)", clause):
            return "用户偏好机器人使用四川话风格交流"
        if re.search(r"(简短一点|说短一点|别太啰嗦)", clause):
            return "用户偏好机器人回答简短一些"
        return ""
