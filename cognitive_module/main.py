"""聊天机器人主 API：LangGraph 编排、Bocha 检索、情绪（仅内部）、对接 ASR/LLM。"""
from __future__ import annotations

import concurrent.futures
import base64
import hashlib
import io
import json
import logging
import operator
import os
import queue
import shutil
import socket
import re
import subprocess
import threading
import time
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from uuid import uuid4
from zoneinfo import ZoneInfo
from typing import Annotated, Any, Dict, Iterator, List, Mapping, NamedTuple, Optional, Protocol, Tuple, TypedDict

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.graph import END, StateGraph
try:
    from mem0 import Memory  # type: ignore
except Exception:
    Memory = None
try:
    # Runtime memory backend builder. The concrete algorithm is selected by
    # MEMORY_BACKEND in .env / environment, so the main chat graph and the
    # MemoryManager facade stay on the same backend.
    from memory.memory_manager import build_configured_memory_service as RedisLocalMem0Service
except Exception:
    RedisLocalMem0Service = None  # type: ignore
try:
    from memory.memory_extractor import MemoryExtractor
except Exception:
    MemoryExtractor = None  # type: ignore
try:
    from cognitive_module.streaming_text_queue import TextSegmentQueue
except Exception:
    from streaming_text_queue import TextSegmentQueue
try:
    from tools.clean_memories import select_cleanup_candidates
except Exception:
    select_cleanup_candidates = None  # type: ignore
try:
    from cognitive_module.utterance_aggregator import UtteranceAggregator
except Exception:
    from utterance_aggregator import UtteranceAggregator
try:
    from tools.reminder_background import ReminderBackgroundScheduler
    from tools.reminder_tool import ReminderTool, looks_like_reminder_tool_request
except Exception:
    ReminderBackgroundScheduler = None  # type: ignore
    ReminderTool = None  # type: ignore
    looks_like_reminder_tool_request = None  # type: ignore
try:
    from tools.units import UnitsAnomalyDetector as SensorUnitsAnomalyDetector
except Exception:
    SensorUnitsAnomalyDetector = None  # type: ignore
try:
    from tools.search_web import search_web as _tavily_search_web
except Exception:
    from search_web import search_web as _tavily_search_web
try:
    from cognitive_module.notification import send_message
except Exception:
    from notification import send_message
try:
    from cognitive_module.frontend_state import (
        ERROR_CODES,
        FRONTEND_STATES,
        frontend_state_event,
        redact_payload,
        redact_text,
        state_for_stream_event,
    )
except Exception:
    from frontend_state import (
        ERROR_CODES,
        FRONTEND_STATES,
        frontend_state_event,
        redact_payload,
        redact_text,
        state_for_stream_event,
    )

try:
    from opencc import OpenCC  # type: ignore
except Exception:
    OpenCC = None  # type: ignore

_OPENCC_T2S = None
if OpenCC is not None:
    try:
        _OPENCC_T2S = OpenCC('t2s')
    except Exception:
        _OPENCC_T2S = None

_TRADITIONAL_TO_SIMPLIFIED = str.maketrans({
    '佔': '占', '來': '来', '侖': '仑', '侶': '侣', '係': '系', '個': '个', '們': '们',
    '偉': '伟', '側': '侧', '偵': '侦', '備': '备', '傳': '传', '傑': '杰', '傘': '伞',
    '傢': '家', '債': '债', '傷': '伤', '僅': '仅', '僑': '侨', '價': '价', '儀': '仪',
    '億': '亿', '儉': '俭', '優': '优', '儲': '储', '兒': '儿', '內': '内', '兩': '两',
    '冊': '册', '凍': '冻', '凜': '凛', '別': '别', '刪': '删', '則': '则', '剛': '刚',
    '創': '创', '劃': '划', '劇': '剧', '劉': '刘', '劍': '剑', '劑': '剂', '勁': '劲',
    '動': '动', '務': '务', '勝': '胜', '勞': '劳', '勢': '势', '勵': '励', '勸': '劝',
    '區': '区', '協': '协', '卻': '却', '參': '参', '叢': '丛', '吳': '吴', '員': '员',
    '問': '问', '啓': '启', '啟': '启', '喚': '唤', '喪': '丧', '喬': '乔', '單': '单',
    '嗎': '吗', '嘗': '尝', '嘩': '哗', '嘮': '唠', '噴': '喷', '嚴': '严', '國': '国',
    '圍': '围', '園': '园', '圓': '圆', '圖': '图', '團': '团', '壓': '压', '壞': '坏',
    '壘': '垒', '壯': '壮', '壺': '壶', '壽': '寿', '夠': '够', '夢': '梦', '夾': '夹',
    '奧': '奥', '奪': '夺', '奮': '奋', '娛': '娱', '婦': '妇', '媽': '妈', '學': '学',
    '孫': '孙', '實': '实', '寧': '宁', '審': '审', '寫': '写', '寬': '宽', '寶': '宝',
    '將': '将', '專': '专', '尋': '寻', '對': '对', '導': '导', '屆': '届', '層': '层',
    '屬': '属', '峽': '峡', '崗': '岗', '嶺': '岭', '幀': '帧', '帥': '帅', '師': '师',
    '帳': '帐', '帶': '带', '幫': '帮', '幹': '干', '幾': '几', '庫': '库', '廁': '厕',
    '廂': '厢', '廈': '厦', '廚': '厨', '廟': '庙', '廠': '厂', '廢': '废', '廣': '广',
    '廳': '厅', '張': '张', '強': '强', '彈': '弹', '彎': '弯', '彙': '汇', '後': '后',
    '徑': '径', '從': '从', '復': '复', '徵': '征', '徹': '彻', '恆': '恒', '悅': '悦',
    '悶': '闷', '惡': '恶', '惱': '恼', '愛': '爱', '態': '态', '慘': '惨', '慣': '惯',
    '慶': '庆', '憂': '忧', '憑': '凭', '憤': '愤', '憶': '忆', '應': '应', '懷': '怀',
    '懸': '悬', '懼': '惧', '戀': '恋', '戰': '战', '戲': '戏', '戶': '户', '掃': '扫',
    '掙': '挣', '掛': '挂', '採': '采', '揚': '扬', '換': '换', '揮': '挥', '損': '损',
    '搖': '摇', '搶': '抢', '擔': '担', '據': '据', '擠': '挤', '擬': '拟', '擴': '扩',
    '擺': '摆', '攜': '携', '攝': '摄', '攤': '摊', '敗': '败', '敘': '叙', '敵': '敌',
    '數': '数', '斷': '断', '於': '于', '時': '时', '暈': '晕', '暫': '暂', '曆': '历',
    '曉': '晓', '曠': '旷', '書': '书', '會': '会', '東': '东', '條': '条', '棟': '栋',
    '業': '业', '極': '极', '構': '构', '樂': '乐', '樓': '楼', '標': '标', '樣': '样',
    '樹': '树', '橋': '桥', '機': '机', '檢': '检', '檔': '档', '權': '权', '歐': '欧',
    '歡': '欢', '歲': '岁', '歷': '历', '歸': '归', '殘': '残', '毀': '毁', '氣': '气',
    '決': '决', '沒': '没', '沖': '冲', '況': '况', '淨': '净', '淚': '泪', '淵': '渊',
    '淺': '浅', '減': '减', '湯': '汤', '準': '准', '溫': '温', '滅': '灭', '滯': '滞',
    '滲': '渗', '滾': '滚', '滿': '满', '漁': '渔', '漢': '汉', '漸': '渐', '漿': '浆',
    '潛': '潜', '潤': '润', '潰': '溃', '澀': '涩', '潔': '洁', '澆': '浇', '澤': '泽',
    '澱': '淀', '濁': '浊', '濃': '浓', '濕': '湿', '濟': '济', '濤': '涛', '濫': '滥',
    '瀏': '浏', '瀕': '濒', '瀘': '泸', '瀟': '潇', '瀾': '澜', '灑': '洒', '灣': '湾',
    '災': '灾', '為': '为', '烏': '乌', '無': '无', '煉': '炼', '煒': '炜', '煙': '烟',
    '煩': '烦', '熱': '热', '燈': '灯', '燒': '烧', '營': '营', '燦': '灿', '燭': '烛',
    '爭': '争', '爲': '为', '爺': '爷', '牆': '墙', '牽': '牵', '犧': '牺', '狀': '状',
    '猶': '犹', '獄': '狱', '獎': '奖', '獨': '独', '獲': '获', '獸': '兽', '現': '现',
    '琺': '珐', '瑪': '玛', '環': '环', '瓊': '琼', '產': '产', '甦': '苏', '畫': '画',
    '異': '异', '當': '当', '疇': '畴', '疊': '叠', '痠': '酸', '瘋': '疯', '療': '疗',
    '癥': '症', '發': '发', '盜': '盗', '盞': '盏', '盡': '尽', '監': '监', '盤': '盘',
    '盧': '卢', '眾': '众', '著': '着', '睏': '困', '瞭': '了', '矇': '蒙', '礎': '础',
    '禮': '礼', '禦': '御', '禪': '禅', '離': '离', '種': '种', '稱': '称', '穩': '稳',
    '窩': '窝', '窪': '洼', '窮': '穷', '竄': '窜', '競': '竞', '筆': '笔', '筍': '笋',
    '節': '节', '範': '范', '築': '筑', '篩': '筛', '簡': '简', '簽': '签', '籃': '篮',
    '籌': '筹', '籍': '籍', '類': '类', '糧': '粮', '糾': '纠', '紀': '纪', '約': '约',
    '紅': '红', '紋': '纹', '納': '纳', '紐': '纽', '純': '纯', '紙': '纸', '級': '级',
    '紛': '纷', '紡': '纺', '索': '索', '緊': '紧', '線': '线', '練': '练', '緻': '致',
    '縣': '县', '總': '总', '績': '绩', '繪': '绘', '繼': '继', '續': '续', '纏': '缠',
    '纖': '纤', '罰': '罚', '罷': '罢', '羅': '罗', '羆': '罴', '羈': '羁', '義': '义',
    '習': '习', '翹': '翘', '聖': '圣', '職': '职', '聞': '闻', '聯': '联', '聰': '聪', '聲': '声',
    '聽': '听', '肅': '肃', '脅': '胁', '脈': '脉', '脫': '脱', '腦': '脑', '腳': '脚',
    '腫': '肿', '膚': '肤', '膠': '胶', '膽': '胆', '臉': '脸', '臟': '脏', '臺': '台',
    '與': '与', '興': '兴', '舉': '举', '舊': '旧', '艦': '舰', '艱': '艰', '藝': '艺',
    '節': '节', '莊': '庄', '華': '华', '萬': '万', '葉': '叶', '著': '着', '蒐': '搜',
    '蒼': '苍', '蓋': '盖', '蓮': '莲', '蔣': '蒋', '蔥': '葱', '蔭': '荫', '蕭': '萧',
    '薩': '萨', '藍': '蓝', '藥': '药', '蘇': '苏', '處': '处', '虛': '虚', '號': '号',
    '虧': '亏', '蟲': '虫', '蟻': '蚁', '蠟': '蜡', '蠻': '蛮', '衆': '众', '術': '术',
    '衛': '卫', '衝': '冲', '補': '补', '裝': '装', '製': '制', '複': '复', '褲': '裤',
    '見': '见', '規': '规', '視': '视', '覺': '觉', '覽': '览', '觀': '观', '觸': '触',
    '訂': '订', '計': '计', '訊': '讯', '訓': '训', '託': '托', '記': '记', '訛': '讹',
    '訝': '讶', '訟': '讼', '訣': '诀', '許': '许', '設': '设', '訪': '访', '註': '注',
    '詐': '诈', '詔': '诏', '評': '评', '詞': '词', '試': '试', '詩': '诗', '該': '该',
    '詳': '详', '誇': '夸', '誌': '志', '認': '认', '語': '语', '誠': '诚', '誤': '误',
    '說': '说', '誰': '谁', '課': '课', '調': '调', '談': '谈', '請': '请', '諒': '谅',
    '論': '论', '諮': '咨', '諾': '诺', '謀': '谋', '謊': '谎', '謎': '谜', '謠': '谣',
    '講': '讲', '謝': '谢', '謹': '谨', '識': '识', '譜': '谱', '警': '警', '譯': '译',
    '議': '议', '護': '护', '讀': '读', '變': '变', '讓': '让', '讚': '赞', '谷': '谷',
    '豐': '丰', '貝': '贝', '貞': '贞', '負': '负', '財': '财', '責': '责', '貢': '贡',
    '貧': '贫', '貨': '货', '販': '贩', '貪': '贪', '貫': '贯', '責': '责', '貯': '贮',
    '貴': '贵', '買': '买', '費': '费', '賀': '贺', '賁': '贲', '賈': '贾', '資': '资',
    '賊': '贼', '賓': '宾', '賞': '赏', '賠': '赔', '賢': '贤', '賣': '卖', '賤': '贱',
    '質': '质', '賬': '账', '賽': '赛', '贊': '赞', '贏': '赢', '趙': '赵', '趕': '赶',
    '趨': '趋', '跡': '迹', '踐': '践', '蹤': '踪', '車': '车', '軌': '轨', '軍': '军',
    '軟': '软', '較': '较', '輔': '辅', '輕': '轻', '輛': '辆', '輝': '辉', '輩': '辈',
    '輪': '轮', '輸': '输', '辦': '办', '辭': '辞', '農': '农', '迴': '回', '這': '这',
    '連': '连', '週': '周', '進': '进', '遊': '游', '運': '运', '過': '过', '達': '达',
    '違': '违', '遙': '遥', '遞': '递', '遠': '远', '適': '适', '遲': '迟', '遷': '迁',
    '選': '选', '遺': '遗', '遼': '辽', '邁': '迈', '還': '还', '邊': '边', '郵': '邮',
    '鄉': '乡', '鄭': '郑', '鄰': '邻', '醫': '医', '醬': '酱', '釋': '释', '針': '针',
    '鈴': '铃', '銀': '银', '銅': '铜', '銷': '销', '鋁': '铝', '鋒': '锋', '錄': '录',
    '錢': '钱', '錦': '锦', '錯': '错', '鍋': '锅', '鍵': '键', '鍾': '钟', '鎖': '锁',
    '鎮': '镇', '鏡': '镜', '鐘': '钟', '鐵': '铁', '鑑': '鉴', '長': '长', '門': '门',
    '閃': '闪', '閉': '闭', '開': '开', '閒': '闲', '間': '间', '閔': '闵', '閣': '阁',
    '閤': '合', '閥': '阀', '閨': '闺', '閩': '闽', '閫': '阃', '閬': '阆', '閭': '闾',
    '閱': '阅', '闆': '板', '闊': '阔', '闌': '阑', '關': '关', '闡': '阐', '隊': '队',
    '陽': '阳', '陰': '阴', '陣': '阵', '階': '阶', '際': '际', '險': '险', '隱': '隐',
    '難': '难', '雲': '云', '電': '电', '靈': '灵', '靜': '静', '頁': '页', '頂': '顶',
    '項': '项', '順': '顺', '須': '须', '預': '预', '頑': '顽', '頒': '颁', '頓': '顿',
    '頗': '颇', '領': '领', '頭': '头', '頰': '颊', '頻': '频', '題': '题', '顏': '颜',
    '願': '愿', '類': '类', '顯': '显', '風': '风', '颱': '台', '飛': '飞', '飯': '饭',
    '飽': '饱', '養': '养', '餓': '饿', '館': '馆', '饋': '馈', '馬': '马', '駐': '驻',
    '駕': '驾', '駛': '驶', '騎': '骑', '騙': '骗', '騰': '腾', '驅': '驱', '驚': '惊',
    '體': '体', '髮': '发', '鬆': '松', '鬧': '闹', '魚': '鱼', '鮮': '鲜', '鳥': '鸟',
    '鳴': '鸣', '鹽': '盐', '麗': '丽', '麥': '麦', '黃': '黄', '點': '点', '黨': '党',
    '齊': '齐', '齡': '龄', '齣': '出', '齒': '齿', '龍': '龙', '龜': '龟',
})


def _to_simplified_chinese(text: Any) -> str:
    """Normalize assistant-facing text to Simplified Chinese before returning to UI."""
    if text is None:
        return ''
    value = str(text)
    if not value:
        return value
    if _OPENCC_T2S is not None:
        try:
            return _OPENCC_T2S.convert(value)
        except Exception:
            pass
    return value.translate(_TRADITIONAL_TO_SIMPLIFIED)


def _looks_english_dominant(text: str) -> bool:
    """Detect accidental English answers while allowing URLs and short names."""
    value = str(text or '')
    latin_letters = len(re.findall(r'[A-Za-z]', value))
    cjk_chars = len(re.findall(r'[\u4e00-\u9fff]', value))
    latin_words = re.findall(r'\b[A-Za-z]{2,}\b', value)
    if latin_letters < 18 or len(latin_words) < 3:
        return False
    return latin_letters > max(24, cjk_chars * 2)


def _memory_or_reminder_fallback_text(state: Optional[Mapping[str, Any]], user_text: str) -> str:
    state = state or {}
    intent = str(state.get('intent') or '').strip()
    slots = state.get('slots') if isinstance(state.get('slots'), Mapping) else {}
    tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), Mapping) else {}
    reminder_text = str(
        slots.get('reminder_content')
        or tool_results.get('message_hint')
        or tool_results.get('result')
        or ''
    ).strip()
    clean_user = re.sub(r'\s+', ' ', str(user_text or state.get('user_text') or '')).strip(' ，。！？!?,.;；')
    clean_user = re.sub(r'^(请你|请|麻烦你)?(记住|记得|帮我记一下|帮我记住)[，,：: ]*', '', clean_user).strip()
    if intent == 'reminder_create' or str(tool_results.get('action_type') or '') == 'mcp_reminder':
        content = reminder_text or clean_user or '这个提醒'
        return f'要得，我给您记到：{content}。'
    if intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'} or state.get('memory_candidate'):
        content = clean_user or '您刚才说的这个事情'
        return f'要得，我给您记到咯：{content}。'
    return '要得，我已经收到，会接着帮您处理这个事。'


def _apply_sichuan_output_tone(text: str, state: Optional[Mapping[str, Any]] = None) -> str:
    """Keep the final answer Chinese-first with a light Sichuan spoken tone."""
    value = _to_simplified_chinese(text).strip()
    if not value:
        return value
    state = state or {}
    risk = str(state.get('risk_level') or '').lower()
    intent = str(state.get('intent') or '').strip()
    tool_payload = state.get('tool_results') if isinstance(state.get('tool_results'), Mapping) else state.get('mcp_result')
    tool_type = str(state.get('tool_type') or ((tool_payload or {}).get('tool_type') if isinstance(tool_payload, Mapping) else '') or '')
    if any(marker in value for marker in ('要得', '莫慌', '晓得', '记到', '巴适')):
        return value
    if tool_type in {'tavily_search', 'bocha_search'}:
        return value
    if risk in {'high', 'critical', 'emergency'} or intent == 'health_emergency':
        return value
    taskish_intents = {'reminder_create', 'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'}
    if intent not in taskish_intents:
        return value
    if value.startswith('好的，'):
        return '要得，' + value[3:]
    if value.startswith('好的。'):
        return '要得。' + value[3:]
    if len(value) <= 160:
        return f'要得，{value}'
    return value


def _ensure_assistant_output_style(
    text: Any,
    state: Optional[Mapping[str, Any]] = None,
    user_text: str = '',
) -> str:
    """Final guardrail: simplified Chinese, no accidental English answer, light Sichuan tone."""
    value = _to_simplified_chinese(text).strip()
    if _looks_english_dominant(value):
        logger.warning(
            'assistant response looked English-dominant; applying Chinese fallback intent=%s preview=%s',
            (state or {}).get('intent') if isinstance(state, Mapping) else '',
            value[:120],
        )
        value = _memory_or_reminder_fallback_text(state, user_text)
    return _apply_sichuan_output_tone(value, state)

def _runtime_path(primary: str, fallback: str) -> Path:
    for raw in (primary, fallback):
        path = Path(raw)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            return path
        except Exception:
            continue
    path = Path(fallback)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


LOG_PATH = _runtime_path('/app/logs/chat_api.log', '/tmp/chatrobot/logs/chat_api.log')
SEARCH_LOG_PATH = _runtime_path('/app/logs/search_pipeline.log', '/tmp/chatrobot/logs/search_pipeline.log')
NODE_TIMING_LOG_PATH = _runtime_path('/app/logs/node_timing.log', '/tmp/chatrobot/logs/node_timing.log')
MEMORY_RETRIEVAL_LOG_PATH = _runtime_path('/app/logs/memory_retrieval.log', '/tmp/chatrobot/logs/memory_retrieval.log')
FINAL_RESPONSE_PROMPT_LOG_PATH = _runtime_path('/app/logs/final_response_prompt.log', '/tmp/chatrobot/logs/final_response_prompt.log')
STATUS_PATH = _runtime_path('/app/runtime/service_status.json', '/tmp/chatrobot/runtime/service_status.json')

logger = logging.getLogger('chat_api')
logger.setLevel(logging.INFO)


class LastNFileHandler(logging.FileHandler):
    """仅保留文件末尾最近 N 条日志记录。"""

    def __init__(self, filename: Path, n: int = 3, **kwargs):
        self._keep_n = max(1, n)
        super().__init__(filename, **kwargs)

    def emit(self, record):
        super().emit(record)
        try:
            self.flush()
            with open(self.baseFilename, 'r+', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) > self._keep_n:
                    f.seek(0)
                    f.truncate()
                    f.writelines(lines[-self._keep_n :])
        except Exception:
            pass


if not logger.handlers:
    fh = LastNFileHandler(LOG_PATH, n=3, mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(sh)

LLM_URL = os.getenv('LLM_SERVICE_URL', 'http://llm_service:8000')
LLM_RESPONSE_MAX_CHARS = max(40, int(os.getenv('LLM_RESPONSE_MAX_CHARS', '120')))
LLM_RESPONSE_MAX_SENTENCES = max(1, min(8, int(os.getenv('LLM_RESPONSE_MAX_SENTENCES', '3'))))
UTTERANCE_AGGREGATION_ENABLED = os.getenv('UTTERANCE_AGGREGATION_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
UTTERANCE_AGGREGATION_MAX_SEGMENTS = max(1, min(20, int(os.getenv('UTTERANCE_AGGREGATION_MAX_SEGMENTS', '10'))))
UTTERANCE_AGGREGATION_HISTORY_TURNS = max(0, min(20, int(os.getenv('UTTERANCE_AGGREGATION_HISTORY_TURNS', '10'))))
UTTERANCE_AGGREGATION_PENDING_EXPIRES_MS = max(500, int(os.getenv('UTTERANCE_AGGREGATION_PENDING_EXPIRES_MS', '3000')))
UTTERANCE_AGGREGATION_LLM_TIMEOUT_SEC = max(1, min(30, int(os.getenv('UTTERANCE_AGGREGATION_LLM_TIMEOUT_SEC', '2'))))
ASR_URL = os.getenv('ASR_SERVICE_URL', 'http://speech_service:8001')
SPEECH_SERVICE_URL = os.getenv('SPEECH_SERVICE_URL', ASR_URL).strip().rstrip('/')
VISION_SERVICE_URL = os.getenv('VISION_SERVICE_URL', 'http://vision_service:8003').strip().rstrip('/')
TTS_SAMPLE_RATE = max(8000, int(os.getenv('TTS_SAMPLE_RATE', '24000')))
TTS_STREAM_CHUNK_SIZE = max(1024, int(os.getenv('TTS_STREAM_CHUNK_SIZE', '8192')))
TTS_SEGMENT_MIN_CHARS = max(1, int(os.getenv('TTS_SEGMENT_MIN_CHARS', '12')))
TTS_SEGMENT_MAX_CHARS = max(12, int(os.getenv('TTS_SEGMENT_MAX_CHARS', '120')))
TTS_ENABLED = os.getenv('TTS_ENABLED', os.getenv('CHATROBOT_TTS_ENABLED', '1')).strip().lower() in ('1', 'true', 'yes', 'on', '开')
TTS_STREAM_ENABLED = TTS_ENABLED and os.getenv('TTS_STREAM_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
TTS_REALTIME_STREAM_ENABLED = TTS_STREAM_ENABLED and os.getenv('TTS_REALTIME_STREAM_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
DASHSCOPE_TTS_VC_REALTIME_MODEL = os.getenv('DASHSCOPE_TTS_VC_REALTIME_MODEL', 'qwen3-tts-vc-realtime-2026-01-15').strip() or 'qwen3-tts-vc-realtime-2026-01-15'
ENABLE_TTS_CACHE = os.getenv('ENABLE_TTS_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_CACHE_MAX_ITEMS = max(8, min(1024, int(os.getenv('TTS_CACHE_MAX_ITEMS', '128'))))
TTS_SPEAK_SUMMARY_ONLY = os.getenv('TTS_SPEAK_SUMMARY_ONLY', '0').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_SPEAK_MAX_CHARS = max(80, min(1200, int(os.getenv('TTS_SPEAK_MAX_CHARS', '1000'))))
ENABLE_TTS_QUICK_ACK = TTS_ENABLED and os.getenv('ENABLE_TTS_QUICK_ACK', '0').strip().lower() in ('1', 'true', 'yes', 'on', '开')
TTS_QUICK_ACK_USE_CACHE = os.getenv('TTS_QUICK_ACK_USE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_QUICK_ACK_REALTIME_ENABLED = os.getenv('TTS_QUICK_ACK_REALTIME_ENABLED', '0').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_QUICK_ACK_MAX_CHARS = max(4, min(20, int(os.getenv('TTS_QUICK_ACK_MAX_CHARS', '20'))))
TTS_QUICK_ACK_EMOTION = (os.getenv('TTS_QUICK_ACK_EMOTION', 'neutral').strip() or 'neutral')
TTS_PARALLEL_SEGMENTS = max(1, min(8, int(os.getenv('TTS_PARALLEL_SEGMENTS', '3'))))
VOICE_CLONE_ENABLED = TTS_ENABLED and os.getenv('VOICE_CLONE_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
ENABLE_VOICE_PROFILE_CACHE = os.getenv('ENABLE_VOICE_PROFILE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
VOICE_PROFILE_CACHE_MAX_ITEMS = max(1, min(128, int(os.getenv('VOICE_PROFILE_CACHE_MAX_ITEMS', '32'))))
VOICE_CLONE_DIR = Path(os.getenv('VOICE_CLONE_DIR', '/app/data/voice_clone'))
MAX_REFERENCE_AUDIO_SIZE_MB = max(1, int(os.getenv('MAX_REFERENCE_AUDIO_SIZE_MB', '20')))
MAX_REFERENCE_AUDIO_DURATION_SEC = max(3.0, float(os.getenv('MAX_REFERENCE_AUDIO_DURATION_SEC', '30')))
VOICE_CLONE_NATIVE_EXTS = {'.wav', '.mp3', '.flac', '.m4a'}
VOICE_CLONE_TRANSCODE_EXTS = {'.webm', '.ogg', '.mp4'}
VOICE_CLONE_EXTS = VOICE_CLONE_NATIVE_EXTS | VOICE_CLONE_TRANSCODE_EXTS
DIGITAL_HUMAN_FACE_DIR = Path(os.getenv('DIGITAL_HUMAN_FACE_DIR', '/app/digital_human_faces'))
MAX_DIGITAL_HUMAN_FACE_SIZE_MB = max(1, int(os.getenv('MAX_DIGITAL_HUMAN_FACE_SIZE_MB', '8')))
DIGITAL_HUMAN_FACE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}
# 假设 SenseVoice 情绪识别也将部署在 speech_service 容器中
SENSEVOICE_EMOTION_URL = os.getenv('SENSEVOICE_EMOTION_URL', 'http://speech_service:8001').strip().rstrip('/')
try:
    SENSEVOICE_EMOTION_TIMEOUT = max(5, int(os.getenv('SENSEVOICE_EMOTION_TIMEOUT', '120')))
except ValueError:
    SENSEVOICE_EMOTION_TIMEOUT = 120
# true：ASR 与 SenseVoice 情绪并行 HTTP（流程图对齐）；false：先 ASR 后情绪，显存紧张时优先 ASR 线路
CHAT_AUDIO_ASR_EMOTION_PARALLEL = os.getenv('CHAT_AUDIO_ASR_EMOTION_PARALLEL', '1').strip().lower() in (
    '1',
    'true',
    'yes',
    'on',
)
BOCHA_API_KEY = os.getenv('BOCHA_API_KEY', '').strip()
BOCHA_MAX_RESULTS = max(1, min(10, int(os.getenv('BOCHA_MAX_RESULTS', os.getenv('TAVILY_MAX_RESULTS', '3')))))
BOCHA_HTTP_TIMEOUT = max(5, int(os.getenv('BOCHA_HTTP_TIMEOUT', os.getenv('TAVILY_HTTP_TIMEOUT', '20'))))
TAVILY_API_KEY = BOCHA_API_KEY
TAVILY_SEARCH_DEPTH = 'basic'
TAVILY_MAX_RESULTS = BOCHA_MAX_RESULTS
TAVILY_HTTP_TIMEOUT = BOCHA_HTTP_TIMEOUT
TAVILY_RETRY_ATTEMPTS = max(1, min(5, int(os.getenv('TAVILY_RETRY_ATTEMPTS', '3'))))
TAVILY_RETRY_BACKOFF_SECONDS = max(0.0, min(3.0, float(os.getenv('TAVILY_RETRY_BACKOFF_SECONDS', '0.4'))))
MCP_CONTENT_SEARCH_ENABLED = os.getenv('MCP_CONTENT_SEARCH_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on')
WEATHER_CACHE_ENABLED = os.getenv('WEATHER_CACHE_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on')
WEATHER_CACHE_PATH = _runtime_path('/app/runtime/weather_cache.json', '/tmp/chatrobot/runtime/weather_cache.json')
WEATHER_CACHE_TTL_SECONDS = max(300, int(os.getenv('WEATHER_CACHE_TTL_SECONDS', str(30 * 60))))
WEATHER_API_TIMEOUT = max(2, min(15, int(os.getenv('WEATHER_API_TIMEOUT', '5'))))
WEATHER_PREFETCH_CITIES = [
    it.strip()
    for it in os.getenv('WEATHER_PREFETCH_CITIES', os.getenv('DEFAULT_CITY', '上海')).split(',')
    if it.strip()
]
MEM0_WRITE_ASYNC = os.getenv('MEM0_WRITE_ASYNC', '1').strip().lower() in ('1', 'true', 'yes', 'on')
MEMORY_CLEANUP_ENABLED = os.getenv('MEMORY_CLEANUP_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on')
MEMORY_CLEANUP_DELETE_CONFLICTS = os.getenv('MEMORY_CLEANUP_DELETE_CONFLICTS', '0').strip().lower() in ('1', 'true', 'yes', 'on')
DIGITAL_HUMAN_CLIENT_ENABLED = os.getenv('DIGITAL_HUMAN_CLIENT_ENABLED', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def _normalize_digital_human_2d(value: str | None, fallback: str = 'flashhead_2d') -> str:
    raw = str(value or '').strip()
    key = raw.lower().replace('-', '_').replace(' ', '_')
    aliases = {
        'flashhead': 'flashhead_2d',
        'flashhead_2d': 'flashhead_2d',
        'soulx_flashhead': 'flashhead_2d',
        'soulx_flashhead_2d': 'flashhead_2d',
        '2d_clone': 'flashhead_2d',
        'musetalk': 'musetalk',
        'musetalk_v15': 'musetalk',
        'realtime_2d': 'musetalk',
        'mock': 'mock',
        'none': 'none',
        'off': 'none',
        'disabled': 'none',
    }
    return aliases.get(key) or str(fallback or 'flashhead_2d').strip() or 'flashhead_2d'


def _json_env(name: str, default: Any) -> Any:
    raw = os.getenv(name, '').strip()
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        logger.warning('invalid json env ignored name=%s', name)
        return default


DIGITAL_HUMAN_MODE = _normalize_digital_human_2d(
    os.getenv('DIGITAL_HUMAN_2D'),
    os.getenv('DIGITAL_HUMAN_MODE', 'flashhead_2d'),
)
DIGITAL_HUMAN_STREAM_MODE = os.getenv('DIGITAL_HUMAN_STREAM_MODE', 'flashhead_frames').strip().lower() or 'flashhead_frames'
DIGITAL_HUMAN_WEBRTC_ICE_SERVERS = _json_env('DIGITAL_HUMAN_WEBRTC_ICE_SERVERS', [])
DIGITAL_HUMAN_2D_ENABLED = os.getenv(
    'DIGITAL_HUMAN_2D_ENABLED',
    '1' if DIGITAL_HUMAN_CLIENT_ENABLED else '0',
).strip().lower() in ('1', 'true', 'yes', 'on')
DIGITAL_HUMAN_2D_SEGMENT_MODE = DIGITAL_HUMAN_2D_ENABLED and os.getenv(
    'DIGITAL_HUMAN_2D_SEGMENT_MODE',
    '1',
).strip().lower() in ('1', 'true', 'yes', 'on')
DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO = os.getenv(
    'DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO',
    '1',
).strip().lower() in ('1', 'true', 'yes', 'on')
try:
    DIGITAL_HUMAN_2D_MAX_CONCURRENT_SEGMENTS = max(
        1,
        min(4, int(os.getenv('DIGITAL_HUMAN_2D_MAX_CONCURRENT_SEGMENTS', '1'))),
    )
except ValueError:
    DIGITAL_HUMAN_2D_MAX_CONCURRENT_SEGMENTS = 1
try:
    MEMORY_CLEANUP_MAX_SCAN = max(10, min(5000, int(os.getenv('MEMORY_CLEANUP_MAX_SCAN', '200'))))
except ValueError:
    MEMORY_CLEANUP_MAX_SCAN = 200
try:
    MEMORY_CLEANUP_MAX_DELETE = max(1, min(200, int(os.getenv('MEMORY_CLEANUP_MAX_DELETE', '20'))))
except ValueError:
    MEMORY_CLEANUP_MAX_DELETE = 20
try:
    DIGITAL_HUMAN_CLIENT_TIMEOUT = max(3, min(7200, int(os.getenv('DIGITAL_HUMAN_CLIENT_TIMEOUT', '60'))))
except ValueError:
    DIGITAL_HUMAN_CLIENT_TIMEOUT = 60
try:
    DIGITAL_HUMAN_FLASHHEAD_TIMEOUT = max(
        DIGITAL_HUMAN_CLIENT_TIMEOUT,
        min(7200, int(os.getenv('DIGITAL_HUMAN_FLASHHEAD_TIMEOUT', '1800'))),
    )
except ValueError:
    DIGITAL_HUMAN_FLASHHEAD_TIMEOUT = max(DIGITAL_HUMAN_CLIENT_TIMEOUT, 1800)
DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM = os.getenv(
    'DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM',
    '1',
).strip().lower() in ('1', 'true', 'yes', 'on')
try:
    DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = max(
        300,
        min(10000, int(os.getenv('DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS', '300'))),
    )
except ValueError:
    DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS = 300
try:
    DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = max(
        500,
        min(15000, int(os.getenv('DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS', '1800'))),
    )
except ValueError:
    DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS = 1800
try:
    DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS = max(
        100,
        min(DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS, int(os.getenv('DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS', '600'))),
    )
except ValueError:
    DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS = 600
# 本地 Mem0 + Redis Stack 向量库（需 REDIS_URL 可连；embedding 维度须与 embedder 模型一致）
REDIS_URL = os.getenv('REDIS_URL', 'redis://redis_service:6379').strip()
MEM0_REDIS_COLLECTION = os.getenv('MEM0_REDIS_COLLECTION', 'chatrobot_memories').strip() or 'chatrobot_memories'
try:
    MEM0_EMBEDDING_DIMS = max(32, min(4096, int(os.getenv('MEM0_EMBEDDING_DIMS', '384'))))
except ValueError:
    MEM0_EMBEDDING_DIMS = 384
# Mem0 OSS 仍用 SQLite 存运行期 history 元数据；默认 :memory: 不落盘，长期语义记忆以向量形式存 Redis
MEM0_HISTORY_DB_PATH = os.getenv('MEM0_HISTORY_DB_PATH', ':memory:').strip() or ':memory:'

_ACTION_REQUEST_MARKERS = (
    '播放',
    '放一首',
    '放点',
    '来一首',
    '来点',
    '推荐',
    '找一首',
    '听一首',
    '给我放',
    '给我推荐',
    '讲个',
    '查一下',
    '提醒我',
    '帮我',
    '我想听',
    '我想看',
    '我想知道',
)
_GREETING_MARKERS = ('你好', '您好', '早上好', '中午好', '下午好', '晚上好', '嗨')
_MEMORY_STATEMENT_MARKERS = (
    '我喜欢',
    '我比较喜欢',
    '我平时喜欢',
    '我不喜欢',
    '我爱听',
    '我常听',
    '我习惯',
    '我住在',
    '我现在住在',
    '我叫',
    '我有',
    '我每天',
    '我一般',
    '平时喜欢',
    '平时常',
    '平时',
)


def _pick_redis_docker_host() -> str:
    """（已废弃）微服务架构下不再需要穿透寻找宿主机 IP。"""
    return 'redis_service'

def _rewrite_redis_url_for_docker_to_host(url: str) -> str:
    """（已简化）微服务架构下，直接使用传入的 Docker 内部服务名 URL。"""
    return url


TZ_NAME = os.getenv('TZ', 'Asia/Shanghai')
SINGLE_USER_MODE = os.getenv('SINGLE_USER_MODE', 'false').strip().lower() in ('1', 'true', 'yes', 'on')
PRIMARY_USER_ID = os.getenv('PRIMARY_USER_ID', '').strip()

# ASR流式VAD支持：session级累积transcript状态（用于前端VAD分片上传）
audio_sessions: Dict[str, Dict[str, Any]] = {}
AUDIO_SESSION_LOCK = threading.Lock()

DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY', '').strip()
DASHSCOPE_BASE_URL = os.getenv(
    'DASHSCOPE_BASE_URL',
    'https://dashscope.aliyuncs.com/compatible-mode/v1',
).strip().rstrip('/')
INTENT_LLM_MODEL = os.getenv('INTENT_LLM_MODEL', 'qwen3-30b-a3b').strip()
INTENT_LLM_TIMEOUT = max(3, int(os.getenv('INTENT_LLM_TIMEOUT', '12')))
REACT_MAX_MEMORY_ROUNDS = max(0, min(3, int(os.getenv('CHATROBOT_REACT_MAX_MEMORY_ROUNDS', '1'))))
REACT_MAX_TOOL_ROUNDS = max(0, min(4, int(os.getenv('CHATROBOT_REACT_MAX_TOOL_ROUNDS', '2'))))
REACT_MAX_RESEARCH_STEPS = max(1, min(6, int(os.getenv('CHATROBOT_REACT_MAX_RESEARCH_STEPS', '2'))))
# 结构化 JSON（intent+slots）需要比单 intent 更多 token；默认放宽。
_INTENT_MAX_TOK_RAW = os.getenv('INTENT_LLM_MAX_TOKENS', '192')
try:
    INTENT_LLM_MAX_TOKENS = max(32, min(512, int(_INTENT_MAX_TOK_RAW)))
except ValueError:
    INTENT_LLM_MAX_TOKENS = 192
try:
    INTENT_LLM_TEMPERATURE = float(os.getenv('INTENT_LLM_TEMPERATURE', '0'))
except ValueError:
    INTENT_LLM_TEMPERATURE = 0.0

INTENT_SCHEMAS: Dict[str, Dict[str, Any]] = {
    'weather_query': {
        'required_slots': ('city',),
        'optional_slots': ('date',),
        'slot_prompts': {
            'city': '你想查询哪个城市的天气？',
            'date': '你想查询哪一天的天气？',
        },
        'aliases': ('query_weather', 'weather', 'weather_lookup'),
    },
    'reminder_create': {
        'required_slots': ('reminder_content', 'time'),
        'optional_slots': ('date',),
        'slot_prompts': {
            'reminder_content': '你希望我提醒你做什么事情？',
            'time': '你希望我什么时候提醒你？',
            'date': '你希望我哪一天提醒你？',
        },
        'aliases': ('reminder', 'set_reminder', 'remind'),
    },
    'news_query': {
        'required_slots': ('topic',),
        'optional_slots': ('date',),
        'slot_prompts': {
            'topic': '你想了解哪一类新闻？比如养老、健康、时政。',
            'date': '你想看哪一天的新闻？',
        },
        'aliases': ('news', 'news_lookup', 'news_request'),
    },
    'health_consult': {
        'required_slots': ('symptom',),
        'optional_slots': ('duration', 'severity'),
        'slot_prompts': {
            'symptom': '你现在主要哪里不舒服？',
            'duration': '这个情况持续多久了？',
            'severity': '症状严重到什么程度？',
        },
        'aliases': ('health_status', 'health_query', 'health_advice'),
    },
    'content_request': {
        'required_slots': ('content_type',),
        'optional_slots': ('topic', 'mood', 'scene'),
        'slot_prompts': {
            'content_type': '你想听故事、新闻、音乐，还是其他内容？',
            'topic': '你想听哪一个主题？',
            'mood': '你想要什么感觉的内容，比如舒缓、轻松、热闹？',
        },
        'aliases': ('story_request', 'relaxing_content', 'content', 'content_service'),
    },
    'memory_update': {
        'required_slots': (),
        'optional_slots': ('memory_type', 'content', 'preference_type'),
        'slot_prompts': {},
        'aliases': ('preference_statement', 'memory_statement'),
    },
    'music_request': {
        'required_slots': (),
        'optional_slots': ('mood', 'style', 'scene'),
        'slot_prompts': {
            'mood': '你想听什么感觉的音乐？比如舒缓、欢快、安静。',
            'style': '你想要什么风格的音乐？',
        },
        'aliases': ('music_query', 'music', 'song_request'),
    },
    'emergency': {
        'required_slots': (),
        'optional_slots': (),
        'slot_prompts': {},
        'aliases': ('urgent', 'emergency_detection'),
    },
    'general_chat': {
        'required_slots': (),
        'optional_slots': (),
        'slot_prompts': {},
        'aliases': ('chat', 'general'),
    },
}

INTENT_ALIAS_TO_CANONICAL: Dict[str, str] = {
    alias: canonical
    for canonical, schema in INTENT_SCHEMAS.items()
    for alias in schema.get('aliases', ())
}
INTENT_ALIAS_TO_CANONICAL.update(
    {
        'set_reminder': 'reminder_create',
        'reminder': 'reminder_create',
        'music_query': 'music_request',
        'story_request': 'content_request',
        'relaxing_content': 'content_request',
        'query_weather': 'weather_query',
        'health_status': 'health_consult',
        'preference_statement': 'memory_update',
        'memory_statement': 'memory_update',
    }
)


def canonicalize_intent(intent: Any) -> str:
    raw = str(intent or '').strip()
    if not raw:
        return 'general_chat'
    return INTENT_ALIAS_TO_CANONICAL.get(raw, raw if raw in INTENT_SCHEMAS else 'general_chat')


def _intent_schema(intent: str) -> Dict[str, Any]:
    return INTENT_SCHEMAS.get(canonicalize_intent(intent), INTENT_SCHEMAS['general_chat'])


INTENT_LABELS_ALLOWED = frozenset(INTENT_SCHEMAS.keys())

STRUCTURED_SLOT_KEYS_ALLOWED = frozenset(
    {
        key
        for schema in INTENT_SCHEMAS.values()
        for key in tuple(schema.get('required_slots', ())) + tuple(schema.get('optional_slots', ()))
    }
).union({'task', 'location'})

INTENT_REQUIRED_SLOTS: Dict[str, Tuple[str, ...]] = {
    intent: tuple(schema.get('required_slots', ())) for intent, schema in INTENT_SCHEMAS.items()
}
INTENT_OPTIONAL_SLOTS: Dict[str, Tuple[str, ...]] = {
    intent: tuple(schema.get('optional_slots', ())) for intent, schema in INTENT_SCHEMAS.items()
}
INTENT_SLOT_PROMPTS: Dict[str, Dict[str, str]] = {
    intent: dict(schema.get('slot_prompts', {})) for intent, schema in INTENT_SCHEMAS.items()
}

SLOT_KEY_ALIASES: Dict[str, str] = {
    'task': 'reminder_content',
    'location': 'city',
    'content': 'content_type',
}


class IntentKeywordRescue(NamedTuple):
    """当模型判成 general_chat 时，用语义关键词救回结构化意图（扩表即可，无需每意图写函数）。"""

    target: str
    hints: Tuple[str, ...]
    vetoes: Tuple[str, ...] = ()


# 按顺序匹配；vetoes 任一字串出现在用户话中则跳过该条
INTENT_KEYWORD_RESCUE_RULES: Tuple[IntentKeywordRescue, ...] = (
    IntentKeywordRescue(
        'weather_query',
        (
            '天气',
            '气温',
            '温度',
            '下雨',
            '降雨',
            '下雪',
            '台风',
            '雾霾',
            '空气质量',
            '冷不冷',
            '热不热',
            '多少度',
            '降温',
            '升温',
        ),
        ('心情', '脾气', '性格', '态度', '口气'),
    ),
    IntentKeywordRescue('news_query', ('新闻', '头条', '热点', '资讯', '联播', '报纸'), ()),
    IntentKeywordRescue(
        'music_request',
        ('听歌', '点歌', '放一首', '来一首', '播放音乐', '播放歌', '给我放', '给我推荐', '我想听', '找一首'),
        (),
    ),
    IntentKeywordRescue(
        'reminder_create',
        ('提醒', '闹钟', '叫我', '待办', '备忘', '日程'),
        (),
    ),
    IntentKeywordRescue(
        'content_request',
        ('故事', '放一段', '摆个', '内容', '陪我', '听点'),
        (),
    ),
    IntentKeywordRescue(
        'health_consult',
        (
            '头疼',
            '头晕',
            '脑壳昏',
            '脑壳有点昏',
            '头昏',
            '发烧',
            '发热',
            '咳嗽',
            '胸闷',
            '胸口闷起',
            '胸口闷气',
            '气短',
            '血压',
            '血糖',
            '心率',
            '不舒服',
            '难受',
            '症状',
            '生病',
        ),
        (),
    ),
)


def _rule_intent(text: str) -> str:
    """本地保守意图判断：只用于兜底和 pending 话题切换识别。"""
    raw = (text or '').strip()
    if not raw:
        return 'general_chat'
    if any(k in raw for k in _EMERGENCY_KEYWORDS):
        return 'emergency'
    for rule in INTENT_KEYWORD_RESCUE_RULES:
        if any(v in raw for v in rule.vetoes):
            continue
        if any(h in raw for h in rule.hints):
            return canonicalize_intent(rule.target)
    return 'general_chat'


def _app_timezone():
    """解析 TZ_NAME 为 ZoneInfo；无效时回退 UTC，避免启动失败。"""
    try:
        return ZoneInfo(TZ_NAME)
    except Exception:
        return ZoneInfo('UTC')


def format_clock_context() -> str:
    """返回一行可读时间：本地时区 + UTC，供 prompt 与检索查询注入。"""
    local = datetime.now(_app_timezone())
    utc = datetime.now(timezone.utc)
    return (
        f"本地 {local.strftime('%Y-%m-%d %H:%M:%S')} ({TZ_NAME})，"
        f"UTC {utc.strftime('%Y-%m-%d %H:%M:%S')}"
    )


def resolve_session_id(raw_session_id: Optional[str]) -> str:
    """单用户模式下固定用户ID；多用户模式下回退请求中的 session_id。"""
    if SINGLE_USER_MODE:
        if not PRIMARY_USER_ID:
            raise RuntimeError('PRIMARY_USER_ID is required when SINGLE_USER_MODE=true')
        return PRIMARY_USER_ID
    sid = (raw_session_id or '').strip()
    return sid or 'default'


def resolve_person_id(raw_person_id: Optional[str]) -> str:
    """Compatibility alias for the resolved owner/person id used by chat state."""
    return resolve_session_id(raw_person_id)


def requested_or_primary_user_id(raw_user_id: Optional[str]) -> str:
    """单用户模式下允许省略 user_id，多用户模式下仅做原样清洗。"""
    sid = (raw_user_id or '').strip()
    if sid:
        return sid
    if SINGLE_USER_MODE:
        if not PRIMARY_USER_ID:
            raise RuntimeError('PRIMARY_USER_ID is required when SINGLE_USER_MODE=true')
        return PRIMARY_USER_ID
    return ''


try:
    from cognitive_module.services import profile_store as _profile_store
except Exception:
    from services import profile_store as _profile_store
try:
    from cognitive_module.services.engineering_store import get_engineering_store
except Exception:
    from services.engineering_store import get_engineering_store

VOICE_PROFILES_PATH = _profile_store.VOICE_PROFILES_PATH
VOICE_PROFILES = _profile_store.VOICE_PROFILES
SESSION_VOICE_IDS = _profile_store.SESSION_VOICE_IDS
VOICE_PROFILE_LOCK = _profile_store.VOICE_PROFILE_LOCK
DIGITAL_HUMAN_FACE_PROFILES_PATH = _profile_store.DIGITAL_HUMAN_FACE_PROFILES_PATH
DIGITAL_HUMAN_FACE_PROFILES = _profile_store.DIGITAL_HUMAN_FACE_PROFILES
SESSION_DIGITAL_HUMAN_FACE_IDS = _profile_store.SESSION_DIGITAL_HUMAN_FACE_IDS
DIGITAL_HUMAN_FACE_LOCK = _profile_store.DIGITAL_HUMAN_FACE_LOCK
ENGINEERING_STORE = get_engineering_store()


def _sync_profile_store_compat() -> None:
    """Keep legacy main.py profile globals and the split service in sync."""
    for name in (
        'VOICE_CLONE_ENABLED',
        'VOICE_CLONE_DIR',
        'MAX_REFERENCE_AUDIO_SIZE_MB',
        'MAX_REFERENCE_AUDIO_DURATION_SEC',
        'VOICE_CLONE_NATIVE_EXTS',
        'VOICE_CLONE_TRANSCODE_EXTS',
        'VOICE_CLONE_EXTS',
        'VOICE_PROFILES_PATH',
        'VOICE_PROFILES',
        'SESSION_VOICE_IDS',
        'VOICE_PROFILE_LOCK',
        'DIGITAL_HUMAN_FACE_DIR',
        'MAX_DIGITAL_HUMAN_FACE_SIZE_MB',
        'DIGITAL_HUMAN_FACE_EXTS',
        'DIGITAL_HUMAN_FACE_PROFILES_PATH',
        'DIGITAL_HUMAN_FACE_PROFILES',
        'SESSION_DIGITAL_HUMAN_FACE_IDS',
        'DIGITAL_HUMAN_FACE_LOCK',
    ):
        setattr(_profile_store, name, globals()[name])


def _load_voice_profiles() -> None:
    _sync_profile_store_compat()
    _profile_store._load_voice_profiles()


def _load_digital_human_faces() -> None:
    _sync_profile_store_compat()
    _profile_store._load_digital_human_faces()


def save_voice_profile(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.save_voice_profile(*args, **kwargs)


def validate_reference_audio(*args: Any, **kwargs: Any) -> None:
    _sync_profile_store_compat()
    return _profile_store.validate_reference_audio(*args, **kwargs)


def voice_reference_audio_runtime_status() -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.voice_reference_audio_runtime_status()


def reset_voice_profile(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.reset_voice_profile(*args, **kwargs)


def get_voice_status(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.get_voice_status(*args, **kwargs)


def get_active_voice_profile(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    _sync_profile_store_compat()
    return _profile_store.get_active_voice_profile(*args, **kwargs)


def save_digital_human_face_profile(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.save_digital_human_face_profile(*args, **kwargs)


def validate_digital_human_face(*args: Any, **kwargs: Any) -> str:
    _sync_profile_store_compat()
    return _profile_store.validate_digital_human_face(*args, **kwargs)


def reset_digital_human_face_profile(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.reset_digital_human_face_profile(*args, **kwargs)


def get_digital_human_face_status(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    _sync_profile_store_compat()
    return _profile_store.get_digital_human_face_status(*args, **kwargs)


def get_active_digital_human_face(*args: Any, **kwargs: Any) -> Optional[Dict[str, Any]]:
    _sync_profile_store_compat()
    return _profile_store.get_active_digital_human_face(*args, **kwargs)


def resource_access_url(resource_id: str) -> str:
    rid = str(resource_id or "").strip()
    return f"/api/resources/{rid}" if rid else ""


def task_status_url(task_id: str) -> str:
    tid = str(task_id or "").strip()
    return f"/api/tasks/{tid}" if tid else ""


def register_local_resource(
    owner_user_id: str,
    session_id: str,
    resource_type: str,
    file_path: str,
    *,
    content_type: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    resource_id: str = "",
) -> Dict[str, Any]:
    return ENGINEERING_STORE.create_resource(
        owner_user_id=owner_user_id,
        session_id=session_id,
        resource_type=resource_type,
        storage_kind="local_file",
        storage_value=str(file_path or ""),
        content_type=content_type,
        metadata=metadata or {},
        resource_id=resource_id,
    )


def register_remote_resource(
    owner_user_id: str,
    session_id: str,
    resource_type: str,
    upstream_url: str,
    *,
    content_type: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    resource_id: str = "",
) -> Dict[str, Any]:
    return ENGINEERING_STORE.create_resource(
        owner_user_id=owner_user_id,
        session_id=session_id,
        resource_type=resource_type,
        storage_kind="remote_url",
        storage_value=str(upstream_url or ""),
        content_type=content_type,
        metadata=metadata or {},
        resource_id=resource_id,
    )


def register_inline_resource(
    owner_user_id: str,
    session_id: str,
    resource_type: str,
    payload: Any,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    content_type: str = "application/json; charset=utf-8",
    resource_id: str = "",
) -> Dict[str, Any]:
    return ENGINEERING_STORE.create_resource(
        owner_user_id=owner_user_id,
        session_id=session_id,
        resource_type=resource_type,
        storage_kind="inline_json",
        content_type=content_type,
        payload=payload,
        metadata=metadata or {},
        resource_id=resource_id,
    )


def get_resource_record(resource_id: str) -> Optional[Dict[str, Any]]:
    return ENGINEERING_STORE.get_resource(resource_id)


def create_task_record(
    *,
    user_id: str,
    session_id: str,
    task_type: str,
    status: str = "queued",
    error_message: str = "",
    output_resource_id: str = "",
    remote_task_id: str = "",
    remote_poll_url: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    task_id: str = "",
) -> Dict[str, Any]:
    return ENGINEERING_STORE.create_task(
        user_id=user_id,
        session_id=session_id,
        task_type=task_type,
        status=status,
        error_message=error_message,
        output_resource_id=output_resource_id,
        remote_task_id=remote_task_id,
        remote_poll_url=remote_poll_url,
        metadata=metadata or {},
        task_id=task_id,
    )


def update_task_record(task_id: str, **updates: Any) -> Optional[Dict[str, Any]]:
    return ENGINEERING_STORE.update_task(task_id, **updates)


def get_task_record(task_id: str) -> Optional[Dict[str, Any]]:
    return ENGINEERING_STORE.get_task(task_id)


def _sanitize_voice_profile_for_api(profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    profile = dict(profile or {})
    voice_id = str(profile.get("voice_id") or "")
    return {
        "voice_id": voice_id,
        "resource_id": voice_id,
        "filename": str(profile.get("filename") or ""),
        "content_type": str(profile.get("content_type") or ""),
        "size_bytes": int(profile.get("size_bytes") or 0),
        "duration_sec": profile.get("duration_sec"),
        "ref_text": str(profile.get("ref_text") or ""),
        "source_format": str(profile.get("source_format") or ""),
        "stored_format": str(profile.get("stored_format") or ""),
        "transcoded": bool(profile.get("transcoded", False)),
        "uploaded_at": str(profile.get("uploaded_at") or ""),
        "enabled": bool(profile.get("enabled", True)),
        "realtime_voice_profile_id": str(profile.get("realtime_voice_profile_id") or ""),
        "realtime_voice": str(profile.get("realtime_voice") or ""),
        "realtime_target_model": str(profile.get("realtime_target_model") or ""),
        "realtime_prepared_at": str(profile.get("realtime_prepared_at") or ""),
    }


def _sanitize_face_profile_for_api(profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    profile = dict(profile or {})
    face_id = str(profile.get("face_id") or "")
    image_url = resource_access_url(face_id) if face_id else ""
    return {
        "face_id": face_id,
        "resource_id": face_id,
        "filename": str(profile.get("filename") or ""),
        "content_type": str(profile.get("content_type") or ""),
        "size_bytes": int(profile.get("size_bytes") or 0),
        "uploaded_at": str(profile.get("uploaded_at") or ""),
        "enabled": bool(profile.get("enabled", True)),
        "image_url": image_url,
    }


def _sanitize_task_record_for_api(task: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    task = dict(task or {})
    output_resource_id = str(task.get("output_resource_id") or "")
    return {
        "task_id": str(task.get("task_id") or ""),
        "user_id": str(task.get("user_id") or ""),
        "session_id": str(task.get("session_id") or ""),
        "task_type": str(task.get("task_type") or ""),
        "status": str(task.get("status") or ""),
        "created_at": str(task.get("created_at") or ""),
        "updated_at": str(task.get("updated_at") or ""),
        "error_message": str(task.get("error_message") or ""),
        "output_resource_id": output_resource_id,
        "output_url": resource_access_url(output_resource_id) if output_resource_id else "",
        "metadata": task.get("metadata") or {},
    }

def write_node_timing_trace(
    source: str,
    session_id: str,
    user_text: str,
    pipeline_wall_ms: float,
    timing_md: str,
) -> None:
    """将流程图节点耗时表写入后端日志（前端不展示）。"""
    ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
    sep = f"\n{'='*72}\n"
    snippet = (user_text or '').replace('\n', ' ')[:200]
    block = (
        f"[{ts}]\n"
        f"source={source} session_id={session_id}\n"
        f"user_text_snip={snippet}\n"
        f"pipeline_wall_ms={pipeline_wall_ms:.2f}\n"
        f"{timing_md}\n"
    )
    try:
        if NODE_TIMING_LOG_PATH.exists():
            old = NODE_TIMING_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
            parts = [p for p in old.split(sep) if p.strip()]
        else:
            parts = []
        parts.append(block.rstrip())
        keep = parts[-20:]
        NODE_TIMING_LOG_PATH.write_text(sep.join(keep).strip() + sep, encoding='utf-8')
    except Exception as e:
        logger.warning('write_node_timing_trace failed: %s', e)


def write_search_trace(block: str) -> None:
    """将可审计片段追加写入 search_pipeline.log（含本地时间与 UTC ISO）。"""
    ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
    sep = f"\n{'='*72}\n"
    new_block = f"{'='*72}\n{ts}\n{block.rstrip()}\n"
    if SEARCH_LOG_PATH.exists():
        old = SEARCH_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
        parts = [p for p in old.split(sep) if p.strip()]
    else:
        parts = []
    parts.append(new_block)
    keep = parts[-3:]
    SEARCH_LOG_PATH.write_text('\n'.join(keep).strip() + '\n', encoding='utf-8')


def write_final_prompt_trace(
    *,
    state: Mapping[str, Any],
    phase: str,
    mode: str,
    prompt: str = '',
    reason: str = '',
) -> None:
    """Record the final response generation prompt, or why no final LLM prompt was sent."""
    try:
        ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
        sep = f"\n{'='*72}\n"
        session_id = str(state.get('session_id') or state.get('person_id') or 'default')
        user_text = str(state.get('user_text') or '').replace('\n', ' ').strip()
        normalized = str(state.get('normalized_text') or '').replace('\n', ' ').strip()
        intent = str(state.get('intent') or '')
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), Mapping) else {}
        tool_type = str(state.get('tool_type') or tool_results.get('tool_type') or '')
        turn_id = state.get('turn_id', '')
        stream_id = str(state.get('stream_id') or '')
        client_turn_id = state.get('client_turn_id', '')
        clean_mode = str(mode or 'llm').strip() or 'llm'
        clean_phase = str(phase or 'response_generator').strip() or 'response_generator'
        clean_reason = str(reason or '').replace('\n', ' ').strip()
        lines = [
            '=' * 72,
            ts,
            f"mode={clean_mode}",
            f"phase={clean_phase}",
            f"session_id={session_id}",
            f"turn_id={turn_id}",
            f"stream_id={stream_id}",
            f"client_turn_id={client_turn_id}",
            f"intent={intent}",
            f"tool_type={tool_type}",
            f"user_text={user_text}",
            f"normalized_text={normalized}",
        ]
        if clean_mode == 'skipped':
            lines.extend([
                f"reason={clean_reason or 'not_applicable'}",
                f"response_draft={str(state.get('response_draft') or state.get('response') or '').replace(chr(10), ' ').strip()}",
                "[FINAL RESPONSE SKIPPED]",
            ])
        else:
            prompt_text = str(prompt or '')
            lines.extend([
                f"prompt_chars={len(prompt_text)}",
                "[FINAL RESPONSE PROMPT]",
                prompt_text,
            ])
        new_block = '\n'.join(lines).rstrip() + '\n'
        if FINAL_RESPONSE_PROMPT_LOG_PATH.exists():
            old = FINAL_RESPONSE_PROMPT_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
            parts = [p for p in old.split(sep) if p.strip()]
        else:
            parts = []
        parts.append(new_block)
        keep_n = max(10, min(500, int(os.getenv('FINAL_RESPONSE_PROMPT_LOG_MAX_BLOCKS', '50'))))
        FINAL_RESPONSE_PROMPT_LOG_PATH.write_text('\n'.join(parts[-keep_n:]).strip() + '\n', encoding='utf-8')
    except Exception as e:
        logger.warning('write_final_prompt_trace failed: %s', e)


def write_memory_retrieval_log(
    session_id: str,
    phase: str,
    query: str,
    hits: List[str],
    merged_window: Optional[List[str]] = None,
) -> None:
    """将记忆检索结果追加写入 memory_retrieval.log（与 search_pipeline 类似的分块轮转）。"""
    try:
        ts = format_clock_context() + ' | utc_iso=' + datetime.now(timezone.utc).isoformat()
        q = (query or '').replace('\n', ' ').strip()
        if len(q) > 800:
            q = q[:800] + '...[truncated]'
        inner_lines = [
            ts,
            f"session_id={session_id}",
            f"phase={phase}",
            f"query={q}",
            f"hits_count={len(hits)}",
        ]
        if hits:
            for i, h in enumerate(hits, 1):
                inner_lines.append(f"  [{i}] {h}")
        else:
            inner_lines.append('  (无命中)')
        if merged_window is not None:
            inner_lines.append(
                f"merged_window_count={len(merged_window)}  # 长期+短期合并后供决策的窗口"
            )
            for i, h in enumerate(merged_window, 1):
                inner_lines.append(f"  [w{i}] {h}")
        new_block = f"{'='*72}\n" + '\n'.join(inner_lines) + '\n'
        sep = f"\n{'='*72}\n"
        if MEMORY_RETRIEVAL_LOG_PATH.exists():
            old = MEMORY_RETRIEVAL_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
            parts = [p for p in old.split(sep) if p.strip()]
        else:
            parts = []
        parts.append(new_block)
        keep_n = max(10, min(200, int(os.getenv('MEMORY_RETRIEVAL_LOG_MAX_BLOCKS', '80'))))
        keep = parts[-keep_n:]
        MEMORY_RETRIEVAL_LOG_PATH.write_text('\n'.join(keep).strip() + '\n', encoding='utf-8')
    except Exception as e:
        logger.warning('write_memory_retrieval_log failed: %s', e)


class LocalMem0Service:
    """本地 Mem0：长期记忆向量存 Redis Stack；mem0 内部 history 表用 MEM0_HISTORY_DB_PATH（默认内存库不落盘）。"""

    def __init__(self) -> None:
        if Memory is None:
            raise RuntimeError('mem0 not available for local mode')
        redis_url = _rewrite_redis_url_for_docker_to_host(os.getenv('REDIS_URL', REDIS_URL).strip())
        collection = os.getenv('MEM0_REDIS_COLLECTION', MEM0_REDIS_COLLECTION).strip() or MEM0_REDIS_COLLECTION
        history_db = os.getenv('MEM0_HISTORY_DB_PATH', MEM0_HISTORY_DB_PATH).strip() or ':memory:'
        try:
            edims = max(32, min(4096, int(os.getenv('MEM0_EMBEDDING_DIMS', str(MEM0_EMBEDDING_DIMS)))))
        except ValueError:
            edims = MEM0_EMBEDDING_DIMS
        config = {
            "version": "v1.1",
            "history_db_path": history_db,
            "embedder": {
                "provider": "huggingface",
                "config": {
                    "model": "sentence-transformers/all-MiniLM-L6-v2"
                }
            },
            "llm": {
                # mem0ai 2.x 不再内置 dashscope provider；DashScope 提供 OpenAI 兼容接口。
                "provider": "openai",
                "config": {
                    "api_key": os.getenv("DASHSCOPE_API_KEY"),
                    "model": "qwen-turbo",
                    "openai_base_url": DASHSCOPE_BASE_URL,
                },
            },
            "vector_store": {
                "provider": "redis",
                "config": {
                    "redis_url": redis_url,
                    "collection_name": collection,
                    "embedding_model_dims": edims,
                },
            },
        }
        self._client = Memory.from_config(config)
        self._recent_user_texts: Dict[str, List[str]] = {}
        safe_url = redis_url.split('@')[-1] if '@' in redis_url else redis_url
        logger.info(
            'memory backend: local_mem0 (redis %s collection=%s embedding_dims=%d history_db=%s llm=dashscope)',
            safe_url,
            collection,
            edims,
            history_db,
        )

    def write_memory(self, session_id: str, user_text: str, assistant_text: str) -> None:
        messages = [
            {'role': 'user', 'content': user_text},
            {'role': 'assistant', 'content': assistant_text},
        ]
        self._client.add(messages, user_id=session_id)
        bucket = self._recent_user_texts.setdefault(session_id, [])
        bucket.append(user_text)
        self._recent_user_texts[session_id] = bucket[-40:]

    def retrieve_memory(self, session_id: str, query: str, limit: int = 6, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """带时间戳的检索实现，支持低延时本地 Redis 向量查询。"""
        t0 = time.perf_counter()
        final_limit = top_k or limit
        try:
            results = self._client.search(query=query, user_id=session_id, limit=final_limit)
            duration_ms = (time.perf_counter() - t0) * 1000
            logger.info(
                'retrieve_memory[local] session=%s query_len=%d limit=%d duration_ms=%.2f',
                session_id, len(query), final_limit, duration_ms
            )
            items = []
            if isinstance(results, dict):
                items = results.get('results', []) or results.get('memories', []) or []
            elif isinstance(results, list):
                items = results
            out: List[str] = []
            for it in items[: max(1, final_limit)]:
                if isinstance(it, dict):
                    text = (it.get('memory') or it.get('text') or it.get('content') or '').strip()
                else:
                    text = str(it).strip()
                if text:
                    out.append(f'长期记忆: {text}')
            return out
        except Exception as e:
            duration_ms = (time.perf_counter() - t0) * 1000
            logger.warning(
                'local_mem0 retrieve failed session=%s query=%s duration_ms=%.2f error=%s',
                session_id, query[:80], duration_ms, str(e)[:100]
            )
            return []

    def get_recent_user_texts(self, session_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(session_id, [])[-limit:]


class MemoryBackend(Protocol):
    """统一记忆后端协议（`LocalMem0Service`：Mem0 OSS + Redis 向量库）。"""

    def write_memory(self, session_id: str, user_text: str, assistant_text: str) -> None:
        ...

    def retrieve_memory(self, session_id: str, query: str, limit: int = 6, top_k: Optional[int] = None) -> List[Any]:
        ...

    def get_recent_user_texts(self, session_id: str, limit: int = 12) -> List[str]:
        ...


class FallbackMemoryService:
    """Mem0 不可用时的短期内存降级实现，保证主 API 可启动。"""

    def __init__(self) -> None:
        self._recent_user_texts: Dict[str, List[str]] = {}
        self._records: Dict[str, List[Dict[str, Any]]] = {}
        self._extractor = MemoryExtractor() if MemoryExtractor is not None else None
        self.last_error = "Redis/Mem0 unavailable"

    def write_memory(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        bucket = self._recent_user_texts.setdefault(session_id, [])
        bucket.extend([user_text, assistant_text])
        self._recent_user_texts[session_id] = bucket[-40:]
        extracted: List[Dict[str, Any]] = []
        if self._extractor is not None:
            try:
                extracted = list(self._extractor.extract(user_text, assistant_text) or [])
                logger.info(
                    'fallback memory extractor session=%s extracted=%s',
                    session_id,
                    json.dumps([item.get('content', '') for item in extracted], ensure_ascii=False),
                )
            except Exception as exc:
                self.last_error = str(exc)
                logger.exception("fallback memory extractor failed session=%s: %s", session_id, exc)
        if not extracted:
            return {
                'ok': True,
                'backend': 'fallback_in_memory',
                'degraded': True,
                'extracted_memories': [],
                'written_memories': [],
                'written': 0,
                'errors': [],
                'skipped': True,
                'reason': 'no_stable_memory',
            }

        written: List[Dict[str, Any]] = []
        now = datetime.now(timezone.utc).isoformat()
        for item in extracted:
            content = str(item.get('content') or '').strip()
            if not content:
                continue
            record = {
                'id': uuid4().hex,
                'user_id': session_id,
                'content': content,
                'memory_type': str(item.get('memory_type') or 'fallback'),
                'score': float(item.get('importance') or 0.5),
                'metadata': {
                    **dict(item.get('metadata') or {}),
                    'assistant_text': str(assistant_text or '')[:500],
                    'source': 'fallback_memory',
                },
                'created_at': now,
                'updated_at': now,
            }
            if context:
                record['metadata']['context'] = dict(context)
            self._records.setdefault(session_id, []).append(record)
            written.append(record)
        self._records[session_id] = self._records[session_id][-200:]
        logger.info(
            "fallback memory write session=%s extracted=%s written=%s",
            session_id,
            len(extracted),
            len(written),
        )
        return {
            'ok': True,
            'backend': 'fallback_in_memory',
            'degraded': True,
            'extracted_memories': extracted,
            'written_memories': written,
            'written': len(written),
            'errors': [],
        }

    def retrieve_memory(self, session_id: str, query: str, limit: int = 6, top_k: Optional[int] = None) -> List[str]:
        final_limit = max(1, top_k or limit)
        items = self._records.get(session_id, [])
        q = str(query or '').strip()
        scored: List[tuple[float, Dict[str, Any]]] = []
        for item in items:
            content = str(item.get('content') or '')
            score = 0.0
            if q and q in content:
                score = 0.95
            elif q and any(token and token in content for token in re.split(r"\s+", q)):
                score = 0.8
            else:
                score = 0.35
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        picked = [item for score, item in scored if score >= 0.3][:final_limit]
        if not picked:
            picked = items[-final_limit:]
        return [
            {
                'id': item.get('id', ''),
                'user_id': item.get('user_id', session_id),
                'content': item.get('content', ''),
                'memory_type': item.get('memory_type', 'fallback'),
                'score': float(item.get('score', 0.5)),
                'metadata': dict(item.get('metadata') or {}),
                'created_at': item.get('created_at', ''),
                'updated_at': item.get('updated_at', ''),
            }
            for item in picked
        ]

    def get_recent_user_texts(self, session_id: str, limit: int = 12) -> List[str]:
        return self._recent_user_texts.get(session_id, [])[-limit:]

    def list_memories(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        return list(self._records.get(session_id, [])[-max(1, limit):])

    def clear_memories(self, session_id: str) -> Dict[str, Any]:
        deleted = len(self._records.get(session_id, []))
        self._records.pop(session_id, None)
        self._recent_user_texts.pop(session_id, None)
        return {'ok': True, 'deleted': deleted}

    def delete_memory(self, session_id: str, memory_id: str) -> Dict[str, Any]:
        bucket = self._records.get(session_id, [])
        before = len(bucket)
        bucket = [item for item in bucket if str(item.get('id') or '') != str(memory_id or '')]
        self._records[session_id] = bucket
        return {'ok': len(bucket) < before, 'memory_id': memory_id}

    def health_check(self) -> Dict[str, Any]:
        return {
            'ok': False,
            'mode': 'fallback_in_memory',
            'degraded': True,
            'reason': 'Redis/Mem0 unavailable',
            'last_error': self.last_error,
            'single_user_mode': SINGLE_USER_MODE,
            'primary_user_id': PRIMARY_USER_ID,
            'user_id_strategy': 'single_user_mode' if SINGLE_USER_MODE else 'session_based',
            'write_enabled': True,
            'retrieve_enabled': True,
            'redis': {'connected': False, 'index_exists': False, 'index_name': '', 'memory_count': sum(len(v) for v in self._records.values()), 'distance_metric': '', 'redis_url': ''},
            'embedding': {'provider': 'fallback', 'vector_dim': 0, 'ok': False, 'degraded': True, 'reason': 'fallback mode'},
        }


_EMERGENCY_KEYWORDS = (
    '救命',
    '危险',
    '喘不过气',
    '昏倒',
    '跌倒',
    '快不行',
    '喊120',
)


def _json_object_from_llm_text(content: str) -> Optional[dict]:
    """从模型回复中切出并解析一个 JSON 对象；失败返回 None。"""
    s = (content or '').strip()
    if not s:
        return None
    if '```' in s:
        chunks = s.split('```')
        for ch in chunks:
            ch = ch.strip()
            if ch.lower().startswith('json'):
                ch = ch[4:].lstrip()
            if ch.startswith('{'):
                s = ch
                break
    lb = s.find('{')
    rb = s.rfind('}')
    if lb >= 0 and rb > lb:
        s = s[lb : rb + 1]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_intent_slots_from_llm_text(content: str) -> Optional[tuple[str, Dict[str, str]]]:
    """解析 {\"intent\":\"...\", \"slots\": {...}}，intent 须在白名单内。"""
    obj = _json_object_from_llm_text(content)
    if not obj:
        return None
    intent_raw = obj.get('intent')
    if not isinstance(intent_raw, str):
        return None
    intent = canonicalize_intent(intent_raw)
    if intent not in INTENT_LABELS_ALLOWED:
        return None
    slots: Dict[str, str] = {}
    raw_slots = obj.get('slots')
    if isinstance(raw_slots, dict):
        for k, v in raw_slots.items():
            key = SLOT_KEY_ALIASES.get(str(k).strip(), str(k).strip())
            if key not in STRUCTURED_SLOT_KEYS_ALLOWED:
                continue
            if v is None:
                continue
            if isinstance(v, str):
                vv = v.strip()
                if vv:
                    slots[key] = vv[:500]
            elif isinstance(v, (int, float, bool)):
                slots[key] = str(v)[:500]
    return intent, slots


def _parse_slots_only_from_llm_text(content: str) -> Optional[Dict[str, str]]:
    """解析 {\"slots\": {...}}，键须在白名单内。"""
    obj = _json_object_from_llm_text(content)
    if not obj:
        return None
    raw_slots = obj.get('slots')
    if not isinstance(raw_slots, dict):
        return None
    slots: Dict[str, str] = {}
    for k, v in raw_slots.items():
        key = SLOT_KEY_ALIASES.get(str(k).strip(), str(k).strip())
        if key not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        if v is None:
            continue
        if isinstance(v, str):
            vv = v.strip()
            if vv:
                slots[key] = vv[:500]
        elif isinstance(v, (int, float, bool)):
            slots[key] = str(v)[:500]
    return slots


def _dashscope_fallback_intent_slots(_user_text: str) -> tuple[str, Dict[str, str]]:
    """无密钥或 API 失败时的保守回退。"""
    return 'general_chat', {}


def _canonical_slot_key(key: str) -> str:
    return SLOT_KEY_ALIASES.get((key or '').strip(), (key or '').strip())


def _normalize_date_text(text: str) -> str:
    t = (text or '').strip()
    replacements = {
        '今儿': '今天',
        '今天儿': '今天',
        '明儿': '明天',
        '后儿': '后天',
        '早上': '早上',
        '上午': '上午',
        '中午': '中午',
        '下午': '下午',
        '晚上': '晚上',
    }
    for src, dst in replacements.items():
        t = t.replace(src, dst)
    t = t.replace('明天早上', '明天早上').replace('今天早上', '今天早上').replace('明天上午', '明天上午')
    return t.strip(' ，。！？!?,.')


def _normalize_city_text(text: str) -> str:
    t = (text or '').strip()
    t = re.sub(r'(?:市|省|县|区|自治州|自治区|特别行政区)$', '', t)
    t = t.replace('成都哈', '成都')
    t = t.replace('上海市', '上海')
    return t.strip(' ，。！？!?,.')


def _extract_residence_city_from_text(text: str) -> str:
    raw = str(text or '').strip()
    if not raw:
        return ''
    patterns = [
        r'(?:用户|我|你)(?:现在|目前|长期|一直|就)?住在([A-Za-z\u4e00-\u9fff]{2,16})',
        r'(?:用户|我|你)(?:家|所在地|地址|住址)在([A-Za-z\u4e00-\u9fff]{2,16})',
        r'(?:用户|我|你)(?:所在地|居住地|常住地)(?:是|为)?([A-Za-z\u4e00-\u9fff]{2,16})',
    ]
    for pattern in patterns:
        m = re.search(pattern, raw)
        if not m:
            continue
        city = _normalize_city_text(m.group(1))
        if city:
            return city
    return ''


def _normalize_symptom_text(text: str) -> str:
    t = (text or '').strip()
    replacements = {
        '脑壳昏': '头晕',
        '脑壳有点昏': '头晕',
        '头昏': '头晕',
        '胸口闷起': '胸闷',
        '胸口闷气': '胸闷',
        '闷气': '胸闷',
        '胸闷不舒服': '胸闷',
        '胸闷难受': '胸闷',
    }
    for src, dst in replacements.items():
        t = t.replace(src, dst)
    if t.startswith('头晕') or t.startswith('胸闷'):
        t = re.sub(r'^(头晕|胸闷)(有点|一点|些|些许|不舒服|难受|闷|昏)*', r'\1', t)
    return t.strip(' ，。！？!?,.')


def _normalize_content_type_text(text: str) -> str:
    t = (text or '').strip()
    mapping = {
        '摆个故事给我听': 'story',
        '故事': 'story',
        '新闻': 'news',
        '音乐': 'music',
        '听歌': 'music',
        '舒缓': 'soothing',
        '舒缓点的内容': 'soothing',
    }
    for src, dst in mapping.items():
        if src in t:
            return dst
    return t


def _normalize_music_mood_text(text: str) -> str:
    t = (text or '').strip()
    if any(k in t for k in ('舒缓', '轻松', '安静', '慢一点', '放松')):
        return '舒缓'
    if any(k in t for k in ('欢快', '高兴', '热闹')):
        return '欢快'
    return ''


def _rule_emotion_from_text(text: str) -> str:
    raw = (text or '').strip()
    if not raw:
        return 'neutral'
    negative_hints = (
        '难过',
        '伤心',
        '沮丧',
        '失落',
        '烦',
        '焦虑',
        '害怕',
        '生气',
        '不开心',
        '委屈',
        '心烦',
        '郁闷',
        '不舒服',
        '难受',
        '胸闷',
        '胸口闷',
        '闷气',
    )
    positive_hints = (
        '安逸',
        '开心',
        '高兴',
        '不错',
        '挺好',
        '很好',
        '满意',
        '轻松',
        '高兴得很',
    )
    if any(h in raw for h in negative_hints):
        return 'negative'
    if any(h in raw for h in positive_hints):
        return 'positive'
    if any(h in raw for h in ('想知道', '怎么', '为什么', '能不能', '可以吗')):
        return 'curious'
    return 'neutral'


def _clean_slot_value(intent: str, slot_key: str, value: str) -> str:
    intent = canonicalize_intent(intent)
    key = _canonical_slot_key(slot_key)
    v = (value or '').strip()
    if not v:
        return ''
    v = re.sub(r'\s+', '', v)
    if key in {'city', 'location'}:
        return _normalize_city_text(v)
    if key in {'date', 'time'}:
        return _normalize_date_text(v)
    if key in {'symptom'}:
        return _normalize_symptom_text(v)
    if key in {'content_type'}:
        return _normalize_content_type_text(v)
    if key in {'mood', 'style'} and intent in {'music_request', 'content_request'}:
        return _normalize_music_mood_text(v)
    if key in {'reminder_content', 'topic'}:
        t = v
        for filler in ('帮我', '给我', '提醒哈我', '提醒我', '提醒哈', '提醒一下', '一下', '哈', '噻', '嘛', '哇', '哦', '噢'):
            t = t.replace(filler, '')
        return t.strip(' ，。！？!?,.')
    return v.strip(' ，。！？!?,.')


def _normalize_slots_for_intent(intent: str, slots: Dict[str, str]) -> Dict[str, str]:
    intent = canonicalize_intent(intent)
    out: Dict[str, str] = {}
    for key, value in (slots or {}).items():
        ck = _canonical_slot_key(str(key))
        if ck not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        cleaned = _clean_slot_value(intent, ck, str(value))
        if cleaned:
            out[ck] = cleaned[:500]
    return out


def _slot_value_grounded_in_text(user_text: str, slot_key: str, value: str) -> bool:
    """槽位值须由用户原话支撑（防模型幻觉）。"""
    ut = (user_text or '').strip()
    val = (value or '').strip()
    if not ut or not val:
        return False
    if val in ut:
        return True
    key = _canonical_slot_key(slot_key)
    if key == 'symptom':
        for part in re.split(r'[，,、;；\s]+', val):
            p = part.strip()
            if len(p) >= 2 and p in ut:
                return True
        return any(s in ut for s in ('脑壳昏', '胸口闷起', '胸口闷气', '闷气'))
    if key == 'reminder_content':
        if len(val) >= 2 and val in ut:
            return True
        return bool(re.search(r'提醒.*(吃药|喝药|吃饭|休息|睡觉|复诊|喝水)', ut))
    if key == 'content_type':
        return any(h in ut for h in ('故事', '新闻', '音乐', '听歌', '舒缓', '内容'))
    if key == 'mood':
        return any(h in ut for h in ('舒缓', '轻松', '安静', '热闹', '欢快', '放松'))
    if key == 'city':
        base = val.rstrip('省市县区自治区特别行政区')
        if base and len(base) >= 2 and base in ut:
            return True
        if val + '市' in ut or val + '县' in ut or val + '区' in ut:
            return True
        return bool(re.fullmatch(r'[A-Za-z\u4e00-\u9fff]{2,8}', ut))
    if key in {'date', 'time'}:
        return any(h in ut for h in ('今天', '明天', '后天', '今儿', '明儿', '后儿', '早上', '上午', '下午', '晚上', '中午', '今晚'))
    if key == 'topic':
        return len(val) >= 2 and val in ut
    return val in ut


def _filter_slots_grounded_in_user_text(user_text: str, intent: str, slots: Dict[str, str]) -> Dict[str, str]:
    """只保留 schema 声明且能在用户话中佐证的槽位。"""
    schema = _intent_schema(intent)
    allowed_keys = set(tuple(schema.get('required_slots', ())) + tuple(schema.get('optional_slots', ())))
    if not slots or not allowed_keys:
        return {}
    out: Dict[str, str] = {}
    for k, v in slots.items():
        key = _canonical_slot_key(k)
        if key not in allowed_keys or key not in STRUCTURED_SLOT_KEYS_ALLOWED:
            continue
        if not isinstance(v, str) or not v.strip():
            continue
        vv = _clean_slot_value(intent, key, v)[:500]
        if not vv:
            continue
        if not _slot_value_grounded_in_text(user_text, key, vv):
            logger.info('slot dropped (not grounded in user text): intent=%s key=%s value=%s', intent, key, vv[:80])
            continue
        out[key] = vv
    return out


def _apply_intent_keyword_rescue(user_text: str, intent: str, slots: Dict[str, str]) -> tuple[str, Dict[str, str]]:
    """仅当 intent 为 general_chat 时，按 INTENT_KEYWORD_RESCUE_RULES 救回结构化意图；其它意图不覆盖百炼结果。"""
    intent = canonicalize_intent(intent)
    slots = _normalize_slots_for_intent(intent, slots)
    if intent != 'general_chat':
        return intent, _filter_slots_grounded_in_user_text(user_text, intent, slots)
    raw = user_text or ''
    for rule in INTENT_KEYWORD_RESCUE_RULES:
        if rule.target not in INTENT_LABELS_ALLOWED:
            continue
        if any(v in raw for v in rule.vetoes):
            continue
        if not any(h in raw for h in rule.hints):
            continue
        schema = _intent_schema(rule.target)
        allowed = set(tuple(schema.get('required_slots', ())) + tuple(schema.get('optional_slots', ())))
        merged = {k: v for k, v in slots.items() if k in allowed}
        return rule.target, _filter_slots_grounded_in_user_text(raw, rule.target, merged)
    return intent, slots


def _extract_memory_candidates_from_text(text: str) -> List[Dict[str, Any]]:
    raw = (text or '').strip()
    if not raw or MemoryExtractor is None:
        return []
    try:
        extractor = MemoryExtractor()
        records = extractor.extract(raw, '')
    except Exception as exc:
        logger.warning('memory extractor failed: %s', exc)
        return []
    candidates: List[Dict[str, Any]] = []
    for item in records or []:
        if not isinstance(item, dict):
            continue
        content = str(item.get('content') or '').strip()
        if not content:
            continue
        candidates.append(
            {
                'content': content,
                'memory_type': str(item.get('memory_type') or 'preference'),
                'importance': float(item.get('importance', 0.7) or 0.7),
                'metadata': dict(item.get('metadata') or {}),
            }
        )
    return candidates


def _looks_like_greeting_text(text: str) -> bool:
    raw = (text or '').strip()
    return bool(raw) and any(marker in raw for marker in _GREETING_MARKERS)


def _looks_like_question_text(text: str) -> bool:
    raw = (text or '').strip()
    if not raw:
        return False
    if '?' in raw or '？' in raw:
        return True
    return bool(re.search(r'(什么|哪[一二三四五六七八九十]?|怎么|多少|几|为什么|咋|吗|呢|是否|可不可以|行不行)', raw))


def _looks_like_action_request_text(text: str) -> bool:
    raw = (text or '').strip()
    if not raw:
        return False
    if any(marker in raw for marker in _ACTION_REQUEST_MARKERS):
        return True
    if any(marker in raw for marker in ('播放', '放', '推荐', '提醒', '查', '讲', '给我', '帮我', '来一首', '来点', '听一首', '听点', '听一下', '想听', '想看')):
        return any(marker in raw for marker in ('音乐', '歌', '新闻', '故事', '天气', '药', '内容', '一首', '一点', '点'))
    return False


def _looks_like_statement_text(text: str) -> bool:
    raw = (text or '').strip()
    if not raw:
        return False
    if _looks_like_question_text(raw):
        return False
    if any(marker in raw for marker in _MEMORY_STATEMENT_MARKERS):
        return True
    return bool(_extract_memory_candidates_from_text(raw))


def _detect_utterance_type(
    text: str,
    intent: str = 'general_chat',
    slots: Optional[Dict[str, str]] = None,
    pending_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    raw = (text or '').strip()
    intent = canonicalize_intent(intent)
    slots = _normalize_slots_for_intent(intent, slots or {})
    memory_candidates = _extract_memory_candidates_from_text(raw)
    pending = _normalize_pending_state(pending_state)
    pending_active = bool(pending) and bool(pending.get('active', True))
    statement_like = bool(memory_candidates) or _looks_like_statement_text(raw)

    if _looks_like_cancel_text(raw):
        utterance_type = 'cancel'
    elif not _looks_like_action_request_text(raw) and statement_like:
        utterance_type = 'statement'
    elif _looks_like_greeting_text(raw):
        utterance_type = 'greeting'
    elif pending_active and not _looks_like_action_request_text(raw):
        utterance_type = 'answer'
    elif _looks_like_action_request_text(raw) or intent in {'weather_query', 'news_query', 'reminder_create', 'health_consult', 'content_request', 'music_request', 'emergency'}:
        utterance_type = 'request'
    else:
        utterance_type = 'unknown'

    should_write_memory = utterance_type == 'statement'
    should_execute_action = utterance_type == 'request' and intent not in {'memory_update', 'general_chat'}
    requires_clarification = False
    if intent == 'music_request' and utterance_type == 'request':
        requires_clarification = not bool(slots.get('mood') or slots.get('style') or slots.get('scene'))
    elif intent == 'content_request' and utterance_type == 'request':
        requires_clarification = not bool(slots.get('content_type'))

    return {
        'utterance_type': utterance_type,
        'intent': 'memory_update' if utterance_type == 'statement' else intent,
        'slots': dict(slots),
        'memory_candidates': memory_candidates,
        'should_write_memory': should_write_memory,
        'should_execute_action': should_execute_action,
        'requires_clarification': requires_clarification,
    }


def _memory_content_to_ack_text(content: str) -> str:
    raw = str(content or '').strip()
    if not raw:
        return ''
    if raw.startswith('用户姓名是'):
        return f"你叫{raw.replace('用户姓名是', '', 1)}"
    if raw.startswith('用户现在住在'):
        return f"你现在住在{raw.replace('用户现在住在', '', 1)}"
    if raw.startswith('用户住在'):
        return f"你住在{raw.replace('用户住在', '', 1)}"
    if raw.startswith('用户的'):
        return f"你的{raw.replace('用户的', '', 1)}"
    if raw.startswith('用户'):
        return f"你{raw.replace('用户', '', 1)}"
    return raw


class DashScopeStructuredIntentSlots:
    """调用阿里云百炼 OpenAI 兼容接口：首轮 intent+slots；澄清轮仅补 slots。"""

    def __init__(self) -> None:
        self._endpoint = f'{DASHSCOPE_BASE_URL}/chat/completions'

    def extract(self, text: str) -> tuple[str, Dict[str, str]]:
        raw = text or ''
        t = raw.lower()
        if any(k in t for k in _EMERGENCY_KEYWORDS):
            return 'emergency', {}
        if not DASHSCOPE_API_KEY:
            logger.warning('dashscope intent_slots skipped: DASHSCOPE_API_KEY empty')
            return _dashscope_fallback_intent_slots(raw)

        allowed_intents = ', '.join(sorted(INTENT_LABELS_ALLOWED))
        allowed_slots = ', '.join(sorted(STRUCTURED_SLOT_KEYS_ALLOWED))
        system_prompt = (
            '你是语音助手的语义理解模块。根据用户输入，**只输出一行 JSON**，不要其它说明或 Markdown。\n'
            '格式：{"intent":"<标签>", "slots":{...}}\n\n'
            '**槽位铁律（必须遵守）**：\n'
            '- **严禁无中生有**：slots 里每个键的值必须能从**用户原话**中直接找到依据；'
            '不得猜测默认城市、不得用常识补全、不得填写用户未说过的地名/主题/事项/症状。\n'
            '- **不确定就不写**：用户没说清楚时，对应槽位键**不要出现在 slots 里**（可省略该键或 slots 为 {}），'
            '宁可留空交给系统追问，也不要臆造。\n'
            '- 仅允许对用户**已说出口**的内容做轻微规范化（如繁简、常见别名与用户表述一致时保留原词）。\n\n'
            f'intent 必须且只能是其中之一：{allowed_intents}\n'
            f'slots 只使用这些键（不需要的键不要写）：{allowed_slots}\n'
            '填槽规则（均须在用户话中有依据）：\n'
            '- weather_query：仅当用户**明确提到**具体城市/地区名（或「这儿/本地」等且话里能认定与地点相关）时才填 city；'
            '若只问「天气怎么样」而未提地点，**不要写 city**。\n'
            '- news_query：仅当用户**明确提到**新闻主题或类别时才填 topic；否则不写。\n'
            '- reminder_create：仅当用户**明确说出**要提醒的具体事情时才填 reminder_content；明确时间才填 time/date；否则不写。\n'
            '- health_consult：仅当用户**描述**了症状或不适时才填 symptom；否则不写。\n'
            '- content_request：用户明确要故事、新闻、陪伴内容时才填 content_type/topic/mood；不要把偏好陈述当成请求。\n'
            '- music_request：仅当用户明确要求播放、推荐、听一首音乐时才填 mood/style/scene；\n'
            '  如果用户只是表达「我喜欢/我不喜欢/我比较喜欢」某种音乐风格，应该判为 memory_update 而不是 music_request。\n'
            '- memory_update：用户在陈述长期事实、偏好、习惯、家人信息、住址、健康状态时使用。\n'
            '- general_chat / emergency：slots 一般为 {}\n\n'
            'intent 含义：\n'
            '- emergency：急救、生命危险、严重外伤、晕倒、跌倒需救助等\n'
            '- weather_query：查天气、气温、下雨等\n'
            '- news_query：新闻、头条、热点\n'
            '- reminder_create：提醒、闹钟、待办、叫我做什么\n'
            '- content_request：故事、新闻、舒缓内容、陪伴内容请求\n'
            '- music_request：播放音乐、点歌、推荐一首歌、让我听音乐\n'
            '- memory_update：长期事实或偏好陈述，不执行动作，只进入记忆写入\n'
            '- health_consult：症状咨询、血压血糖心率体温不适等非急救健康问讯\n'
            '- general_chat：不属于以上类别的闲聊或其它'
        )
        payload = {
            'model': INTENT_LLM_MODEL,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': raw},
            ],
            'temperature': INTENT_LLM_TEMPERATURE,
            'max_tokens': INTENT_LLM_MAX_TOKENS,
            'enable_thinking': False,
        }
        headers = {
            'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
            'Content-Type': 'application/json',
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=INTENT_LLM_TIMEOUT,
            )
        except requests.RequestException as e:
            logger.warning(
                'dashscope intent_slots request error: %s (%.0f ms)',
                e,
                (time.perf_counter() - t0) * 1000,
            )
            return _dashscope_fallback_intent_slots(raw)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            snip = (resp.text or '')[:400]
            logger.warning(
                'dashscope intent_slots http status=%s wall_ms=%.0f body_snip=%s',
                resp.status_code,
                elapsed_ms,
                snip,
            )
            return _dashscope_fallback_intent_slots(raw)

        try:
            body = resp.json()
        except json.JSONDecodeError:
            logger.warning('dashscope intent_slots invalid json body wall_ms=%.0f', elapsed_ms)
            return _dashscope_fallback_intent_slots(raw)

        choices = body.get('choices') if isinstance(body, dict) else None
        if not choices or not isinstance(choices, list):
            logger.warning('dashscope intent_slots missing choices wall_ms=%.0f', elapsed_ms)
            return _dashscope_fallback_intent_slots(raw)

        msg = choices[0].get('message', {}) if isinstance(choices[0], dict) else {}
        content = (msg.get('content') or '') if isinstance(msg, dict) else ''
        parsed = _parse_intent_slots_from_llm_text(content)
        if parsed:
            it, sl = parsed
            logger.info(
                'dashscope intent_slots ok intent=%s slots_keys=%s wall_ms=%.0f',
                it,
                list(sl.keys()),
                elapsed_ms,
            )
            return it, sl

        logger.warning(
            'dashscope intent_slots parse failed wall_ms=%.0f content_snip=%s',
            elapsed_ms,
            (content or '')[:200],
        )
        return _dashscope_fallback_intent_slots(raw)

    def extract_clarification_slots(
        self, intent: str, missing_slots: List[str], text: str
    ) -> Dict[str, str]:
        """澄清轮：在已确定意图下仅向模型索取 slots 片段。"""
        raw = text or ''
        if not missing_slots:
            return {}
        if not DASHSCOPE_API_KEY:
            logger.warning('dashscope clarification_slots skipped: DASHSCOPE_API_KEY empty')
            return {}

        ms = '、'.join(missing_slots)
        allowed = '、'.join(sorted(STRUCTURED_SLOT_KEYS_ALLOWED))
        system_prompt = (
            f'你是语音助手的槽位补全模块。已确定意图为「{intent}」，尚未填写的槽位：{ms}。\n'
            '用户本轮回复可能是简短补充。请只输出一行 JSON，不要其它说明或 Markdown。\n'
            f'格式：{{"slots":{{...}}}}；slots 的键只能从：{allowed} 中选取。\n'
            '**严禁无中生有**：每个槽位值必须**直接来自本轮用户输入原文**；不得猜测、不得用默认城市/默认主题补全；'
            '若用户仍未说出可对应缺失槽位的内容，**不要写该键**。\n'
            '若本轮无法可靠补任何槽，输出 {"slots":{}} 。'
        )
        payload = {
            'model': INTENT_LLM_MODEL,
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': raw},
            ],
            'temperature': INTENT_LLM_TEMPERATURE,
            'max_tokens': INTENT_LLM_MAX_TOKENS,
            'enable_thinking': False,
        }
        headers = {
            'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
            'Content-Type': 'application/json',
        }
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                self._endpoint,
                json=payload,
                headers=headers,
                timeout=INTENT_LLM_TIMEOUT,
            )
        except requests.RequestException as e:
            logger.warning(
                'dashscope clarification_slots request error: %s (%.0f ms)',
                e,
                (time.perf_counter() - t0) * 1000,
            )
            return {}

        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            logger.warning(
                'dashscope clarification_slots http status=%s wall_ms=%.0f',
                resp.status_code,
                elapsed_ms,
            )
            return {}

        try:
            body = resp.json()
        except json.JSONDecodeError:
            logger.warning('dashscope clarification_slots invalid json body wall_ms=%.0f', elapsed_ms)
            return {}

        choices = body.get('choices') if isinstance(body, dict) else None
        if not choices or not isinstance(choices, list):
            logger.warning('dashscope clarification_slots missing choices wall_ms=%.0f', elapsed_ms)
            return {}

        msg = choices[0].get('message', {}) if isinstance(choices[0], dict) else {}
        content = (msg.get('content') or '') if isinstance(msg, dict) else ''
        parsed = _parse_slots_only_from_llm_text(content)
        if parsed is not None:
            logger.info(
                'dashscope clarification_slots ok keys=%s wall_ms=%.0f',
                list(parsed.keys()),
                elapsed_ms,
            )
            return parsed

        logger.warning(
            'dashscope clarification_slots parse failed wall_ms=%.0f content_snip=%s',
            elapsed_ms,
            (content or '')[:200],
        )
        return {}


class SlotExtractor:
    """必填槽位校验（规则来自 INTENT_REQUIRED_SLOTS）。"""

    def missing_required(self, intent: str, slots: Dict[str, str]) -> List[str]:
        required = INTENT_REQUIRED_SLOTS.get(intent, ())
        return [k for k in required if not slots.get(k)]


CLARIFICATION_PROMPTS: Dict[str, str] = {
    'weather_query': '你想查询哪个城市的天气？',
    'news_query': '你想了解哪一类新闻？比如养老、健康、时政。',
    'reminder_create': '你希望我提醒你做什么事情？',
    'health_consult': '你现在主要有哪些不舒服的症状？',
    'content_request': '你想听故事、新闻、音乐，还是其他内容？',
    'music_request': '你想要什么感觉的音乐？比如舒缓、欢快、安静。',
}


class ClarificationService:
    """当关键槽位缺失时，生成单轮追问。"""

    def make_question(self, intent: str, missing_slots: List[str]) -> str:
        if not missing_slots:
            return ''
        tpl = CLARIFICATION_PROMPTS.get(intent)
        if tpl:
            return tpl
        return f"我还缺少这些信息：{', '.join(missing_slots)}，请补充一下。"


def _build_clarification_question(intent: str, missing_slots: List[str]) -> str:
    intent = canonicalize_intent(intent)
    prompts = INTENT_SLOT_PROMPTS.get(intent, {})
    for slot in missing_slots:
        prompt = prompts.get(slot)
        if prompt:
            return prompt
    return ClarificationService().make_question(intent, missing_slots)


def _build_pending_clarification_state(
    intent: str,
    slots: Dict[str, str],
    missing_slots: List[str],
    question: str,
    turn_id: int,
    ttl_turns: int = 2,
) -> Dict[str, Any]:
    return {
        'active': True,
        'intent': canonicalize_intent(intent),
        'missing_slots': list(missing_slots),
        'filled_slots': dict(slots),
        'question': question,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'turn_id': int(turn_id),
        'ttl_turns': int(ttl_turns),
    }


def _normalize_pending_state(pending: Mapping[str, Any] | None) -> Dict[str, Any]:
    if not isinstance(pending, Mapping):
        return {}
    return {
        'active': bool(pending.get('active', True)),
        'intent': canonicalize_intent(pending.get('intent')),
        'missing_slots': list(pending.get('missing_slots') or []),
        'filled_slots': dict(pending.get('filled_slots') or pending.get('slots') or {}),
        'question': str(pending.get('question') or ''),
        'created_at': str(pending.get('created_at') or ''),
        'turn_id': int(pending.get('turn_id') or 0),
        'ttl_turns': max(1, int(pending.get('ttl_turns') or 2)),
    }


def resolve_pending_clarification(
    user_text: str,
    pending_state: Mapping[str, Any] | None,
    *,
    intent_detector: Optional[Any] = None,
    slot_resolver: Optional[Any] = None,
    current_turn_id: int = 0,
) -> Dict[str, Any]:
    """通用 pending clarification 解析器。

    返回结构包含 cancelled / switched_intent / resolved / pending / intent / slots / missing_slots / question / debug。
    """
    raw = (user_text or '').strip()
    pending = _normalize_pending_state(pending_state)
    pending_intent = canonicalize_intent(pending.get('intent'))
    filled_slots = _normalize_slots_for_intent(pending_intent, pending.get('filled_slots') or {})
    pending_missing = [slot for slot in (pending.get('missing_slots') or []) if slot]
    ttl_turns = max(1, int(pending.get('ttl_turns') or 2))
    age_turns = max(0, int(current_turn_id) - int(pending.get('turn_id') or 0)) if current_turn_id else 0

    def _result(
        *,
        cancelled: bool = False,
        switched_intent: bool = False,
        resolved: bool = False,
        intent: str = pending_intent,
        slots: Optional[Dict[str, str]] = None,
        missing_slots: Optional[List[str]] = None,
        question: str = '',
        pending_next: Optional[Dict[str, Any]] = None,
        terminal_response: str = '',
        reason: str = '',
    ) -> Dict[str, Any]:
        return {
            'cancelled': cancelled,
            'switched_intent': switched_intent,
            'resolved': resolved,
            'intent': canonicalize_intent(intent),
            'slots': dict(slots or {}),
            'missing_slots': list(missing_slots or []),
            'question': question,
            'pending': pending_next,
            'terminal_response': terminal_response,
            'reason': reason,
            'debug': {
                'pending_intent': pending_intent,
                'pending_missing_slots': list(pending_missing),
                'pending_age_turns': age_turns,
                'pending_ttl_turns': ttl_turns,
            },
        }

    if not pending or not pending.get('active', True):
        return _result(reason='no_pending', pending_next=None, slots={}, missing_slots=[], resolved=False)

    if ttl_turns and age_turns > ttl_turns:
        return _result(reason='expired', pending_next=None, slots={}, missing_slots=[], resolved=False)

    if _looks_like_cancel_text(raw):
        return _result(
            cancelled=True,
            resolved=True,
            pending_next=None,
            terminal_response='好的，已取消。',
            reason='explicit_cancel',
            slots=filled_slots,
            missing_slots=pending_missing,
        )

    detected_intent = 'general_chat'
    detected_slots: Dict[str, str] = {}
    if callable(intent_detector):
        try:
            detected_intent, detected_slots = intent_detector(raw)
        except Exception:
            detected_intent, detected_slots = 'general_chat', {}
    detected_intent = canonicalize_intent(detected_intent)
    detected_slots = _normalize_slots_for_intent(detected_intent, detected_slots)
    rule_intent = canonicalize_intent(_rule_intent(raw))
    candidate_intent = detected_intent if detected_intent != 'general_chat' else rule_intent
    candidate_slots = dict(detected_slots)
    if rule_intent not in {'general_chat', 'chat'} and rule_intent != detected_intent:
        candidate_intent = rule_intent
        candidate_slots = _normalize_slots_for_intent(rule_intent, candidate_slots)

    switch_to_new_intent = False
    if candidate_intent not in {'general_chat', 'chat', pending_intent}:
        if candidate_slots or rule_intent == candidate_intent:
            switch_to_new_intent = True

    if switch_to_new_intent:
        intent = candidate_intent
        slots = _normalize_slots_for_intent(intent, candidate_slots)
        local_slots = _extract_local_slots_for_intent(raw, intent)
        for key, value in local_slots.items():
            slots.setdefault(key, value)
        slots = _filter_slots_grounded_in_user_text(raw, intent, slots)
        missing_slots = _determine_missing_slots(intent, slots, raw)
        if missing_slots:
            question = _build_clarification_question(intent, missing_slots)
            pending_next = _build_pending_clarification_state(
                intent, slots, missing_slots, question, current_turn_id or pending.get('turn_id', 0), ttl_turns
            )
            return _result(
                switched_intent=True,
                intent=intent,
                slots=slots,
                missing_slots=missing_slots,
                question=question,
                pending_next=pending_next,
                reason='switch_to_new_intent_pending',
            )
        return _result(
            switched_intent=True,
            resolved=True,
            intent=intent,
            slots=slots,
            missing_slots=[],
            pending_next=None,
            reason='switch_to_new_intent_complete',
        )

    intent = pending_intent
    new_slots: Dict[str, str] = {}
    llm_clarification_slots: Dict[str, str] = {}
    if callable(slot_resolver):
        try:
            llm_clarification_slots = slot_resolver(intent, pending_missing, raw) or {}
        except Exception:
            llm_clarification_slots = {}
    for source in (
        detected_slots if detected_intent in {intent, 'general_chat'} else {},
        llm_clarification_slots,
        _extract_local_slots_for_intent(raw, intent, pending_missing),
    ):
        for key, value in source.items():
            if value:
                new_slots.setdefault(key, value)
    new_slots = _filter_slots_grounded_in_user_text(raw, intent, _normalize_slots_for_intent(intent, new_slots))
    slots = _normalize_slots_for_intent(intent, {**filled_slots, **new_slots})
    missing_slots = _determine_missing_slots(intent, slots, raw)
    if not missing_slots:
        return _result(
            resolved=True,
            intent=intent,
            slots=slots,
            missing_slots=[],
            pending_next=None,
            reason='pending_resolved',
        )

    question = _build_clarification_question(intent, missing_slots)
    pending_next = _build_pending_clarification_state(intent, slots, missing_slots, question, pending.get('turn_id') or current_turn_id, ttl_turns)
    return _result(
        resolved=False,
        intent=intent,
        slots=slots,
        missing_slots=missing_slots,
        question=question,
        pending_next=pending_next,
        reason='pending_still_missing',
    )


def _looks_like_greeting_or_ack(text: str) -> bool:
    t = re.sub(r'[\s，。！？!?,.]+', '', text or '')
    return t in {'你好', '您好', '嗨', '在吗', '谢谢', '好的', '好', '嗯', '哦'}


def _looks_like_cancel_text(text: str) -> bool:
    t = re.sub(r'[\s，。！？!?,.]+', '', text or '')
    return any(k in t for k in ('算了', '不用了', '取消', '别问了', '不要了', '不需要了', '作罢', '停止'))


def _strip_common_task_prefix(text: str) -> str:
    t = (text or '').strip()
    t = re.sub(r'^[，。！？!?,.\s]+', '', t)
    patterns = [
        r'^(?:我希望你|请你|麻烦你|帮我|给我)?(?:设置一个)?(?:记得提醒我|提醒我|叫我|提醒|闹钟)',
        r'^(?:我想|我要|帮我)?(?:设个|设置)?(?:提醒|闹钟|待办)',
    ]
    for pattern in patterns:
        t = re.sub(pattern, '', t).strip()
    return t.strip(' ，。！？!?,.')


def _extract_time_from_text(text: str) -> str:
    raw = (text or '').strip()
    if not raw:
        return ''
    patterns = [
        r'(今儿|今天|明儿|明天|后儿|后天)?(早上|上午|中午|下午|晚上)',
        r'(今儿|今天|明儿|明天|后儿|后天)',
        r'(\d{1,2}点半|\d{1,2}点\d{1,2}分|\d{1,2}点)',
    ]
    for pattern in patterns:
        m = re.search(pattern, raw)
        if m:
            return ''.join(part for part in m.groups() if part)
    return ''


def _extract_reminder_content_from_text(text: str) -> str:
    raw = (text or '').strip()
    if not raw:
        return ''
    t = raw
    for token in ('提醒哈我', '提醒我', '帮我', '给我', '提醒一下', '一下', '哈', '噻', '嘛', '哇', '哦', '噢'):
        t = t.replace(token, '')
    t = re.sub(r'(今儿|今天|明儿|明天|后儿|后天)?(早上|上午|中午|下午|晚上)?', '', t, count=1)
    t = t.strip(' ，。！？!?,.')
    if t and len(t) <= 20:
        return t
    return ''


def _extract_city_from_text(text: str) -> str:
    raw = text or ''
    raw_clean = re.sub(r'[\s，。！？!?,.]+', '', raw)
    if raw_clean and len(raw_clean) <= 8 and re.fullmatch(r'[A-Za-z\u4e00-\u9fff]{2,8}', raw_clean):
        if any(k in raw_clean for k in ('天气', '气温', '温度', '怎么样', '如何', '咋样')):
            return ''
        return _normalize_city_text(raw_clean)
    patterns = [
        r'(?:今天|明天|后天|现在|当前)?\s*([A-Za-z\u4e00-\u9fff]{2,12}?)(?:市|县|区)?(?:的)?(?:天气|气温|温度|空气质量|下雨|下雪|冷不冷|热不热)',
        r'(?:查一下|看看|查询)?\s*([A-Za-z\u4e00-\u9fff]{2,12}?)(?:市|县|区)?(?:的)?(?:天气|气温|温度)',
    ]
    stop_words = {'今天', '明天', '后天', '现在', '当前', '本地', '当地', '这里', '这边'}
    for pattern in patterns:
        m = re.search(pattern, raw)
        if not m:
            continue
        city = m.group(1).strip()
        city = re.sub(r'^(今天|明天|后天|现在|当前)', '', city).strip()
        city = city.rstrip('省市县区')
        if any(k in city for k in ('天气', '气温', '温度', '怎么样', '如何', '咋样')):
            continue
        if city and city not in stop_words and len(city) >= 2:
            return city
    return ''


def _extract_topic_from_text(text: str) -> str:
    raw = (text or '').strip()
    m = re.search(r'([\u4e00-\u9fffA-Za-z0-9]{2,20})(?:新闻|头条|热点|资讯)', raw)
    if m:
        topic = m.group(1).strip()
        topic = re.sub(r'^(今天|最近|当前|看看|查一下)', '', topic).strip()
        if topic:
            return topic
    m = re.search(r'(?:新闻|头条|热点|资讯).{0,4}(?:关于|有关|看看|查一下)?([\u4e00-\u9fffA-Za-z0-9]{2,20})', raw)
    return m.group(1).strip() if m else ''


def _extract_symptom_from_text(text: str) -> str:
    raw = (text or '').strip()
    if not raw:
        return ''
    hints = ('头疼', '头痛', '头晕', '发烧', '发热', '咳嗽', '胸闷', '胸口闷', '气短', '喘不过气', '血压', '血糖', '心率', '不舒服', '难受', '失眠', '脑壳昏')
    if any(h in raw for h in hints):
        return _normalize_symptom_text(raw[:80])
    return ''


def _intent_has_required_slots(intent: str, slots: Dict[str, str]) -> List[str]:
    return SlotExtractor().missing_required(canonicalize_intent(intent), slots)


def _determine_missing_slots(intent: str, slots: Dict[str, str], user_text: str = '') -> List[str]:
    intent = canonicalize_intent(intent)
    missing = list(_intent_has_required_slots(intent, slots))
    if intent == 'music_request' and not (slots.get('mood') or slots.get('style') or slots.get('scene')):
        missing.append('mood')
    if intent == 'content_request' and not slots.get('content_type'):
        missing.append('content_type')
    # 保留顺序并去重
    return list(dict.fromkeys([slot for slot in missing if slot]))


def _extract_local_slots_for_intent(
    user_text: str,
    intent: str,
    missing_slots: Optional[List[str]] = None,
) -> Dict[str, str]:
    """本地保守槽位补全。用于 LLM 结构化接口失败时避免普通对话卡在追问。"""
    intent = canonicalize_intent(intent)
    if missing_slots is None:
        wanted = set(INTENT_REQUIRED_SLOTS.get(intent, ())) | set(INTENT_OPTIONAL_SLOTS.get(intent, ()))
    else:
        wanted = set(missing_slots)
    slots: Dict[str, str] = {}
    raw = (user_text or '').strip()
    if not raw:
        return slots
    if (not wanted or 'city' in wanted) and intent == 'weather_query':
        city = _normalize_city_text(_extract_city_from_text(raw))
        if city:
            slots['city'] = city
    if (not wanted or 'date' in wanted) and intent == 'weather_query':
        date = _extract_time_from_text(raw)
        if date:
            slots['date'] = _normalize_date_text(date)
    if (not wanted or 'topic' in wanted) and intent == 'news_query':
        topic = _extract_topic_from_text(raw)
        if topic:
            slots['topic'] = topic
    if (not wanted or 'reminder_content' in wanted) and intent == 'reminder_create':
        content = _extract_reminder_content_from_text(raw)
        if content and content not in {'我', '你', '俺'}:
            slots['reminder_content'] = content[:80]
    if (not wanted or 'time' in wanted) and intent == 'reminder_create':
        time_text = _extract_time_from_text(raw)
        if time_text:
            slots['time'] = _normalize_date_text(time_text)
    if (not wanted or 'date' in wanted) and intent == 'reminder_create':
        date_text = _extract_time_from_text(raw)
        if date_text:
            slots['date'] = _normalize_date_text(date_text)
    if (not wanted or 'symptom' in wanted) and intent == 'health_consult':
        symptom = _extract_symptom_from_text(raw)
        if symptom:
            slots['symptom'] = symptom
    if (not wanted or 'content_type' in wanted) and intent == 'content_request':
        if any(h in raw for h in ('故事', '摆个', '讲个', '讲一段')):
            slots['content_type'] = 'story'
        elif any(h in raw for h in ('新闻', '头条', '热点')):
            slots['content_type'] = 'news'
        elif any(h in raw for h in ('音乐', '听歌', '歌曲')):
            slots['content_type'] = 'music'
        elif any(h in raw for h in ('舒缓', '轻松', '安静', '放松')):
            slots['content_type'] = 'soothing'
    if (not wanted or 'mood' in wanted) and intent in {'music_request', 'content_request'}:
        mood = _normalize_music_mood_text(raw)
        if mood:
            slots['mood'] = mood
    return slots


def _should_cancel_pending_clarification(text: str, pending: Dict[str, Any]) -> bool:
    """用户开了新话题时取消旧追问，避免旧缺槽状态污染后续正常对话。"""
    raw = (text or '').strip()
    if not raw:
        return False
    return _looks_like_cancel_text(raw)


class UnitsAnomalyDetector:
    """边缘传感器指标异常检测（Units）。"""

    def detect(self, units: Dict[str, Any]) -> Dict[str, Any]:
        alerts: List[str] = []
        risk_level = 'low'
        if not units:
            return {'alerts': alerts, 'risk_level': risk_level}

        hr = self._to_float(units.get('heart_rate'))
        rr = self._to_float(units.get('respiration'))
        bt = self._to_float(units.get('body_temp'))

        if hr is not None and (hr < 45 or hr > 130):
            alerts.append(f'心率异常({hr})')
        if rr is not None and (rr < 8 or rr > 30):
            alerts.append(f'呼吸频率异常({rr})')
        if bt is not None and (bt < 35.0 or bt > 39.0):
            alerts.append(f'体温异常({bt})')

        if any('异常' in a for a in alerts):
            risk_level = 'medium'
        if (hr is not None and (hr < 40 or hr > 150)) or (rr is not None and (rr < 6 or rr > 35)) or (bt is not None and bt > 39.5):
            risk_level = 'high'
        return {'alerts': alerts, 'risk_level': risk_level}

    def _to_float(self, value: Any) -> Optional[float]:
        try:
            return float(value)
        except Exception:
            return None


try:  # 固定意图契约覆盖旧兼容实现，供后续 ChatGraph 运行时使用。
    from .intent_contract import (
        FIXED_INTENTS,
        INTENT_LABELS_ALLOWED,
        INTENT_OPTIONAL_SLOTS,
        INTENT_REQUIRED_SLOTS,
        INTENT_SCHEMAS,
        INTENT_SLOT_PROMPTS,
        SLOT_KEY_ALIASES,
        STRUCTURED_SLOT_KEYS_ALLOWED,
        STRONG_ACTION_INTENTS,
        SOFT_SEMANTIC_INTENTS,
        UTTERANCE_TYPES,
        ClarificationService,
        DashScopeStructuredIntentSlots,
        IntentDetectionResult,
        SlotExtractor,
        _EMERGENCY_KEYWORDS,
        _apply_intent_keyword_rescue,
        _build_clarification_question,
        _build_pending_clarification_state,
        _canonical_slot_key,
        _clean_slot_value,
        _dashscope_fallback_intent_slots,
        _detect_utterance_type,
        _determine_missing_slots,
        _extract_city_from_text,
        _extract_local_slots_for_intent,
        _extract_memory_candidates_from_text,
        _extract_reminder_content_from_text,
        _extract_symptom_from_text,
        _extract_time_from_text,
        _extract_topic_from_text,
        _filter_slots_grounded_in_user_text,
        _intent_schema,
        _json_object_from_llm_text,
        _looks_like_action_request_text,
        _looks_like_cancel_text,
        _looks_like_greeting_or_ack,
        _looks_like_greeting_text,
        _looks_like_question_text,
        _looks_like_statement_text,
        _normalize_city_text,
        _normalize_content_type_text,
        _normalize_date_text,
        _normalize_music_mood_text,
        _normalize_pending_state,
        _normalize_slots_for_intent,
        _normalize_symptom_text,
        _parse_intent_slots_from_llm_text,
        _parse_slots_only_from_llm_text,
        _should_cancel_pending_clarification,
        build_intent_system_prompt,
        build_prompt_summary,
        canonicalize_intent,
        check_missing_slots,
        coerce_intent_detection_result,
        extract_date,
        extract_location,
        extract_time,
        is_today_like,
        normalize_intent_name,
        normalize_slots_for_intent,
        resolve_pending_clarification,
        validate_intent_payload,
    )
except Exception:  # pragma: no cover - script-style import fallback
    from intent_contract import (  # type: ignore
        FIXED_INTENTS,
        INTENT_LABELS_ALLOWED,
        INTENT_OPTIONAL_SLOTS,
        INTENT_REQUIRED_SLOTS,
        INTENT_SCHEMAS,
        INTENT_SLOT_PROMPTS,
        SLOT_KEY_ALIASES,
        STRUCTURED_SLOT_KEYS_ALLOWED,
        STRONG_ACTION_INTENTS,
        SOFT_SEMANTIC_INTENTS,
        UTTERANCE_TYPES,
        ClarificationService,
        DashScopeStructuredIntentSlots,
        IntentDetectionResult,
        SlotExtractor,
        _EMERGENCY_KEYWORDS,
        _apply_intent_keyword_rescue,
        _build_clarification_question,
        _build_pending_clarification_state,
        _canonical_slot_key,
        _clean_slot_value,
        _dashscope_fallback_intent_slots,
        _detect_utterance_type,
        _determine_missing_slots,
        _extract_city_from_text,
        _extract_local_slots_for_intent,
        _extract_memory_candidates_from_text,
        _extract_reminder_content_from_text,
        _extract_symptom_from_text,
        _extract_time_from_text,
        _extract_topic_from_text,
        _filter_slots_grounded_in_user_text,
        _intent_schema,
        _json_object_from_llm_text,
        _looks_like_action_request_text,
        _looks_like_cancel_text,
        _looks_like_greeting_or_ack,
        _looks_like_greeting_text,
        _looks_like_question_text,
        _looks_like_statement_text,
        _normalize_city_text,
        _normalize_content_type_text,
        _normalize_date_text,
        _normalize_music_mood_text,
        _normalize_pending_state,
        _normalize_slots_for_intent,
        _normalize_symptom_text,
        _parse_intent_slots_from_llm_text,
        _parse_slots_only_from_llm_text,
        _should_cancel_pending_clarification,
        build_intent_system_prompt,
        build_prompt_summary,
        canonicalize_intent,
        check_missing_slots,
        coerce_intent_detection_result,
        extract_date,
        extract_location,
        extract_time,
        is_today_like,
        normalize_intent_name,
        normalize_slots_for_intent,
        resolve_pending_clarification,
        validate_intent_payload,
    )


class ActionExecutor:
    """动作执行器：普通动作 + 高风险干预。"""

    def __init__(self, reminder_tool: Optional[Any] = None) -> None:
        self._reminder_tool = reminder_tool

    def execute(self, state: 'ChatState') -> Dict[str, Any]:
        intent = canonicalize_intent(state.get('intent', 'chat'))
        slots = state.get('slots', {})
        emotion = state.get('emotion', 'neutral')
        risk_level = state.get('risk_level', 'low')
        units_alerts = state.get('units_alerts', [])
        user_text = state.get('user_text', '')
        high_risk_words = ['救命', '危险', '胸口剧痛', '胸口很痛', '心脏很痛', '呼吸困难', '喘不过气', '喘不上气', '晕倒', '昏倒', '失去意识', '跌倒', '出血']
        text_high_risk = any(k in user_text for k in high_risk_words)

        if intent == 'health_emergency' or (intent == 'health_consult' and text_high_risk) or risk_level == 'high' or text_high_risk:
            return {
                'action_type': 'high_risk_intervention',
                'severity': 'high',
                'notify_targets': ['家属', '护理中心'],
                'result': '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。',
            }

        if risk_level == 'medium' or (emotion == 'negative' and units_alerts):
            return {
                'action_type': 'safety_followup',
                'severity': 'medium',
                'notify_targets': [],
                'result': f"检测到风险信号（{'; '.join(units_alerts) if units_alerts else '用户负向情绪'}），建议尽快复测并由家属关注。",
            }

        reminder_text = state.get('normalized_text') or user_text
        reminder_requested = bool(
            intent == 'reminder_create'
            or (looks_like_reminder_tool_request is not None and looks_like_reminder_tool_request(reminder_text))
        )
        if reminder_requested and self._reminder_tool is not None:
            reminder_user_id = resolve_session_id(str(state.get('session_id') or 'default'))
            return dict(
                self._reminder_tool.execute(
                    'dispatch_text',
                    {
                        'user_id': reminder_user_id,
                        'session_id': reminder_user_id,
                        'text': reminder_text,
                    },
                )
            )

        if not state.get('should_execute_action', False):
            return {
                'action_type': 'no_action',
                'severity': 'low',
                'notify_targets': [],
                'result': '无需执行外部动作。',
            }

        if intent in {'weather_query', 'content_request', 'health_consult'}:
            return {
                'action_type': 'mcp_content_service',
                'severity': 'low',
                'notify_targets': [],
                'result': '已通过内容服务完成信息类查询。',
            }

        if intent == 'reminder_create':
            return {
                'action_type': 'normal_action',
                'severity': 'low',
                'notify_targets': [],
                'result': '提醒工具暂时不可用，请稍后再试。',
            }

        return {
            'action_type': 'normal_action',
            'severity': 'low',
            'notify_targets': [],
            'result': '已完成普通对话动作。',
        }


class ChatState(TypedDict):
    """LangGraph 状态，对齐用户提供的 Mermaid 目标流程图（支持 clarification 回路、memory_retriever 独立节点、llm决策中枢多输入汇聚、MCP、response_generator 等）。"""

    session_id: str
    user_text: str
    raw_user_input: str
    asr_text: str
    raw_text: str
    normalized_text: str  # 方言归一化 + 口语修正后的文本 (C)
    flow_version: str
    final_react_enabled: bool
    graph_source: str
    emotion_preset: str
    emotion: str  # G 情绪识别
    intent: str
    slots: Dict[str, str]
    decision_result: Dict[str, Any]
    is_complete: bool
    missing_slots: List[str]
    need_clarification: bool
    clarification_question: str
    pending_clarification: Dict[str, Any]
    clarification_debug: Dict[str, Any]
    clarification_resolved: bool
    clarification_cancelled: bool
    clarification_switched_intent: bool
    terminal_response: str
    utterance_type: str
    should_write_memory: bool
    should_execute_action: bool
    requires_clarification: bool
    memory_candidates: List[Dict[str, Any]]
    pending_before: Dict[str, Any]
    llm_prompt_summary: str
    llm_raw_output: str
    persona: Dict[str, Any]
    persona_source: str
    intent_result_before_validation: Dict[str, Any]
    intent_result_after_validation: Dict[str, Any]
    schema_validation: Dict[str, Any]
    route: List[str]
    turn_id: int
    next_node: str
    units: Dict[str, Any]
    units_result: Dict[str, Any]
    units_alerts: List[str]
    units_model: Dict[str, Any]
    sensor_risk_context: Dict[str, Any]
    risk_level: str
    memory_retrieved: Dict[str, Any]  # E memory_retriever 输出
    memory_results: Dict[str, Any]
    need_memory: bool
    memory_query: str
    memory_rounds: int
    memory_cleanup: Dict[str, Any]
    tool_router_decision: Dict[str, Any]
    need_external_search: bool
    need_tool: bool
    tool_type: str
    tool_name: str
    tool_query: str
    tool_results: Dict[str, Any]
    tool_rounds: int
    research_trace: List[Dict[str, Any]]
    evidence_items: List[Dict[str, Any]]
    resolved_facts: Dict[str, Any]
    missing_facts: List[str]
    answerability: Dict[str, Any]
    tool_needed: str
    external_search_failed: bool
    mcp_context: str  # N MCP内容服务
    mcp_request: Dict[str, Any]
    mcp_result: Dict[str, Any]
    mcp_search_query: str
    mcp_tool_name: str
    action_plan: Dict[str, Any]
    action_result: Any  # L
    notification_result: Dict[str, Any]
    high_risk_notification: Dict[str, Any]
    search_context: str
    risk_reason: str
    high_risk_triggered: bool
    response_plan: str
    react_trace: List[Dict[str, Any]]
    errors: List[Dict[str, Any]]
    high_risk_intervention: bool  # M 高风险干预
    response_draft: str  # O 回复生成草稿
    final_response: str
    response: str
    digital_human: Dict[str, Any]
    digital_human_video_url: str
    digital_human_avatar_id: str
    digital_human_avatar_provider: str
    digital_human_persona_avatar: Dict[str, Any]
    tts_persona_voice: Dict[str, Any]
    tts_voice_id: str
    tts_voice_provider: str
    node_timings: Annotated[List[Dict[str, Any]], operator.add]


def _strip_node_timings(update: Dict[str, Any]) -> Dict[str, Any]:
    """合并回写状态时去掉 node_timings，避免覆盖 reducer 的追加语义。"""
    return {k: v for k, v in update.items() if k != 'node_timings'}


def timing_chunk(node: str, t0: float) -> List[Dict[str, Any]]:
    """生成单段计时，供 node_timings 的 operator.add 合并。"""
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return [{'node': node, 'elapsed_ms': round(elapsed_ms, 2)}]


def timing_chunk_elapsed(node: str, elapsed_ms: float) -> List[Dict[str, Any]]:
    """使用已测得的耗时（毫秒）生成计时片段。"""
    return [{'node': node, 'elapsed_ms': round(elapsed_ms, 2)}]


def merge_chat_state_timings(acc: ChatState, update: ChatState) -> ChatState:
    """合并 LangGraph 状态更新与 node_timings 列表（用于流式路径手动跑节点）。"""
    nt = list(acc.get('node_timings') or []) + list(update.get('node_timings') or [])
    body = {k: v for k, v in update.items() if k != 'node_timings'}
    return {**acc, **body, 'node_timings': nt}


# 内部计时键 -> Langgraph流程图.png 上的节点名称（展示名与流程图框内文字一致；多键合并到同一节点）
# 参考：docker_agent/chatrobot_system/Langgraph流程图.png
_TIMING_TO_FLOWCHART: Dict[str, str] = {
    # 语音入口与 ASR 链路（图上：用户语音输入 四川方言 → ASR → 方言归一化）
    'asr.upload_read': '用户语音输入 四川方言',
    'asr.transcribe': 'ASR 语音转文本',
    'asr.normalize': '方言归一化 + 口语修正',
    'asr.sensevoice_emotion': '情绪识别',
    'emotion': '情绪识别',
    'intent_slot': '意图分类 + 槽位提取（小规模LLM）',
    'intent': '意图分类 + 槽位提取（小规模LLM）',
    'slot': '意图分类 + 槽位提取（小规模LLM）',
    'dialect_normalizer': '方言归一化 + 口语修正',
    'clarify': 'clarification 追问澄清',
    'memory_retriever': 'memory_retriever 记忆检索',
    'memory_writer': '写入记忆',
    'write_memory': '写入记忆',
    'memory_cleanup': '无用记忆清理',
    'respond.compose_memory': 'memory_retriever 记忆检索',
    'respond.preference_lookup': 'memory_retriever 记忆检索',
    'respond.parallel_prefetch': 'memory_retriever 记忆检索',
    'units': 'Units 异常检测',
    'sensor_units': '边缘传感器 心率/呼吸/体温',
    'mcp_content': 'MCP内容服务',
    'respond.tavily': 'MCP内容服务',
    'action': 'action_executor 执行动作',
    'action_result': 'action result',
    'llm_decision_hub': 'llm决策中枢',
    'respond.llm': 'llm决策中枢',
    'user.first_audio_output': '用户体感首音频输出',
    'tts_synthesize': 'TTS语音合成',
    'voice_output': '语音输出',
    'digital_human_http': '数字人HTTP服务',
    'digital_human_output': '数字人形象输出',
    'high_risk_intervention': '高风险干预',
    'response_generator': '回复生成',
    'respond.persist': '写入记忆',
    'respond.persist_shortcut': '写入记忆',
}

# 聚合时跳过：与 asr.transcribe + asr.sensevoice_emotion 重复统计墙钟，避免占比失真
_FLOWCHART_NODE_ORDER: List[str] = [
    '用户语音输入 四川方言',
    'ASR 语音转文本',
    '方言归一化 + 口语修正',
    '意图分类 + 槽位提取（小规模LLM）',
    'clarification 追问澄清',
    'memory_retriever 记忆检索',
    'action_executor 执行动作',
    'action result',
    'MCP内容服务',
    '边缘传感器 心率/呼吸/体温',
    '情绪识别',
    'Units 异常检测',
    'llm决策中枢',
    '回复生成',
    '高风险干预',
    'TTS语音合成',
    '写入记忆',
    '数字人HTTP服务',
    '语音输出',
    '数字人形象输出',
]
_EXTRA_TIMING_NODE_ORDER: List[str] = ['用户体感首音频输出']
_KNOWN_TIMING_LABELS = frozenset(_FLOWCHART_NODE_ORDER + _EXTRA_TIMING_NODE_ORDER)
_TIMING_AGGREGATE_SKIP = frozenset({
    'asr.parallel_asr_emotion',
    'respond.llm_first_token',
    'text_queue.first_sentence_emit',
    'text_queue.done',
    'tts.first_request',
    'tts.first_audio',
    'audio_push.first_chunk',
    'audio_push',
    'digital_human.first_pcm_flush',
    'digital_human.first_video_segment',
    'digital_human.avg_flashhead_chunk',
})

_EXTERNAL_TIMING_DESCRIPTIONS: Dict[str, Tuple[str, str]] = {
    'asr.upload_read': ('接收音频上传', '读取前端上传的音频文件内容'),
    'asr.transcribe': ('ASR 服务调用（含上传/转码/VAD/模型转写）', 'Cognitive 调用 Speech /asr/transcribe 的总等待'),
    'asr.sensevoice_emotion': ('SenseVoice 情绪识别服务调用', 'Cognitive 调用 Speech 情绪识别的等待'),
    'asr.service_total': ('ASR 服务端总耗时', 'Speech 服务内部从收到文件到返回转写结果的总耗时'),
    'asr.service_model': ('ASR 模型转写耗时', 'Speech 服务内部调用 ASR 模型或 DashScope 转写的耗时'),
    'asr.service_vad': ('ASR VAD 验证耗时', 'Speech 服务内部执行 VAD 有声检测的耗时'),
    'asr.service_trim': ('ASR VAD 音频裁剪耗时', 'Speech 服务内部按 VAD 结果裁剪音频的耗时'),
    'asr.parallel_asr_emotion': ('ASR 与情绪识别并行墙钟', 'ASR 和 SenseVoice 并行执行时本轮等待的墙钟时间'),
    'utterance_aggregation.llm': ('断句聚合大模型调用', '判断是否继续等待用户补充上一句话的 LLM 调用'),
    'intent_slot': ('意图分类与槽位提取', '意图/槽位模型或外部调用的节点耗时'),
    'clarify': ('追问澄清判断', '澄清链路的模型或服务等待'),
    'mcp_content': ('MCP/内容服务调用', '联网内容服务或 MCP 工具调用等待'),
    'respond.tavily': ('联网搜索服务调用', 'Bocha 搜索服务调用等待'),
    'memory_retriever': ('记忆检索服务调用', '记忆库检索等待'),
    'memory_writer': ('记忆写入服务调用', '记忆写入等待'),
    'memory_cleanup': ('记忆清理服务调用', '记忆清理等待'),
    'llm_decision_hub': ('大模型决策中枢调用', '决策中枢 LLM 等待'),
    'respond.llm_first_token': ('大模型首 token 等待', '从发起回复生成到收到首个 token'),
    'respond.llm': ('大模型完整生成', '回复生成 LLM 完整输出等待'),
    'response_generator.llm': ('大模型完整生成', '流式回复生成 LLM 完整输出等待'),
    'response_generator.direct_weather': ('天气直答生成', '天气等直答链路的生成等待'),
    'text_queue.first_sentence_emit': ('首句进入 TTS 队列', '首个可播报文本片段进入 TTS 的时间'),
    'text_queue.done': ('TTS 文本队列完成', '所有待播报文本片段进入 TTS 队列的时间'),
    'tts.first_request': ('TTS 首请求发起', '首个 TTS 片段从队列出队并发起请求'),
    'tts.first_audio': ('TTS 首音频可用', 'TTS 模型/服务产出首段音频的时间'),
    'tts_synthesize': ('TTS 语音合成总耗时', '本轮所有 TTS 片段合成耗时求和'),
    'audio_push.first_chunk': ('音频首包推送到前端', '服务端准备发送第一个 audio_chunk 的时间'),
    'audio_push': ('音频推送完成', '服务端完成音频 chunk 推送的时间'),
    'user.first_audio_output': ('用户体感首音频输出（服务端发出首个 audio_chunk）', '从请求进入编排到服务端发出首个音频 chunk；不是数字人首帧'),
    'digital_human.first_pcm_flush': ('数字人首个 PCM 分片提交', 'TTS 音频第一次切给数字人生成链路'),
    'digital_human.first_video_segment': ('数字人首帧/首片段可用', '数字人服务返回首个可展示帧或视频片段'),
    'digital_human.avg_flashhead_chunk': ('数字人平均片段生成', 'FlashHead 数字人片段生成耗时均值'),
    'digital_human_http': ('数字人 HTTP 完整生成调用', '非流式数字人 HTTP 生成请求总等待'),
}

_DEFAULT_TIMING_RELATION = '独立节点：当前日志没有拆出的子项；可做单项瓶颈分析，端到端以 pipeline_wall_ms 为准'
_TIMING_RELATION_NOTES: Dict[str, str] = {
    'asr.upload_read': '前置独立：不包含 ASR/LLM/TTS/数字人，可作为端到端前置耗时',
    'asr.transcribe': '父级包含：包含 Cognitive 到 Speech 的 ASR HTTP 等待，覆盖 asr.service_total 及其内部 VAD/裁剪/模型转写；不要与这些子项相加',
    'asr.service_total': '子项兼父级：被 asr.transcribe 包含；自身包含 asr.service_vad/asr.service_trim/asr.service_model 及服务端文件处理；不要与父级相加',
    'asr.service_model': '子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时',
    'asr.service_vad': '子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时',
    'asr.service_trim': '子项：被 asr.service_total 和 asr.transcribe 包含；仅用于拆分 ASR 服务端耗时',
    'asr.sensevoice_emotion': '可能并行：并行语音链路下与 asr.transcribe 交叉重叠；若存在 asr.parallel_asr_emotion，以并行墙钟看总体等待',
    'asr.parallel_asr_emotion': '并行墙钟：覆盖 ASR 转写与情绪识别并行等待；与 asr.transcribe/asr.sensevoice_emotion 交叉重叠，不可相加',
    'respond.llm_first_token': '里程碑/子区间：被 respond.llm 或 response_generator.llm 包含；表示首 token 等待，不可与完整生成相加',
    'respond.llm': '父级完整生成：包含 respond.llm_first_token；与 text_queue/tts 里程碑可能因流式输出产生交叉，不要盲目相加',
    'response_generator.llm': '父级完整生成：包含 respond.llm_first_token；与 text_queue/tts 里程碑可能因流式输出产生交叉，不要盲目相加',
    'text_queue.first_sentence_emit': '里程碑：首句进入 TTS 队列，通常发生在 LLM 流式生成过程中；与完整 LLM 生成交叉，不可相加',
    'text_queue.done': '里程碑/父级边界：包含首句入队时刻；表示文本全部入队完成，可能与 TTS 合成交叉，不可与首句入队相加',
    'tts.first_request': '里程碑：首个 TTS 请求发起，可能与后续 LLM 生成交叉；不可作为独立阶段相加',
    'tts.first_audio': '里程碑/子区间：首段 TTS 音频可用，属于 TTS 合成链路；不要与 tts_synthesize 重复相加',
    'tts_synthesize': '聚合子项：所有 TTS 片段合成耗时求和；并行片段或流式场景下不等于墙钟，也不要与首音频里程碑相加',
    'audio_push.first_chunk': '里程碑：首个 audio_chunk 准备推送；发生在 TTS 首音频之后，通常被 audio_push/user.first_audio_output 覆盖',
    'audio_push': '父级边界：音频 chunk 推送完成，包含 audio_push.first_chunk；不要与首包推送相加',
    'user.first_audio_output': '端到端里程碑：从编排开始到服务端发出首个 audio_chunk；包含此前 ASR/LLM/TTS 首包路径上的等待，不可与这些项相加',
    'digital_human.first_pcm_flush': '里程碑：首个 PCM 交给数字人，来自 TTS 输出；与 TTS/音频推送链路交叉，不可相加',
    'digital_human.first_video_segment': '里程碑：数字人首帧/首片段可用；与 TTS 后续合成和数字人片段生成交叉，不可相加',
    'digital_human.avg_flashhead_chunk': '统计均值：数字人片段生成平均值，不是本轮总耗时；不可与其他行相加',
    'digital_human_http': '父级完整调用：非流式数字人 HTTP 总等待；若同时有首帧/片段指标，首帧是其内部里程碑，不可相加',
}


def aggregate_timings_for_flowchart(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将内部 node 名映射并合并为 Langgraph流程图.png 节点耗时（同一展示名求和）。"""
    buckets: Dict[str, float] = {}
    for t in timings:
        internal = str(t.get('node', '') or '')
        if internal in _TIMING_AGGREGATE_SKIP:
            continue
        label = _TIMING_TO_FLOWCHART.get(internal, internal)
        if label not in _KNOWN_TIMING_LABELS:
            continue
        buckets[label] = buckets.get(label, 0.0) + float(t.get('elapsed_ms', 0) or 0)
    ordered: List[Dict[str, Any]] = []
    for label in _FLOWCHART_NODE_ORDER + _EXTRA_TIMING_NODE_ORDER:
        if label in buckets:
            ordered.append({'node': label, 'elapsed_ms': round(buckets[label], 2)})
    return ordered


FLOW_NODE_SERVICES: List[Dict[str, Any]] = [
    {
        'id': 'asr_transcribe',
        'flowchart': 'ASR 语音转文本',
        'endpoint': '/api/chat/audio 或 speech_service:/asr/transcribe',
        'status': 'exposed_external',
        'implemented': True,
        'notes': '当前 speech_service 镜像缺 torch 时会返回模型不可用；接口已存在。',
    },
    {
        'id': 'dialect_normalizer',
        'flowchart': '方言归一化 + 口语修正',
        'endpoint': '/api/nodes/dialect_normalizer',
        'status': 'stub_rule_based',
        'implemented': True,
        'notes': '使用本地词典和规则，后续可替换为专门方言模型服务。',
    },
    {
        'id': 'intent_slot',
        'flowchart': '意图分类 + 槽位提取（小规模LLM）',
        'endpoint': '/api/nodes/intent_slot',
        'status': 'partial',
        'implemented': True,
        'notes': 'DashScope 结构化输出 + 本地关键词/槽位兜底；当前已修复澄清状态污染。',
    },
    {
        'id': 'clarify',
        'flowchart': 'clarification 追问澄清',
        'endpoint': '/api/nodes/clarify',
        'status': 'implemented',
        'implemented': True,
        'notes': '只负责返回追问，本轮结束等待用户补充。',
    },
    {
        'id': 'memory_retriever',
        'flowchart': 'memory_retriever 记忆检索',
        'endpoint': '/api/nodes/memory_retriever',
        'status': 'partial',
        'implemented': True,
        'notes': 'Mem0/Redis 不可用时退化为进程内短期记忆。',
    },
    {
        'id': 'units',
        'flowchart': 'Units 异常检测',
        'endpoint': '/api/nodes/units',
        'status': 'implemented_rule_based',
        'implemented': True,
        'notes': '输入 units.heart_rate / respiration / body_temp。',
    },
    {
        'id': 'emotion',
        'flowchart': '情绪识别',
        'endpoint': '/api/nodes/emotion 或 speech_service:/emotion/sensevoice',
        'status': 'partial',
        'implemented': True,
        'notes': '文本链路仅使用 neutral；语音链路依赖 SenseVoice。',
    },
    {
        'id': 'action_executor',
        'flowchart': 'action_executor 执行动作',
        'endpoint': '/api/nodes/action_executor',
        'status': 'partial',
        'implemented': True,
        'notes': '只生成 action_plan/action_result，提醒登记、通知家属等尚未接真实外部系统。',
    },
    {
        'id': 'mcp_content',
        'flowchart': 'MCP内容服务',
        'endpoint': '/api/nodes/mcp_content',
        'status': 'implemented_bocha',
        'implemented': True,
        'notes': '根据 action_executor 的内容服务调用分支构建搜索查询，并把结构化搜索结果注入 llm决策中枢。',
    },
    {
        'id': 'llm_decision_hub',
        'flowchart': 'llm决策中枢',
        'endpoint': '/api/nodes/llm_decision_hub',
        'status': 'implemented',
        'implemented': True,
        'notes': '融合记忆、MCP、Units、action_result 后调用 llm_service。',
    },
    {
        'id': 'response_generator',
        'flowchart': '回复生成',
        'endpoint': '/api/nodes/response_generator',
        'status': 'merged_into_llm',
        'implemented': True,
        'notes': '当前主要由 llm_decision_hub 直接生成，节点仅兜底。',
    },
    {
        'id': 'high_risk_intervention',
        'flowchart': '高风险干预',
        'endpoint': '/api/nodes/high_risk_intervention',
        'status': 'stub',
        'implemented': True,
        'notes': '只生成本地干预文案，未接短信/电话/护理中心系统。',
    },
    {
        'id': 'tts_synthesis',
        'flowchart': 'TTS语音合成',
        'endpoint': '/api/chat/*/stream 音频事件 或 speech_service:/tts/*',
        'status': 'streaming_pseudo',
        'implemented': True,
        'notes': 'LLM token 经中文分句队列进入 Qwen3-TTS 单片段 PCM 合成，并以 NDJSON audio_chunk 推送前端。',
    },
    {
        'id': 'digital_human_http',
        'flowchart': '数字人HTTP服务 / 数字人形象输出',
        'endpoint': '/api/nodes/digital_human_http 或 vision_service:/vision/generate',
        'status': 'implemented_2d_with_browser_fallback',
        'implemented': True,
        'notes': '聊天链路会调用 vision_service /vision/generate；上传真人照片后会作为 FlashHead 参考图生成说话视频。',
    },
    {
        'id': 'memory_writer',
        'flowchart': '写入记忆',
        'endpoint': '/api/nodes/memory_writer',
        'status': 'partial',
        'implemented': True,
        'notes': '显式记忆写入节点；RedisVL 缺失时退化到进程内记忆。',
    },
    {
        'id': 'memory_cleanup',
        'flowchart': '无用记忆清理',
        'endpoint': '/api/nodes/memory_cleanup 或 /api/memory/cleanup',
        'status': 'implemented_conservative',
        'implemented': True,
        'notes': '自动删除低价值和精确重复记忆；偏好冲突仅报告，不默认删除。',
    },
]


def build_timing_markdown(timings: List[Dict[str, Any]], pipeline_wall_ms: float) -> str:
    """按流程图汇总输出，并追加外部模型/API/服务等待明细。"""
    flow_rows = aggregate_timings_for_flowchart(timings)
    lines = [
        '## 流程图节点汇总',
        '',
        '| 序号 | 流程图节点 | 耗时(ms) |',
        '|------|------------|----------:|',
    ]
    if not flow_rows:
        lines.append('| （无） | — | — |')
    else:
        for i, r in enumerate(flow_rows, 1):
            ms = float(r.get('elapsed_ms', 0))
            name = str(r.get('node', '')).replace('|', '\\|')
            lines.append(f'| {i} | {name} | {ms:.2f} |')
    lines.extend(['', '## 外部耗时明细', ''])
    detail_rows = external_timing_rows(timings)
    lines.extend(['| 序号 | 耗时名称 | 内部键 | 耗时(ms) | 关系/可否相加 | 说明 |', '|------|----------|--------|----------:|----------------|------|'])
    if not detail_rows:
        lines.append('| （无） | — | — | — | — | — |')
        return '\n'.join(lines)
    for i, r in enumerate(detail_rows, 1):
        lines.append(
            f"| {i} | {_escape_timing_md(r['name'])} | `{_escape_timing_md(r['node'])}` | {float(r['elapsed_ms']):.2f} | {_escape_timing_md(r['relation'])} | {_escape_timing_md(r['description'])} |"
        )
    return '\n'.join(lines)


def external_timing_rows(timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in timings:
        node = str(item.get('node', '') or '')
        meta = _EXTERNAL_TIMING_DESCRIPTIONS.get(node)
        if not meta:
            continue
        try:
            elapsed_ms = round(float(item.get('elapsed_ms', 0) or 0), 2)
        except (TypeError, ValueError):
            elapsed_ms = 0.0
        name, description = meta
        rows.append({
            'node': node,
            'name': name,
            'elapsed_ms': elapsed_ms,
            'relation': _TIMING_RELATION_NOTES.get(node, _DEFAULT_TIMING_RELATION),
            'description': description,
        })
    return rows


def _escape_timing_md(value: Any) -> str:
    return str(value).replace('|', '\\|').replace('\n', ' ')


_SICHUAN_LEXICON: Dict[str, str] = {}
_LEXICON_LOAD_ATTEMPTED = False


def _load_sichuan_lexicon() -> Dict[str, str]:
    """从 data/sichuan_lexicon.json 加载方言词→通用书面映射（失败则空）。"""
    global _SICHUAN_LEXICON, _LEXICON_LOAD_ATTEMPTED
    if _LEXICON_LOAD_ATTEMPTED:
        return _SICHUAN_LEXICON
    _LEXICON_LOAD_ATTEMPTED = True
    candidates = [
        Path(__file__).resolve().parent / 'data' / 'sichuan_lexicon.json',
        Path(__file__).resolve().parent.parent / 'data' / 'sichuan_lexicon.json',
    ]
    p = next((it for it in candidates if it.exists()), candidates[0])
    try:
        if p.exists():
            raw = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(raw, dict):
                _SICHUAN_LEXICON = {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}
    except Exception as e:
        logger.warning('sichuan lexicon load failed: %s', e)
    return _SICHUAN_LEXICON


def normalize_asr_text(text: str) -> str:
    """ASR 后处理：去特殊标记、空白规整、重复标点压缩、可选四川话词典替换。"""
    t = re.sub(r'<\|[^>]+\|>', '', text or '').strip()
    t = re.sub(r'\s+', ' ', t)
    t = re.sub(r'([，。！？；：、])\1+', r'\1', t)
    # 过长的语气叠字略收（不影响语义过多）
    t = re.sub(r'(啊|呀|哦|嗯|嘛){3,}', r'\1\1', t)
    lex = _load_sichuan_lexicon()
    if lex:
        for key in sorted(lex.keys(), key=len, reverse=True):
            if key in t:
                t = t.replace(key, lex[key])
    return t.strip()


def _compact_transcript_for_overlap(text: str) -> str:
    return re.sub(r'[\s，。！？；：、,.!?;:]+', '', str(text or '')).strip()


def merge_incremental_transcript(session_id: str, new_text: str, is_final: bool = False) -> str:
    """VAD流式支持：累积ASR分片文本，返回当前完整user_text。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        if sid not in audio_sessions:
            audio_sessions[sid] = {'accum_text': '', 'chunks': [], 'finalized': False}
        sess = audio_sessions[sid]
        if sess.get('finalized', False):
            return sess.get('accum_text', new_text)

        if new_text and new_text.strip():
            current = sess.get('accum_text', '').strip()
            clean_new = new_text.strip()
            compact_current = _compact_transcript_for_overlap(current)
            compact_new = _compact_transcript_for_overlap(clean_new)
            if is_final:
                # 业务主流程只信任 final ASR 文本；partial 若曾进入缓存，仅用于 UI
                # 反馈，不能参与意图触发或记忆写入，避免重复拼接。
                sess['accum_text'] = clean_new
            # 前端 final blob 是累积音频时，final ASR 通常已经包含 partial 文本。
            # 此时用 final 替换 partial，避免“你好，今天。 你好，今天天气怎么样？”。
            elif current and compact_current and compact_new.startswith(compact_current):
                sess['accum_text'] = clean_new
            elif current and compact_new and compact_current.endswith(compact_new):
                pass
            elif not current:
                sess['accum_text'] = clean_new
            else:
                sess['accum_text'] = (current + ' ' + new_text.strip()).strip()

        sess['chunks'].append(new_text)
        if is_final:
            sess['finalized'] = True
            logger.info('audio session %s finalized with text: %s', sid, sess['accum_text'][:80])

        return sess['accum_text']


def clear_audio_session(session_id: str):
    """清理会话状态（对话结束后）。"""
    sid = resolve_session_id(session_id)
    with AUDIO_SESSION_LOCK:
        audio_sessions.pop(sid, None)


_EXPLICIT_SEARCH_HINTS: Tuple[str, ...] = (
    '查一下',
    '查一查',
    '帮我查',
    '帮我搜',
    '搜一下',
    '搜一搜',
    '搜索',
    '检索',
)
_TIME_SENSITIVE_HINTS: Tuple[str, ...] = (
    '最新',
    '最近',
    '今天',
    '今日',
    '现在',
    '当前',
    '刚刚',
    '目前',
    '今年',
    '去年',
    '昨晚',
    '昨天',
    '本周',
    '本月',
)
_NEWS_HINTS: Tuple[str, ...] = ('新闻', '头条', '热点', '资讯', '快讯')
_FACT_QUERY_HINTS: Tuple[str, ...] = (
    '谁',
    '哪里',
    '哪儿',
    '哪国',
    '哪个地方',
    '什么时候',
    '哪一年',
    '出生',
    '家乡',
    '冠军',
    '亚军',
    '比分',
    '结果',
    '政策',
    '规定',
    '地点',
    '首都',
    '位于',
    '来自',
    '创始人',
)
_HEALTH_SEARCH_HINTS: Tuple[str, ...] = (
    '原因',
    '可能是什么',
    '怎么办',
    '注意事项',
    '科普',
    '症状',
    '风险',
    '需要就医',
)
_SELF_MEMORY_QUERY_HINTS: Tuple[str, ...] = (
    '你记得我',
    '你知道我',
    '我喜欢什么',
    '我叫什么',
    '我是谁',
    '我住在哪里',
    '我之前说过',
)
_ASSISTANT_META_QUERY_HINTS: Tuple[str, ...] = (
    '你是谁',
    '你叫什么',
    '你是做什么的',
    '你会什么',
    '你能做什么',
)
_SPORTS_FACT_HINTS: Tuple[str, ...] = ('澳网', '温网', '法网', '美网', '世界杯', '奥运', '比赛', '赛事')
_SPORTS_RESULT_HINTS: Tuple[str, ...] = (
    '谁赢了',
    '谁胜了',
    '谁获得了胜利',
    '谁取得了胜利',
    '谁获胜',
    '谁赢得了',
    '赢了吗',
    '赢了没',
    '胜利',
    '获胜',
    '比分',
    '几比几',
    '战绩',
    '结果',
    '赛果',
    '夺冠',
    '冠军',
    '亚军',
)
_RESULT_HINTS: Tuple[str, ...] = (
    '谁赢了',
    '谁胜了',
    '谁获得了胜利',
    '谁取得了胜利',
    '谁获胜',
    '谁赢得了',
    '结果',
    '战果',
    '赛果',
    '结局',
    '最终',
    '输赢',
    '胜负',
    '夺冠',
    '冠军',
    '亚军',
    '排名',
    '名次',
)
_NUMERIC_FACT_HINTS: Tuple[str, ...] = (
    '多少',
    '几比几',
    '比分',
    '得分',
    '票房',
    '销量',
    '价格',
    '股价',
    '汇率',
    '市值',
    '时间',
    '日期',
    '规模',
    '数量',
)
_EVENT_ENTITY_HINTS: Tuple[str, ...] = (
    '比赛',
    '赛事',
    '对战',
    '对阵',
    '战队',
    '球队',
    '战绩',
    '发布会',
    '选举',
    '政策',
    '规定',
    '法案',
    '事故',
    '案件',
    '演唱会',
    '电影节',
)


def _strip_search_request_prefix(text: str) -> str:
    cleaned = (text or '').strip()
    patterns = [
        r'^(?:你好|您好|嗨|哈喽|请问)[，,！!。.\s]*',
        r'^(?:你|请你|麻烦你|帮我|麻烦帮我)?(?:查一下|查一查|搜一下|搜一搜|搜索|检索)\s*',
        r'^(?:你|请你|麻烦你|帮我)?(?:帮我查一下|帮我搜一下)\s*',
    ]
    for pattern in patterns:
        cleaned = re.sub(pattern, '', cleaned).strip()
    return cleaned or (text or '').strip()


def _looks_like_explicit_search_request(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _EXPLICIT_SEARCH_HINTS)


def _looks_like_time_sensitive_query(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _TIME_SENSITIVE_HINTS)


def _looks_like_news_query(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _NEWS_HINTS)


def _looks_like_self_memory_lookup(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _SELF_MEMORY_QUERY_HINTS)


def _looks_like_assistant_meta_query(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _ASSISTANT_META_QUERY_HINTS)


def _looks_like_encyclopedic_fact_query(text: str) -> bool:
    value = (text or '').strip()
    if not value:
        return False
    has_question_shape = any(mark in value for mark in ('?', '？', '谁', '哪里', '哪儿', '什么时候', '哪一年', '多少'))
    has_fact_hint = any(hint in value for hint in _FACT_QUERY_HINTS) or (
        any(hint in value for hint in _SPORTS_FACT_HINTS) and any(hint in value for hint in ('冠军', '结果', '比分'))
    )
    return has_question_shape and has_fact_hint


def _looks_like_health_search_query(text: str) -> bool:
    value = text or ''
    return any(hint in value for hint in _HEALTH_SEARCH_HINTS)


def _looks_like_dynamic_fact_query(text: str) -> bool:
    value = (text or '').strip().lower()
    if not value:
        return False
    has_time = _looks_like_time_sensitive_query(value)
    has_result = any(hint in value for hint in _RESULT_HINTS)
    has_numeric = any(hint in value for hint in _NUMERIC_FACT_HINTS)
    has_event = any(hint in value for hint in _EVENT_ENTITY_HINTS) or any(hint in value for hint in _SPORTS_FACT_HINTS)
    has_versus = any(hint in value for hint in ('vs', 'v.s', '对战', '对阵'))
    return bool(
        (has_time and (has_result or has_numeric))
        or (has_result and (has_event or has_versus))
        or (has_numeric and has_event)
    )


def _build_health_search_query(text: str, slots: Mapping[str, Any]) -> str:
    symptom = str((slots or {}).get('symptom') or '').strip()
    base = _strip_search_request_prefix(text)
    target = symptom or base
    if any(hint in target for hint in _HEALTH_SEARCH_HINTS):
        return f"{target} 权威健康科普 风险提示 就医信号"
    return f"{target} 可能原因 权威健康科普 风险提示 就医信号"


_RELATIVE_SEARCH_DAY_OFFSETS: Tuple[Tuple[str, int], ...] = (
    ('前天', -2),
    ('昨天', -1),
    ('昨日', -1),
    ('昨晚', -1),
    ('昨儿', -1),
    ('今天', 0),
    ('今日', 0),
    ('今晚', 0),
    ('明天', 1),
    ('明日', 1),
    ('明儿', 1),
    ('后天', 2),
    ('后日', 2),
    ('后儿', 2),
)


def _format_search_date_label(value: datetime) -> str:
    return f'{value.year}年{value.month}月{value.day}日'


def _expand_relative_search_dates(query: str, now: Optional[datetime] = None) -> str:
    value = str(query or '').strip()
    if not value:
        return ''
    local_now = now.astimezone(_app_timezone()) if now else datetime.now(_app_timezone())
    for token, offset in _RELATIVE_SEARCH_DAY_OFFSETS:
        if token in value:
            value = value.replace(token, _format_search_date_label(local_now + timedelta(days=offset)))
    return value


def build_search_decision(
    intent: str,
    slots: Mapping[str, Any] | None,
    user_text: str,
    normalized_text: str = '',
    *,
    default_city: str = '',
) -> Dict[str, Any]:
    """通用联网决策：不依赖固定 intent，可用于 chat/health/memory/content 等任意轮次。"""
    resolved_intent = canonicalize_intent(intent)
    slot_map = dict(slots or {})
    text = (normalized_text or user_text or '').strip()
    cleaned = _strip_search_request_prefix(text)
    if not text:
        return {
            'need_external_search': False,
            'tool_needed': 'none',
            'search_query': '',
            'reason': 'empty_text',
            'append_time_context': False,
            'max_results': TAVILY_MAX_RESULTS,
            'intent': resolved_intent,
        }

    explicit_search = _looks_like_explicit_search_request(text)
    time_sensitive = _looks_like_time_sensitive_query(text)
    news_query = _looks_like_news_query(text)
    fact_query = _looks_like_encyclopedic_fact_query(text)
    health_search = _looks_like_health_search_query(text)
    dynamic_fact_query = _looks_like_dynamic_fact_query(text)
    self_memory_query = _looks_like_self_memory_lookup(text)
    assistant_meta_query = _looks_like_assistant_meta_query(text)
    outdoor_query = (
        any(hint in text for hint in ('出门', '外出', '散步'))
        and any(hint in text for hint in ('适合', '能不能', '要不要', '方便不方便'))
        and any(hint in text for hint in ('今天', '明天', '天气', '现在'))
    )

    decision: Dict[str, Any] = {
        'need_external_search': False,
        'tool_needed': 'none',
        'search_query': '',
        'reason': 'no_external_search_needed',
        'append_time_context': False,
        'max_results': TAVILY_MAX_RESULTS,
        'intent': resolved_intent,
        'signals': {
            'explicit_search': explicit_search,
            'time_sensitive': time_sensitive,
            'news_query': news_query,
            'fact_query': fact_query,
            'health_search': health_search,
            'dynamic_fact_query': dynamic_fact_query,
            'self_memory_query': self_memory_query,
            'assistant_meta_query': assistant_meta_query,
            'outdoor_query': outdoor_query,
        },
    }

    if assistant_meta_query:
        decision['reason'] = 'assistant_meta_query'
        return decision

    if resolved_intent == 'memory_query' and self_memory_query:
        decision['reason'] = 'self_memory_lookup'
        return decision

    if resolved_intent == 'weather_query':
        city = str(slot_map.get('city') or slot_map.get('location') or default_city or '').strip()
        date = str(slot_map.get('date') or '').strip()
        date_text = _weather_date_label(date)
        local_weather_available = bool(city and _weather_date_is_local_cache_candidate(date))
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'weather_lookup' if local_weather_available else 'tavily_search',
                'search_query': _expand_relative_search_dates(f"{city}{date_text}天气预报".strip()),
                'reason': 'weather_query',
                'append_time_context': bool(date and not local_weather_available),
            }
        )
        return decision

    if resolved_intent == 'content_request':
        content_type = str(slot_map.get('content_type') or '').strip()
        topic = str(slot_map.get('topic') or '').strip()
        mood = str(slot_map.get('mood') or '').strip()
        if content_type == 'news':
            decision.update(
                {
                    'need_external_search': True,
                    'tool_needed': 'tavily_search',
                    'search_query': _expand_relative_search_dates(f"{topic or cleaned or text} 最新新闻".strip()),
                    'reason': 'content_news_request',
                    'append_time_context': True,
                    'max_results': max(3, TAVILY_MAX_RESULTS),
                }
            )
            return decision
        if content_type in {'story', 'music', 'soothing', 'relaxing'}:
            if not explicit_search and not time_sensitive:
                decision['reason'] = 'content_request_local_default'
                return decision
            decision.update(
                {
                    'need_external_search': True,
                    'tool_needed': 'tavily_search',
                    'search_query': _expand_relative_search_dates(' '.join(part for part in (topic, mood, cleaned or text) if part).strip() or text),
                    'reason': 'content_request_search',
                }
            )
            return decision

    if resolved_intent == 'health_consult' and (explicit_search or time_sensitive or health_search):
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'tavily_search',
                'search_query': _expand_relative_search_dates(_build_health_search_query(text, slot_map)),
                'reason': 'health_consult_search',
                'append_time_context': time_sensitive,
            }
        )
        return decision

    if news_query:
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'tavily_search',
                'search_query': _expand_relative_search_dates(f"{cleaned or text} 最新新闻".strip()),
                'reason': 'news_or_latest_query',
                'append_time_context': True,
                'max_results': max(3, TAVILY_MAX_RESULTS),
            }
        )
        return decision

    if dynamic_fact_query:
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'tavily_search',
                'search_query': _expand_relative_search_dates(f"{cleaned or text} 最新 结果 数据".strip()),
                'reason': 'dynamic_fact_search',
                'append_time_context': True,
                'max_results': max(3, TAVILY_MAX_RESULTS),
            }
        )
        return decision

    if explicit_search or fact_query or outdoor_query:
        query = cleaned or text
        if resolved_intent == 'health_consult':
            query = _build_health_search_query(text, slot_map)
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'tavily_search',
                'search_query': _expand_relative_search_dates(query),
                'reason': 'generic_external_search',
                'append_time_context': bool(time_sensitive),
            }
        )
        return decision

    return decision


def should_search(text: str) -> bool:
    """兼容旧调用方的简化判断；真实决策请使用 build_search_decision。"""
    return bool(build_search_decision('chat', {}, text, text).get('need_external_search'))


def _local_react_content_answer(query: str) -> str:
    text = query or ''
    if '防诈骗' in text or '反诈' in text:
        return (
            '给老人听的防诈骗小故事：王大爷接到电话，说医保卡异常，要他马上转钱。'
            '他想起社区提醒，先挂电话，再打官方电话核实，结果发现是骗局。'
            '以后遇到要验证码、要转账、说家人出事的电话，先停一停，问问家人或社区。'
        )
    if '笑话' in text:
        return '讲个轻松的：老张说自己记性好，出门买菜忘了买菜，倒是把邻居的笑声带回来了。'
    if '音乐' in text:
        return '可以听些节奏慢的老歌、轻柔民乐，声音开小一点，适合放松。'
    if '健康科普' in text:
        return '健康科普建议要温和：规律作息、按医嘱用药、身体不舒服及时告诉家人；胸闷气短要尽快就医。'
    return '我给你摆一个温和的小故事，语速慢点，听起轻松：从前老街坊互相照应，一碗热汤、一句问候，就把日子过得暖和了。'


WEATHER_CITY_COORDS: Dict[str, Tuple[float, float, str]] = {
    '上海': (31.2304, 121.4737, 'Asia/Shanghai'),
    '北京市': (39.9042, 116.4074, 'Asia/Shanghai'),
    '北京': (39.9042, 116.4074, 'Asia/Shanghai'),
    '广州': (23.1291, 113.2644, 'Asia/Shanghai'),
    '深圳': (22.5431, 114.0579, 'Asia/Shanghai'),
    '杭州': (30.2741, 120.1551, 'Asia/Shanghai'),
    '南京': (32.0603, 118.7969, 'Asia/Shanghai'),
    '苏州': (31.2989, 120.5853, 'Asia/Shanghai'),
    '成都': (30.5728, 104.0668, 'Asia/Shanghai'),
    '重庆': (29.5630, 106.5516, 'Asia/Shanghai'),
    '武汉': (30.5928, 114.3055, 'Asia/Shanghai'),
    '西安': (34.3416, 108.9398, 'Asia/Shanghai'),
}


WEATHER_CODE_TEXT: Dict[int, str] = {
    0: '晴',
    1: '大部晴朗',
    2: '局部多云',
    3: '阴',
    45: '雾',
    48: '雾凇',
    51: '小毛毛雨',
    53: '毛毛雨',
    55: '较强毛毛雨',
    61: '小雨',
    63: '中雨',
    65: '大雨',
    71: '小雪',
    73: '中雪',
    75: '大雪',
    80: '阵雨',
    81: '较强阵雨',
    82: '强阵雨',
    95: '雷阵雨',
    96: '雷阵雨伴冰雹',
    99: '强雷阵雨伴冰雹',
}


def _weather_city_key(city: str) -> str:
    text = (city or '').strip()
    if text.endswith('市') and len(text) > 2:
        text = text[:-1]
    return text or os.getenv('DEFAULT_CITY', '上海').strip() or '上海'


def _weather_date_key(raw: str) -> str:
    text = (raw or '').strip().lower()
    if text in {'tomorrow', '明天', '明儿', '明日'}:
        return 'tomorrow'
    if text in {'day_after_tomorrow', 'after_tomorrow', '后天', '后儿'}:
        return 'after_tomorrow'
    return 'today'


def _weather_date_is_local_cache_candidate(raw: str) -> bool:
    text = (raw or '').strip()
    if not text:
        return True
    normalized = _normalize_date_text(text)
    return normalized in {'today', 'tomorrow', 'day_after_tomorrow', 'after_tomorrow'}


def _weather_date_label(raw: str) -> str:
    text = (raw or '').strip()
    if text and not _weather_date_is_local_cache_candidate(text):
        return text
    return {
        'today': '今天',
        'tomorrow': '明天',
        'after_tomorrow': '后天',
    }.get(_weather_date_key(text), text or '今天')


class WeatherCache:
    """Small local hourly weather cache for default city weather turns."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {'cities': {}, 'updated_at': ''}
        self._load()

    def _load(self) -> None:
        try:
            if self.cache_path.exists():
                raw = json.loads(self.cache_path.read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    self._data = raw
        except Exception as exc:
            logger.warning('weather cache load failed path=%s err=%s', self.cache_path, exc)

    def _save(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(self.cache_path)
        except Exception as exc:
            logger.warning('weather cache save failed path=%s err=%s', self.cache_path, exc)

    def start_prefetch(self, cities: List[str]) -> None:
        if not WEATHER_CACHE_ENABLED:
            return
        threading.Thread(target=self.refresh_many, args=(cities, True), name='weather-cache-prefetch', daemon=True).start()

    def refresh_many(self, cities: List[str], force: bool = False) -> None:
        for city in cities or []:
            try:
                self.refresh_city(city, force=force)
            except Exception as exc:
                logger.warning('weather cache prefetch failed city=%s err=%s', city, exc)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            cities = self._data.get('cities') or {}
            return {
                'enabled': WEATHER_CACHE_ENABLED,
                'path': str(self.cache_path),
                'ttl_seconds': WEATHER_CACHE_TTL_SECONDS,
                'prefetch_cities': list(WEATHER_PREFETCH_CITIES),
                'cities': {
                    city: {
                        'updated_at': item.get('updated_at'),
                        'expires_at': item.get('expires_at'),
                        'provider': item.get('provider'),
                        'hours': len(((item.get('raw') or {}).get('hourly') or {}).get('time') or []),
                    }
                    for city, item in cities.items()
                    if isinstance(item, dict)
                },
            }

    def _is_fresh(self, item: Mapping[str, Any]) -> bool:
        expires_at = str(item.get('expires_at') or '')
        if not expires_at:
            return False
        try:
            return datetime.fromisoformat(expires_at) > datetime.now(timezone.utc)
        except Exception:
            return False

    def _coords_for_city(self, city: str) -> Optional[Tuple[float, float, str]]:
        key = _weather_city_key(city)
        return WEATHER_CITY_COORDS.get(key) or WEATHER_CITY_COORDS.get(city)

    def refresh_city(self, city: str, force: bool = False) -> Optional[Dict[str, Any]]:
        key = _weather_city_key(city)
        coords = self._coords_for_city(key)
        if coords is None:
            return None
        with self._lock:
            current = ((self._data.get('cities') or {}).get(key) or {})
            if current and not force and self._is_fresh(current):
                return dict(current)
        lat, lon, tz = coords
        params = {
            'latitude': lat,
            'longitude': lon,
            'timezone': tz,
            'forecast_days': 3,
            'hourly': ','.join(
                [
                    'temperature_2m',
                    'relative_humidity_2m',
                    'precipitation_probability',
                    'precipitation',
                    'weather_code',
                    'wind_speed_10m',
                ]
            ),
            'daily': 'temperature_2m_max,temperature_2m_min,precipitation_probability_max,weather_code',
        }
        t0 = time.perf_counter()
        resp = requests.get('https://api.open-meteo.com/v1/forecast', params=params, timeout=WEATHER_API_TIMEOUT)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        resp.raise_for_status()
        raw = resp.json()
        now = datetime.now(timezone.utc)
        item = {
            'city': key,
            'provider': 'open-meteo',
            'updated_at': now.isoformat(),
            'expires_at': (now + timedelta(seconds=WEATHER_CACHE_TTL_SECONDS)).isoformat(),
            'elapsed_ms': elapsed_ms,
            'coords': {'latitude': lat, 'longitude': lon, 'timezone': tz},
            'raw': raw,
        }
        with self._lock:
            cities = self._data.setdefault('cities', {})
            cities[key] = item
            self._data['updated_at'] = now.isoformat()
            self._save()
        logger.info('weather cache refreshed city=%s provider=open-meteo elapsed_ms=%.2f', key, elapsed_ms)
        return dict(item)

    def lookup(self, city: str, date_key: str = 'today') -> Optional[Dict[str, Any]]:
        if not WEATHER_CACHE_ENABLED:
            return None
        key = _weather_city_key(city)
        with self._lock:
            item = dict(((self._data.get('cities') or {}).get(key) or {}))
        if not item or not self._is_fresh(item):
            refreshed = self.refresh_city(key, force=False)
            if refreshed:
                item = refreshed
        if not item:
            return None
        return self._format_lookup(item, _weather_date_key(date_key))

    def _format_lookup(self, item: Mapping[str, Any], date_key: str) -> Optional[Dict[str, Any]]:
        raw = item.get('raw') or {}
        hourly = raw.get('hourly') or {}
        times = hourly.get('time') or []
        if not times:
            return None
        tz_name = str(((item.get('coords') or {}).get('timezone')) or TZ_NAME)
        now_local = datetime.now(ZoneInfo(tz_name))
        day_offset = {'today': 0, 'tomorrow': 1, 'after_tomorrow': 2}.get(date_key, 0)
        target = now_local + timedelta(days=day_offset)
        target_hour = 12 if day_offset else now_local.hour
        target_prefix = target.strftime('%Y-%m-%d')
        target_iso = f'{target_prefix}T{target_hour:02d}:00'
        idx = None
        if target_iso in times:
            idx = times.index(target_iso)
        else:
            candidates = [i for i, it in enumerate(times) if str(it).startswith(target_prefix)]
            if not candidates:
                return None
            idx = min(candidates, key=lambda i: abs(int(str(times[i])[11:13] or 0) - target_hour))
        daily = raw.get('daily') or {}
        daily_idx = 0
        for i, day in enumerate(daily.get('time') or []):
            if str(day) == target_prefix:
                daily_idx = i
                break
        def h(name: str, default: Any = None) -> Any:
            vals = hourly.get(name) or []
            return vals[idx] if idx is not None and idx < len(vals) else default
        def d(name: str, default: Any = None) -> Any:
            vals = daily.get(name) or []
            return vals[daily_idx] if daily_idx < len(vals) else default
        raw_code = h('weather_code')
        if raw_code is None:
            raw_code = d('weather_code', -1)
        try:
            code = int(raw_code)
        except (TypeError, ValueError):
            code = -1
        weather = WEATHER_CODE_TEXT.get(code, f'天气代码{code}' if code >= 0 else '天气未知')
        temp = h('temperature_2m')
        humidity = h('relative_humidity_2m')
        pop = h('precipitation_probability')
        precipitation = h('precipitation')
        wind = h('wind_speed_10m')
        tmax = d('temperature_2m_max')
        tmin = d('temperature_2m_min')
        pop_max = d('precipitation_probability_max')
        hour_label = str(times[idx]).replace('T', ' ')
        rain_tip = ''
        try:
            if pop is not None and float(pop) >= 50:
                rain_tip = '，降雨概率较高，出门建议带伞'
            elif precipitation is not None and float(precipitation) > 0:
                rain_tip = '，可能有降水，出门留意路面'
            else:
                rain_tip = '，降雨概率不高'
        except Exception:
            rain_tip = ''
        city = str(item.get('city') or '')
        answer = (
            f"{city}{hour_label}左右{weather}，气温约{temp}℃，湿度{humidity}%"
            f"{rain_tip}。今天气温约{tmin}-{tmax}℃，全天最高降雨概率约{pop_max}%。"
        )
        return {
            'ok': True,
            'provider': 'local_weather_cache',
            'query': f'{city}{target_prefix} {target_hour:02d}:00 天气',
            'answer': answer,
            'results': [
                {
                    'title': f'{city}小时级天气缓存',
                    'url': 'local://weather-cache',
                    'content': answer,
                    'score': 1.0,
                }
            ],
            'http_status': None,
            'error': None,
            'elapsed_ms': 0,
            'cache': {
                'hit': True,
                'updated_at': item.get('updated_at'),
                'expires_at': item.get('expires_at'),
                'provider': item.get('provider'),
                'hour': hour_label,
            },
        }


def search_web(
    query: str,
    session_id: str,
    user_text: str,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    """Call Bocha Search API and write search_pipeline traces."""
    mr = TAVILY_MAX_RESULTS if max_results is None else max(1, min(10, max_results))
    req_meta = {
        'url': 'https://api.bocha.cn/v1/web-search',
        'query': query,
        'summary': True,
        'count': mr,
        'api_key': '***REDACTED***' if TAVILY_API_KEY else '',
    }
    result = _tavily_search_web(
        query,
        max_results=mr,
        bocha_api_key=TAVILY_API_KEY,
        timeout=TAVILY_HTTP_TIMEOUT,
        requests_module=requests,
    )
    result['provider'] = result.get('provider') or 'bocha'
    result['tool_name'] = 'bocha.web_search'
    lines = [
        f"[session] {session_id}",
        f"[user] {user_text}",
        f"[Bocha REQUEST] {json.dumps(req_meta, ensure_ascii=False)}",
        f"[Bocha RESPONSE] ok={bool(result.get('ok'))} status={result.get('http_status')} elapsed_ms={result.get('elapsed_ms', 0)}",
    ]
    if result.get('error'):
        lines.append(f"[Bocha ERROR] {str(result.get('error'))[:800]}")
    answer = str(result.get('answer') or '').strip()
    if answer:
        lines.append(f"[Bocha answer] {answer[:2000]}")
    for i, it in enumerate(result.get('results') or [], 1):
        title = (it.get('title') or '').strip()
        url = (it.get('url') or '').strip()
        content = (it.get('content') or it.get('snippet') or '').strip()
        lines.append(f"[Bocha result {i}] title={title}\n  url={url}\n  content={content[:1200]}")
    write_search_trace('\n'.join(lines))
    return result


def tavily_search(
    query: str,
    session_id: str,
    user_text: str,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    """Compatibility wrapper for the historical search tool name; runtime uses Bocha."""
    return search_web(query, session_id, user_text, max_results=max_results)


def _post_tavily_search_with_retry(payload: Mapping[str, Any]):
    """Compatibility wrapper for older callers that posted directly to search."""
    if not isinstance(payload, Mapping):
        raise RuntimeError('invalid Bocha payload')
    query = str(payload.get('query') or '').strip()
    max_results = payload.get('count') or payload.get('max_results')
    return search_web(query, '', query, max_results=int(max_results) if max_results else None)


def _legacy_post_tavily_search_with_retry(payload: Mapping[str, Any]):
    """Deprecated alias for old tests or callers outside the main search path."""
    return _post_tavily_search_with_retry(payload)


def build_search_context_from_tavily(data: Dict[str, Any]) -> str:
    """将搜索返回拼成多段文本，注入 LLM 的「检索参考」区块。"""
    parts: List[str] = []
    ans = data.get('answer', '')
    if ans:
        parts.append(f'摘要: {ans}')
    for i, it in enumerate(data.get('results', []) or [], 1):
        title = (it.get('title') or '').strip()
        url = (it.get('url') or '').strip()
        content = (
            it.get('content')
            or it.get('snippet')
            or it.get('summary')
            or it.get('description')
            or ''
        )
        content = str(content or '').strip()
        if not (title or content or url):
            continue
        line = f"{i}. {title}".strip()
        if content:
            line += f"\n   {content}"
        if url:
            line += f"\n   来源: {url}"
        parts.append(line)
    if not parts:
        err = str(data.get('error') or '').strip()
        if err:
            return f"搜索服务暂不可用：{err}"
        return ''
    return '\n\n'.join(parts)


def _tavily_result_items(data: Mapping[str, Any], limit: int = 5) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for raw in list(data.get('results') or [])[: max(1, int(limit))]:
        if not isinstance(raw, Mapping):
            continue
        items.append(
            {
                'title': str(raw.get('title') or '').strip(),
                'url': str(raw.get('url') or '').strip(),
                'content': str(raw.get('content') or raw.get('snippet') or '').strip(),
                'score': raw.get('score'),
            }
        )
    return items


def _search_preview_text(data: Mapping[str, Any], limit: int = 2, max_chars: int = 280) -> str:
    if not isinstance(data, Mapping):
        return ''
    parts: List[str] = []
    answer = str(data.get('answer') or '').strip()
    if answer:
        parts.append(answer)
    for item in _tavily_result_items(data, limit=limit):
        title = str(item.get('title') or '').strip()
        content = str(item.get('content') or item.get('snippet') or '').strip()
        snippet = content[:120].strip()
        if title and snippet:
            parts.append(f'{title}: {snippet}')
        elif snippet:
            parts.append(snippet)
    if not parts and data.get('error'):
        parts.append(f"搜索失败：{data.get('error')}")
    preview = ' | '.join(part for part in parts if part).strip()
    if len(preview) > max_chars:
        preview = preview[: max_chars - 1].rstrip() + '…'
    return preview


def _research_evidence_items(data: Mapping[str, Any], query: str, limit: int = 5) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    answer = str((data or {}).get('answer') or '').strip()
    if answer:
        items.append({'title': 'Search answer', 'url': '', 'content': answer, 'query': query, 'source': 'search_answer', 'trusted': False})
    for item in _tavily_result_items(data, limit=limit):
        content = str(item.get('content') or '').strip()
        title = str(item.get('title') or '').strip()
        if not content and not title:
            continue
        items.append(
            {
                'title': title,
                'url': str(item.get('url') or '').strip(),
                'content': content,
                'query': query,
                'source': 'search_result',
                'trusted': True,
                'score': item.get('score'),
            }
        )
    return items


def _evidence_text(evidence_items: List[Mapping[str, Any]], max_chars: int = 6000, *, trusted_only: bool = True) -> str:
    parts: List[str] = []
    for i, item in enumerate(evidence_items, 1):
        if trusted_only and item.get('source') == 'search_answer':
            continue
        title = str(item.get('title') or '').strip()
        content = str(item.get('content') or '').strip()
        url = str(item.get('url') or '').strip()
        bit = f'[{i}]'
        if title:
            bit += f' title={title}'
        if content:
            bit += f' content={content}'
        if url:
            bit += f' url={url}'
        parts.append(bit)
    return '\n'.join(parts)[:max_chars]


def _infer_required_facts(question: str) -> List[str]:
    q = question or ''
    facts: List[str] = []
    if any(k in q for k in ('冠军', '获胜者', '得主', '榜首', '票房冠军')):
        facts.append('target_entity')
    if any(k in q for k in ('家乡', '出生地', '出生在哪里', '来自哪里', '故乡')):
        facts.append('hometown_or_birthplace')
    if any(k in q for k in ('所在省份', '哪个省', '哪一省', '属于哪个省')):
        facts.append('province')
    if '省会' in q:
        facts.append('capital')
    if '导演' in q:
        facts.append('director')
    if '教练' in q:
        facts.append('coach')
    if any(k in q for k in ('母校', '毕业于', '哪所大学', '学校')):
        facts.append('alma_mater')
    if not facts:
        facts.append('answer')
    return facts


def _relative_query_year(text: str) -> str:
    t = text or ''
    now_year = datetime.now(ZoneInfo('Asia/Shanghai')).year
    if '去年' in t:
        return str(now_year - 1)
    if '今年' in t:
        return str(now_year)
    m = re.search(r'(20\d{2})', t)
    return m.group(1) if m else ''


def _initial_entity_query(question: str) -> str:
    q = (question or '').strip()
    year = _relative_query_year(q)
    year_prefix = f'{year} ' if year else ''
    if '斯诺克' in q and '世锦赛' in q:
        return f'{year_prefix}World Snooker Championship winner champion 斯诺克世锦赛 冠军'
    if '澳网' in q:
        return f'{year_prefix}Australian Open winner champion 澳网 冠军'
    m = re.search(r'(.{0,80}?(?:冠军|获胜者|得主|榜首|票房冠军))', q)
    if m:
        base = m.group(1)
        base = re.sub(r'(的家乡.*|的出生地.*|所在省份.*|省会.*|导演.*|教练.*|母校.*)$', '', base)
        return f'{year_prefix}{base} 是谁 winner champion'.strip()
    return q


def _is_supported_value(value: Any, evidence_items: List[Mapping[str, Any]]) -> bool:
    text = _evidence_text(evidence_items, max_chars=12000, trusted_only=True).lower()
    value_text = str(value or '').strip().lower()
    if not value_text:
        return False
    if value_text in text:
        return True
    collapsed = re.sub(r'\s+', '', value_text)
    return bool(collapsed and collapsed in re.sub(r'\s+', '', text))


def _clean_extracted_entity(value: str) -> str:
    cleaned = str(value or '').strip(" .,:;，。；：'\"")
    cleaned = re.split(r'\s+(?:has\s+been|have\s+been|was|were|is|are|after|before|from|in)\b', cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip(" .,:;，。；：'\"")


def _extract_champion_name_from_search(text: str) -> str:
    hay = text or ''
    patterns = [
        r'(?:champion|winner)\s+(?:is|was|:)\s*([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){1,3})',
        r'([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){1,3})\s+(?:won|wins|defeated|beat|beats|is the champion)',
        r'([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){1,3})\s+(?:has\s+been\s+)?(?:crowned|becomes|became).{0,80}champion',
        r'([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){1,3})\s+beats?.{0,80}(?:to\s+become|and\s+becomes).{0,80}champion',
        r'(?:冠军|夺冠者|获胜者|得主)(?:是|为|：|:)?\s*([\u4e00-\u9fff]{2,8})',
        r'([\u4e00-\u9fff]{2,8})(?:夺得|获得|赢得).{0,18}(?:冠军|世锦赛|公开赛)',
        r'([\u4e00-\u9fff]{2,8}).{0,30}(?:夺冠|首夺|摘得|加冕|成为).{0,30}(?:冠军|世锦赛)',
    ]
    bad = {'World Snooker', 'Snooker Championship', 'Australian Open', 'The World'}
    for pat in patterns:
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if not m:
            continue
        name = _clean_extracted_entity(m.group(1))
        if name and name not in bad and len(name) <= 60:
            return name
    return ''


def _extract_generic_named_entity(text: str) -> str:
    hay = text or ''
    champion = _extract_champion_name_from_search(hay)
    if champion:
        return champion
    patterns = [
        r'(?:winner|recipient|laureate|president|CEO|director|coach)\s+(?:is|was|:)\s*([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){0,4})',
        r'([\u4e00-\u9fff]{2,8})(?:获得|赢得|当选|担任|执导)',
        r'(?:是|为|叫|名叫)([\u4e00-\u9fff]{2,8})',
    ]
    for pat in patterns:
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if m:
            value = _clean_extracted_entity(m.group(1))
            if value and len(value) <= 60:
                return value
    return ''


def _extract_home_from_search(text: str, entity: str = '') -> str:
    hay = text or ''
    if entity:
        idx = hay.lower().find(entity.lower())
        if idx >= 0:
            hay = hay[max(0, idx - 240): idx + 700]
    patterns = [
        r'(?:born|birthplace|hometown|home town)\s+(?:is|was|in|at|:)?\s*([A-Z][A-Za-z\'’. -]+(?:,\s*[A-Z][A-Za-z\'’. -]+){0,3})',
        r'(?:was|were)\s+born\s+in\s+([A-Z][A-Za-z\'’. -]+(?:,\s*[A-Z][A-Za-z\'’. -]+){0,3})',
        r'(?:comes|came)\s+from\s+([A-Z][A-Za-z\'’. -]+(?:,\s*[A-Z][A-Za-z\'’. -]+){0,3})',
        r'(?:出生于|出生在|出生地(?:是|为|：|:)?|家乡(?:是|为|：|:)?|来自)([\u4e00-\u9fffA-Za-z0-9·\'’.,， -]{2,40})',
    ]
    stop_words = ('。', '，', ',', ';', '；', '\n', ' and ', ' who ', ' where ', ' with ', ' in northwest', ' in northern', ' in southern')
    for pat in patterns:
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if not m:
            continue
        value = m.group(1).strip(" .,:;，。；：'\"")
        for stop in stop_words:
            pos = value.lower().find(stop.strip().lower()) if stop.strip() else -1
            if pos > 0:
                value = value[:pos].strip(" .,:;，。；：'\"")
        if value and len(value) <= 60:
            return value
    return ''


def _extract_province_for_place(text: str, place: str = '') -> str:
    hay = text or ''
    if place:
        idx = hay.lower().find(place.lower())
        if idx >= 0:
            hay = hay[max(0, idx - 220): idx + 500]
    return _extract_province_from_text(hay)


def _extract_province_from_text(text: str) -> str:
    hay = text or ''
    patterns = [
        r'\b([A-Z][A-Za-z\'’-]{1,30})\s+(?:Province|province)',
        r'(?:located|lies|is)\s+(?:in|within)\s+([A-Z][A-Za-z\'’ -]+)\s+(?:Province|province)',
        r'(?:province\s+of|Province\s+of)\s+([A-Z][A-Za-z\'’ -]+)',
        r'(?:位于|属于|隶属|地处)([\u4e00-\u9fff]{2,12})(?:省|自治区|特别行政区)',
        r'([\u4e00-\u9fff]{2,12})(?:省|自治区|特别行政区)',
    ]
    for pat in patterns:
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if m:
            value = m.group(1).strip(" .,:;，。；：'\"")
            if value and len(value) <= 40:
                return value
    return ''


def _extract_capital_for_province(text: str, province: str = '') -> str:
    hay = text or ''
    if province:
        idx = hay.lower().find(province.lower())
        if idx >= 0:
            hay = hay[max(0, idx - 260): idx + 600]
    return _extract_capital_from_text(hay)


def _extract_capital_from_text(text: str) -> str:
    hay = text or ''
    patterns = [
        r'(?:capital city|capital)\s+(?:of\s+[A-Z][A-Za-z\'’ -]+\s+)?(?:is|:)\s*([A-Z][A-Za-z\'’ -]+)',
        r'([A-Z][A-Za-z\'’ -]+)\s+is\s+the\s+capital\s+(?:city\s+)?of',
        r'(?:省会|首府)(?:是|为|：|:)?\s*([\u4e00-\u9fffA-Za-z\'’ -]{2,30})',
    ]
    for pat in patterns:
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if m:
            value = m.group(1).strip(" .,:;，。；：'\"")
            if value and len(value) <= 40:
                return value
    return ''


def _extract_named_relation(text: str, relation: str) -> str:
    hay = text or ''
    patterns_by_relation = {
        'director': [
            r'(?:directed by|director is|director:)\s*([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){0,4})',
            r'(?:导演(?:是|为|：|:)?)([\u4e00-\u9fffA-Za-z·\'’ -]{2,40})',
        ],
        'coach': [
            r'(?:coached by|coach is|coach:)\s*([A-Z][A-Za-z\'’.-]+(?:\s+[A-Z][A-Za-z\'’.-]+){0,4})',
            r'(?:教练(?:是|为|：|:)?)([\u4e00-\u9fffA-Za-z·\'’ -]{2,40})',
        ],
        'alma_mater': [
            r'(?:alma mater is|alma mater:|graduated from|attended)\s*([A-Z][A-Za-z\'’.& -]+)',
            r'(?:母校(?:是|为|：|:)?|毕业于)([\u4e00-\u9fffA-Za-z·\'’& -]{2,50})',
        ],
    }
    for pat in patterns_by_relation.get(relation, []):
        m = re.search(pat, hay, flags=re.IGNORECASE)
        if m:
            value = m.group(1).strip(" .,:;，。；：'\"")
            if value and len(value) <= 80:
                return value
    return ''


def _extract_research_facts(question: str, evidence_items: List[Mapping[str, Any]], existing: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    facts: Dict[str, Any] = dict(existing or {})
    text = _evidence_text(evidence_items, max_chars=9000, trusted_only=True)
    if 'target_entity' not in facts:
        entity = _extract_generic_named_entity(text)
        if entity:
            facts['target_entity'] = entity
    if 'hometown_or_birthplace' not in facts:
        home = _extract_home_from_search(text, str(facts.get('target_entity') or ''))
        if home and _is_supported_value(home, evidence_items):
            facts['hometown_or_birthplace'] = home
    if 'province' not in facts:
        province = _extract_province_for_place(text, str(facts.get('hometown_or_birthplace') or ''))
        if province and _is_supported_value(province, evidence_items):
            facts['province'] = province
    if 'capital' not in facts:
        capital = _extract_capital_for_province(text, str(facts.get('province') or ''))
        if capital and _is_supported_value(capital, evidence_items):
            facts['capital'] = capital
    for relation in ('director', 'coach', 'alma_mater'):
        if relation not in facts:
            value = _extract_named_relation(text, relation)
            if value:
                facts[relation] = value
    if 'answer' not in facts:
        for item in evidence_items:
            if str(item.get('source') or '') in {'search_answer', 'tavily_answer'} and str(item.get('content') or '').strip():
                if _infer_required_facts(question) == ['answer']:
                    facts['answer'] = str(item.get('content') or '').strip()
                break
    return facts


def _generic_answer_from_evidence(question: str, evidence_items: List[Mapping[str, Any]]) -> str:
    if _infer_required_facts(question) != ['answer']:
        return ''
    for item in evidence_items:
        if not isinstance(item, Mapping):
            continue
        content = str(item.get('content') or item.get('snippet') or '').strip()
        title = str(item.get('title') or '').strip()
        text = f'{title} {content}'.strip()
        if len(text) < 12:
            continue
        if any(marker in text for marker in ('仍缺关键事实', '缺少关键事实', '暂无相关结果', '没有找到相关结果')):
            continue
        return content[:800].strip() or title[:200].strip()
    return ''


def _missing_required_facts(question: str, facts: Mapping[str, Any]) -> List[str]:
    return [key for key in _infer_required_facts(question) if not facts.get(key)]


def _last_resolved_target(facts: Mapping[str, Any]) -> str:
    for key in ('capital', 'province', 'hometown_or_birthplace', 'target_entity', 'answer'):
        value = str(facts.get(key) or '').strip()
        if value:
            return value
    return ''


def _next_research_query(question: str, facts: Mapping[str, Any], missing: List[str], previous_queries: List[str]) -> str:
    missing_key = missing[0] if missing else ''
    target = _last_resolved_target(facts)
    if missing_key == 'target_entity':
        query = _initial_entity_query(question)
    elif missing_key == 'hometown_or_birthplace' and target:
        query = f'{target} hometown birthplace born 家乡 出生地'
    elif missing_key == 'province' and target:
        query = f'{target} province administrative division 所在省份'
    elif missing_key == 'capital' and target:
        query = f'{target} capital city 省会'
    elif missing_key == 'director' and target:
        query = f'{target} director 导演'
    elif missing_key == 'coach' and target:
        query = f'{target} coach 教练'
    elif missing_key == 'alma_mater' and target:
        query = f'{target} alma mater graduated from 母校'
    elif target:
        query = f'{target} {missing_key} {question}'
    else:
        query = question
    query = query.strip()
    if query in previous_queries:
        for suffix in (' official source', ' reliable source', ' Wikipedia'):
            candidate = f'{query} {suffix}'.strip()
            if candidate not in previous_queries:
                return candidate
        return ''
    return query


def _compose_research_answer(question: str, facts: Mapping[str, Any]) -> str:
    if facts.get('final_answer'):
        return str(facts.get('final_answer') or '').strip()
    if facts.get('answer') and _infer_required_facts(question) == ['answer']:
        return str(facts.get('answer') or '').strip()
    labels = {
        'target_entity': '对象',
        'hometown_or_birthplace': '家乡或出生地',
        'province': '所在省份',
        'capital': '省会',
        'director': '导演',
        'coach': '教练',
        'alma_mater': '母校',
    }
    ordered = [key for key in _infer_required_facts(question) if facts.get(key)]
    if not ordered:
        return ''
    final_key = ordered[-1]
    final_value = str(facts.get(final_key) or '').strip()
    chain = '，'.join(f'{labels.get(key, key)}是{facts.get(key)}' for key in ordered if facts.get(key))
    if final_value:
        return f'据联网查询结果，{chain}。所以这个问题的答案是：{final_value}。'
    return ''


def _research_answerability(question: str, facts: Mapping[str, Any], evidence_items: List[Mapping[str, Any]], stopped_by: str = '') -> Dict[str, Any]:
    softened_facts = dict(facts or {})
    if _infer_required_facts(question) == ['answer'] and not softened_facts.get('answer'):
        generic_answer = _generic_answer_from_evidence(question, evidence_items)
        if generic_answer:
            softened_facts['answer'] = generic_answer
    missing = _missing_required_facts(question, softened_facts)
    answer = _compose_research_answer(question, softened_facts) if not missing else ''
    return {
        'can_answer': bool(answer and not missing),
        'answer': answer,
        'confidence': 'medium' if answer and not missing else 'low',
        'missing_facts': missing,
        'evidence_count': len(evidence_items),
        'stopped_by': stopped_by,
    }


def fetch_sensevoice_emotion_coarse(audio_bytes: bytes) -> Optional[str]:
    """调用 SenseVoice 情绪微服务，返回 coarse 标签；失败返回 None（上层 emotion 为 neutral）。"""
    if not audio_bytes or not SENSEVOICE_EMOTION_URL:
        return None
    try:
        r = requests.post(
            f'{SENSEVOICE_EMOTION_URL}/emotion/sensevoice',
            files={'file': ('audio.wav', audio_bytes, 'audio/wav')},
            timeout=SENSEVOICE_EMOTION_TIMEOUT,
        )
        data = r.json() if r.headers.get('content-type', '').startswith('application/json') else {}
        if r.status_code == 200 and data.get('ok'):
            c = (data.get('emotion_coarse') or '').strip()
            if c in ('neutral', 'negative', 'positive', 'curious'):
                return c
        logger.warning(
            'sensevoice emotion not ok status=%s body=%s',
            r.status_code,
            str(data)[:200],
        )
    except Exception as e:
        logger.warning('sensevoice emotion request failed: %s', e)
    return None


def _timed_asr_transcribe(
    audio_bytes: bytes,
    filename: str | None = None,
    content_type: str | None = None,
    session_id: str | None = None,
    chunk_id: int | None = None,
    is_final: bool | None = None,
    vad_verify: bool | None = None,
) -> tuple[bool, str, str, float, List[Dict[str, Any]]]:
    """POST ASR，返回 (ok, raw_text, err_detail, elapsed_ms, service_node_timings)。"""
    t0 = time.perf_counter()
    ok_asr = False
    raw_text = ''
    err_detail = ''
    service_node_timings: List[Dict[str, Any]] = []
    try:
        safe_name = (filename or '').strip() or 'audio.webm'
        safe_type = (content_type or '').strip() or 'application/octet-stream'
        files = {'file': (safe_name, audio_bytes, safe_type)}
        form_data: Dict[str, str] = {}
        if session_id is not None:
            form_data['session_id'] = str(session_id)
        if chunk_id is not None:
            form_data['chunk_id'] = str(chunk_id)
        if is_final is not None:
            form_data['is_final'] = 'true' if is_final else 'false'
        if vad_verify is not None:
            form_data['vad_verify'] = 'true' if vad_verify else 'false'
        r = requests.post(f'{ASR_URL}/asr/transcribe', files=files, data=form_data, timeout=120)
        data = r.json()
        if r.status_code == 200 and data.get('ok'):
            ok_asr = True
            raw_text = data.get('text', '') or ''
            for data_key, node in (
                ('total_ms', 'asr.service_total'),
                ('asr_ms', 'asr.service_model'),
                ('vad_ms', 'asr.service_vad'),
                ('vad_trim_ms', 'asr.service_trim'),
            ):
                value = data.get(data_key)
                if value is not None:
                    service_node_timings.extend(timing_chunk_elapsed(node, value))
        else:
            err_detail = str(data.get('error', 'unknown'))
    except Exception as e:
        err_detail = str(e)
    return ok_asr, raw_text, err_detail, (time.perf_counter() - t0) * 1000, service_node_timings


def _timed_sensevoice_emotion(audio_bytes: bytes) -> tuple[Optional[str], float]:
    """SenseVoice 情绪调用 wall 耗时（与 fetch_sensevoice_emotion_coarse 一致）。"""
    t0 = time.perf_counter()
    emo = fetch_sensevoice_emotion_coarse(audio_bytes)
    return emo, (time.perf_counter() - t0) * 1000


def run_asr_and_emotion_for_audio(
    audio_bytes: bytes,
    parallel: bool,
    filename: str | None = None,
    content_type: str | None = None,
    session_id: str | None = None,
    chunk_id: int | None = None,
    is_final: bool | None = None,
    vad_verify: bool | None = None,
) -> tuple[bool, str, str, Optional[str], List[Dict[str, Any]]]:
    """ASR + SenseVoice：parallel=True 时线程池并行；False 时先 ASR 后情绪（显存紧张时优先转写）。"""
    chunks: List[Dict[str, Any]] = []
    if parallel:
        t_par = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_asr = pool.submit(
                _timed_asr_transcribe,
                audio_bytes,
                filename,
                content_type,
                session_id,
                chunk_id,
                is_final,
                vad_verify,
            )
            fut_sv = pool.submit(_timed_sensevoice_emotion, audio_bytes)
            ok_asr, raw_text, err_detail, ms_asr, asr_service_timings = fut_asr.result()
            emotion_preset, ms_sv = fut_sv.result()
        wall_ms = (time.perf_counter() - t_par) * 1000
        chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
        chunks.extend(asr_service_timings)
        chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
        chunks.extend(timing_chunk_elapsed('asr.parallel_asr_emotion', wall_ms))
        return ok_asr, raw_text, err_detail, emotion_preset, chunks
    ok_asr, raw_text, err_detail, ms_asr, asr_service_timings = _timed_asr_transcribe(
        audio_bytes,
        filename,
        content_type,
        session_id,
        chunk_id,
        is_final,
        vad_verify,
    )
    chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
    chunks.extend(asr_service_timings)
    emotion_preset, ms_sv = _timed_sensevoice_emotion(audio_bytes)
    chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
    return ok_asr, raw_text, err_detail, emotion_preset, chunks


def check_service(url: str, name: str) -> dict:
    """探测下游服务 /health，供聚合健康检查使用。"""
    try:
        r = requests.get(f'{url}/health', timeout=3)
        data = r.json() if r.headers.get('content-type', '').startswith('application/json') else {'raw': r.text[:300]}
        return {'name': name, 'ok': r.status_code == 200 and data.get('ok', True), 'status_code': r.status_code, 'detail': data}
    except Exception as e:
        return {'name': name, 'ok': False, 'status_code': None, 'detail': {'error': str(e)}}


def write_status(payload: dict):
    """将最近一次聚合健康状态落盘，供 /ops/status 读取。"""
    payload['timestamp'] = datetime.utcnow().isoformat() + 'Z'
    STATUS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def _coerce_units(payload: dict) -> Dict[str, Any]:
    """稳健读取请求体中的 units 字段，确保结果是字典。"""
    units = payload.get('units', {})
    return units if isinstance(units, dict) else {}


def call_llm_with_retry(prompt: str, retries: int = 3, interval_s: int = 2, timeout_s: int = 90) -> tuple[str, str]:
    """POST 本地 LLM 服务；失败重试。返回 (回复文本, 简短元信息字符串)。"""
    last_error = ''
    for _ in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(f'{LLM_URL}/v1/chat/completions', json={'prompt': prompt}, timeout=timeout_s)
            dt = int((time.time() - t0) * 1000)
            data = resp.json()
            if resp.status_code == 200 and data.get('ok'):
                text = (data.get('text') or '').strip() or '刚才这句我没处理完整，请您再说一遍。'
                return text, f'ok http={resp.status_code} elapsed_ms={dt}'
            last_error = data.get('error', f'status_{resp.status_code}')
        except Exception as e:
            last_error = str(e)
        time.sleep(interval_s)
    return f'LLM接口异常：{last_error}', f'fail last_error={last_error}'


def iter_llm_stream_token_text(prompt: str) -> Iterator[str]:
    """单次尝试：从 LLM 流式 NDJSON 产出 token 文本片段（生成器）。"""
    with requests.post(
        f'{LLM_URL}/v1/chat/completions/stream',
        json={'prompt': prompt},
        stream=True,
        timeout=120,
    ) as resp:
        if resp.status_code != 200:
            detail = resp.text[:500] if resp.text else f'status_{resp.status_code}'
            raise RuntimeError(detail)
        for raw in resp.iter_lines(decode_unicode=True):
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            typ = obj.get('type')
            if typ == 'token':
                yield str(obj.get('text', ''))
            elif typ == 'error':
                raise RuntimeError(str(obj.get('message', 'stream_error')))
            elif typ == 'end':
                if not obj.get('ok'):
                    raise RuntimeError('stream_end_not_ok')
                return


_TTS_PCM_CACHE: Dict[str, Dict[str, Any]] = {}
_TTS_PCM_CACHE_ORDER: List[str] = []
_TTS_PCM_CACHE_LOCK = threading.Lock()
_TTS_PCM_CACHE_EVICTIONS = 0
_VOICE_PROFILE_PREPARED: Dict[str, Dict[str, Any]] = {}
_VOICE_PROFILE_PREPARED_ORDER: List[str] = []
_VOICE_PROFILE_PREPARED_LOCK = threading.Lock()


def _normalize_persona_voice(persona: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(persona, Mapping):
        return None
    voice_id = str(persona.get('voice_id') or '').strip()
    if not voice_id:
        return None
    raw_config = persona.get('voice_config')
    if isinstance(raw_config, Mapping):
        voice_config = dict(raw_config)
    else:
        voice_config = {}
    return {
        'user_id': str(persona.get('user_id') or '').strip(),
        'persona_id': str(persona.get('id') or persona.get('persona_id') or '').strip(),
        'voice_id': voice_id,
        'voice_name': str(persona.get('voice_name') or '').strip(),
        'voice_provider': str(persona.get('voice_provider') or 'qwen3_tts').strip().lower() or 'qwen3_tts',
        'voice_config': voice_config,
    }


def _normalize_persona_avatar(persona: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(persona, Mapping):
        return None
    avatar_id = str(persona.get('avatar_id') or '').strip()
    if not avatar_id:
        return None
    raw_config = persona.get('avatar_config')
    if isinstance(raw_config, Mapping):
        avatar_config = dict(raw_config)
    else:
        avatar_config = {}
    provider = str(persona.get('avatar_provider') or 'flashhead').strip().lower() or 'flashhead'
    return {
        'user_id': str(persona.get('user_id') or '').strip(),
        'persona_id': str(persona.get('id') or persona.get('persona_id') or '').strip(),
        'avatar_id': avatar_id,
        'avatar_name': str(persona.get('avatar_name') or '').strip(),
        'avatar_provider': provider,
        'avatar_config': avatar_config,
        'avatar_preview_url': str(persona.get('avatar_preview_url') or '').strip(),
    }


def _avatar_mode_from_binding(persona_avatar: Optional[Mapping[str, Any]]) -> tuple[str, bool, str]:
    if not isinstance(persona_avatar, Mapping) or not str(persona_avatar.get('avatar_id') or '').strip():
        return DIGITAL_HUMAN_MODE, False, ''
    provider = str(persona_avatar.get('avatar_provider') or '').strip().lower()
    mapping = {
        'flashhead': 'flashhead_2d',
        'flashhead_2d': 'flashhead_2d',
        'soulx_flashhead': 'flashhead_2d',
        '2d_clone': 'flashhead_2d',
        'musetalk': 'musetalk',
        'musetalk_v15': 'musetalk',
        'realtime_2d': 'musetalk',
        'default': DIGITAL_HUMAN_MODE,
        '': DIGITAL_HUMAN_MODE,
    }
    if provider not in mapping:
        return DIGITAL_HUMAN_MODE, True, f'unsupported_avatar_provider:{provider}'
    resolved = mapping[provider]
    fallback = provider in {'default', ''}
    return resolved, fallback, ''


def _persona_voice_profile(persona_voice: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(persona_voice, Mapping):
        return None
    config = persona_voice.get('voice_config')
    if not isinstance(config, Mapping):
        return None
    source_audio_path = str(config.get('source_audio_path') or '').strip()
    if not source_audio_path:
        return None
    ref_path = Path(source_audio_path)
    if not ref_path.exists():
        return None
    return {
        'voice_id': str(persona_voice.get('voice_id') or ''),
        'session_id': str(persona_voice.get('user_id') or ''),
        'reference_audio_path': str(ref_path),
        'filename': str(config.get('source_filename') or ref_path.name),
        'content_type': str(config.get('source_content_type') or ''),
        'ref_text': str(config.get('ref_text') or ''),
        'language': str(config.get('language') or os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese')),
        'realtime_voice_profile_id': str(config.get('realtime_voice_profile_id') or ''),
        'realtime_voice': str(config.get('realtime_voice') or ''),
        'realtime_target_model': str(config.get('realtime_target_model') or ''),
        'realtime_prepared_at': str(config.get('realtime_prepared_at') or ''),
    }


def _persona_avatar_source_image_path(persona_avatar: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(persona_avatar, Mapping):
        return ''
    config = persona_avatar.get('avatar_config')
    if not isinstance(config, Mapping):
        return ''
    source_image_path = str(config.get('source_image_path') or '').strip()
    if not source_image_path:
        return ''
    path = Path(source_image_path)
    return str(path) if path.exists() else ''


def _voice_cache_id(
    voice_profile: Optional[Dict[str, Any]],
    persona_voice: Optional[Dict[str, Any]] = None,
) -> str:
    if not voice_profile:
        if not persona_voice:
            return 'preset'
        return '|'.join([
            'persona_voice',
            str(persona_voice.get('voice_provider') or 'default'),
            str(persona_voice.get('voice_id') or ''),
            json.dumps(persona_voice.get('voice_config') or {}, ensure_ascii=False, sort_keys=True),
        ])
    return str(voice_profile.get('voice_id') or voice_profile.get('reference_audio_path') or 'voice_clone')


def _tts_cache_key(
    text: str,
    emotion: str,
    voice_profile: Optional[Dict[str, Any]],
    persona_voice: Optional[Dict[str, Any]] = None,
) -> str:
    model_version = os.getenv('TTS_MODEL_VERSION', 'qwen3_tts')
    raw = '|'.join([
        model_version,
        _voice_cache_id(voice_profile, persona_voice),
        emotion or 'neutral',
        os.getenv('TTS_SPEED', 'default'),
        text or '',
    ])
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()


def _tts_cache_snapshot() -> Dict[str, Any]:
    with _TTS_PCM_CACHE_LOCK:
        return {
            'items': len(_TTS_PCM_CACHE),
            'evictions': _TTS_PCM_CACHE_EVICTIONS,
        }


def _get_tts_cache(key: str) -> Optional[Dict[str, Any]]:
    if not ENABLE_TTS_CACHE:
        return None
    with _TTS_PCM_CACHE_LOCK:
        cached = _TTS_PCM_CACHE.get(key)
        if cached is None:
            return None
        out = dict(cached)
        out['cache_hit'] = True
        return out


def _put_tts_cache(key: str, payload: Dict[str, Any]) -> None:
    global _TTS_PCM_CACHE_EVICTIONS
    if not ENABLE_TTS_CACHE or not payload.get('ok'):
        return
    with _TTS_PCM_CACHE_LOCK:
        if key not in _TTS_PCM_CACHE:
            _TTS_PCM_CACHE_ORDER.append(key)
        _TTS_PCM_CACHE[key] = dict(payload)
        while len(_TTS_PCM_CACHE_ORDER) > TTS_CACHE_MAX_ITEMS:
            old = _TTS_PCM_CACHE_ORDER.pop(0)
            _TTS_PCM_CACHE.pop(old, None)
            _TTS_PCM_CACHE_EVICTIONS += 1


def _safe_tts_cache_debug(key: str) -> str:
    return (key or '')[:12]


def get_tts_speak_policy(intent: str, risk_level: str = 'low', content_type: str = '') -> Dict[str, Any]:
    """Return optional voice-summary policy. By default TTS speaks the full LLM response."""
    intent = canonicalize_intent(intent or 'chat')
    risk = str(risk_level or 'low').lower()
    ctype = str(content_type or '').strip().lower()
    if risk in {'high', 'critical', 'emergency'} or intent == 'health_emergency':
        return {'name': 'high_risk', 'max_chars': 220, 'min_chars': 80, 'protect_safety': True}
    if intent in {'health_consult', 'health_state_share'}:
        return {'name': 'health', 'max_chars': 220, 'min_chars': 80, 'protect_safety': False}
    if intent == 'weather_query':
        return {'name': 'weather', 'max_chars': 140, 'min_chars': 50, 'protect_safety': False}
    if intent == 'reminder_create':
        return {'name': 'reminder', 'max_chars': 100, 'min_chars': 30, 'protect_safety': False}
    if intent == 'content_request':
        if ctype == 'story':
            return {'name': 'story', 'max_chars': 800, 'min_chars': 300, 'protect_safety': False}
        if ctype == 'news':
            return {'name': 'news', 'max_chars': 320, 'min_chars': 120, 'protect_safety': False}
        if ctype == 'music':
            return {'name': 'music', 'max_chars': 100, 'min_chars': 30, 'protect_safety': False}
        return {'name': 'content', 'max_chars': 260, 'min_chars': 80, 'protect_safety': False}
    if intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'}:
        return {'name': 'memory', 'max_chars': 120, 'min_chars': 30, 'protect_safety': False}
    if intent == 'chat':
        return {'name': 'chat', 'max_chars': 160, 'min_chars': 40, 'protect_safety': False}
    return {'name': 'fallback', 'max_chars': 180, 'min_chars': 50, 'protect_safety': False}


def get_response_length_instruction(intent: str, slots: Optional[Dict[str, Any]] = None, user_text: str = '') -> str:
    """Return intent-aware response length guidance for the LLM prompt."""
    slots = slots or {}
    content_type = str(slots.get('content_type') or '').strip().lower()
    raw = str(user_text or '')
    intent = canonicalize_intent(intent or 'chat')
    if intent == 'content_request' and content_type == 'story':
        return (
            '回复长度控制：这是讲故事请求，请讲一个完整、轻松、适合老人听的小故事，'
            '约 350-600 个中文字符，分成 5-8 个短自然段或短句群；'
            '有开头、经过和温暖结尾，不要只给故事简介。'
        )
    if intent == 'content_request' and content_type == 'joke':
        return '回复长度控制：这是笑话/段子请求，可以用 120-220 个中文字符讲完整，结尾轻松，不要解释太多。'
    if intent == 'content_request' and content_type == 'news':
        return '回复长度控制：这是资讯/新闻类请求，用 180-260 个中文字符概括重点，分 3-5 句，适合语音播报。'
    if intent == 'content_request' and content_type == 'music':
        return '回复长度控制：这是音乐/播放类请求，用 1-2 句确认要播放或推荐的内容，约 40-80 个中文字符。'
    if '故事' in raw or '讲个' in raw or '摆个' in raw:
        return (
            '回复长度控制：用户想听故事，请讲一个完整小故事，约 300-500 个中文字符；'
            '保持句子短、节奏慢，适合语音播报。'
        )
    if intent == 'weather_query':
        return '回复长度控制：这是天气查询，用 2-3 句回答，约 70-120 个中文字符；先说结论，再给温度、降雨或出行提醒。'
    if intent in {'greeting', 'chat'} and any(k in raw for k in ('你好', '早上好', '晚上好', '打个招呼', '打招呼')):
        return '回复长度控制：这是寒暄/打招呼，用 1-2 句自然回应，约 30-70 个中文字符。'
    if intent in {'reminder_create', 'reminder_query', 'reminder_cancel'}:
        return '回复长度控制：这是提醒事项请求，用 1-2 句确认结果或追问缺失信息，约 40-90 个中文字符。'
    if intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'}:
        return '回复长度控制：这是记忆/偏好类表达，用 1-2 句确认你已理解或记住，约 30-70 个中文字符。'
    if intent in {'health_consult', 'health_state_share'}:
        return '回复长度控制：这是健康咨询，用 3-5 句给温和建议，约 120-200 个中文字符；有风险时明确建议联系家属或医生。'
    if intent == 'health_emergency':
        return '回复长度控制：这是高风险健康场景，用 2-4 句直接说明安全动作，约 80-160 个中文字符；优先联系家属、护理中心或急救。'
    return (
        f"回复长度控制：默认用 {LLM_RESPONSE_MAX_SENTENCES} 句以内、约 {LLM_RESPONSE_MAX_CHARS} 个中文字符以内；"
        '语音播报优先，避免长篇解释。除非用户明确要求详细步骤、长故事、故事或完整清单，否则不要展开。'
    )


def _looks_like_story_request_text(text: str) -> bool:
    raw = str(text or '')
    return any(marker in raw for marker in ('故事', '讲个', '讲一个', '摆个', '摆一个'))


def _looks_like_generated_story_memory_line(text: str) -> bool:
    raw = str(text or '')
    if not raw.startswith('助手:'):
        return False
    return any(marker in raw for marker in ('故事', '从前', '小镇', '邻居', '希望您喜欢'))


def _cut_at_natural_boundary(text: str, max_chars: int) -> str:
    clean = re.sub(r'\s+', ' ', str(text or '')).strip()
    if len(clean) <= max_chars:
        return clean
    for sep in ('。', '？', '！', '?', '!', '；', ';', '，', ',', '、'):
        idx = clean.rfind(sep, 0, max_chars + 1)
        if idx >= max(8, int(max_chars * 0.45)):
            return clean[:idx + 1].strip()
    return clean[:max_chars].rstrip('，,、；; ') + '。'


def _protect_high_risk_summary(text: str, max_chars: int) -> str:
    base = _cut_at_natural_boundary(text, max_chars)
    required = ['联系家属', '护理中心', '拨打120']
    if all(k in base for k in required):
        return base
    safety = '请马上联系家属和护理中心，必要时拨打120，先不要独自行动。'
    room = max_chars - len(safety)
    if room <= 8:
        return safety[:max_chars]
    prefix = _cut_at_natural_boundary(text, room).rstrip('。！？!?；;，,、 ')
    return f'{prefix}。{safety}' if prefix else safety


def _summarize_text_for_tts(text: str, max_chars: int = TTS_SPEAK_MAX_CHARS, policy: Optional[Dict[str, Any]] = None) -> str:
    """Keep screen text complete while limiting speech text for pseudo-streaming TTS."""
    clean = re.sub(r'\s+', ' ', str(text or '')).strip()
    if not clean or not TTS_SPEAK_SUMMARY_ONLY or len(clean) <= max_chars:
        return clean
    if policy and policy.get('protect_safety'):
        return _protect_high_risk_summary(clean, max_chars)
    parts = re.findall(r'[^。！？!?；;\n]+[。！？!?；;]?', clean)
    kept: List[str] = []
    total = 0
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if total and total + len(p) > max_chars:
            break
        if not total and len(p) > max_chars:
            kept.append(p[:max_chars].rstrip('，,、；; ') + '。')
            break
        kept.append(p)
        total += len(p)
    return ''.join(kept).strip() or clean[:max_chars].rstrip('，,、；; ') + '。'


def choose_quick_ack_text(state: Mapping[str, Any]) -> str:
    intent = canonicalize_intent(state.get('intent') or 'chat')
    risk = str(state.get('risk_level') or 'low').lower()
    emotion = str(state.get('emotion') or 'neutral')
    slots = dict(state.get('slots') or {})
    content_type = str(slots.get('content_type') or '').strip().lower()
    if risk in {'high', 'critical', 'emergency'} or intent == 'health_emergency':
        text = '别着急，我优先处理。'
    elif intent in {'health_consult', 'health_state_share'}:
        text = '我帮你看看。'
    elif intent == 'weather_query':
        text = '我帮你查天气。'
    elif intent == 'reminder_create':
        text = '我来帮你设置。'
    elif intent == 'content_request':
        text = '我帮你找内容。' if content_type != 'music' else '我给你找一段。'
    elif intent in {'memory_update', 'memory_candidate', 'preference_share', 'self_disclosure'}:
        text = '好的，我会记住。'
    elif emotion == 'negative':
        text = '我陪着您。'
    elif intent == 'chat':
        text = '我在呢。'
    else:
        text = '好的，我来看看。'
    return text[:TTS_QUICK_ACK_MAX_CHARS]


def _post_tts_segment_pcm(
    text: str,
    emotion: str,
    voice_profile: Optional[Dict[str, Any]],
    persona_voice: Optional[Dict[str, Any]] = None,
    *,
    cache_enabled: bool = True,
    tts_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Call speech_service for one TTS segment and return pcm_s16le payload."""
    clean = (text or '').strip()
    if not clean:
        return {'ok': False, 'error': 'text_empty'}
    cache_key = _tts_cache_key(clean, emotion, voice_profile, persona_voice)
    cached = _get_tts_cache(cache_key) if (ENABLE_TTS_CACHE and cache_enabled) else None
    if cached is not None:
        cached['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
        return cached
    timeout = max(10, int(os.getenv('CHATROBOT_TTS_SEGMENT_TIMEOUT_SEC', '180')))
    requested_voice_id = str((persona_voice or {}).get('voice_id') or '')
    requested_provider = str((persona_voice or {}).get('voice_provider') or 'default')
    persona_voice_profile = _persona_voice_profile(persona_voice)

    context_fields = _tts_context_fields(tts_context)

    def _default_pcm_request() -> requests.Response:
        return requests.post(
            f'{SPEECH_SERVICE_URL}/tts/synthesize_pcm',
            json={'text': clean, 'speaker': 'default', 'emotion': emotion or 'neutral', **context_fields},
            timeout=timeout,
        )

    if voice_profile:
        prepared = _ensure_voice_profile_prepared(voice_profile, timeout=timeout)
        voice_profile_id = str(prepared.get('voice_profile_id') or '')
        if prepared.get('ok') and voice_profile_id:
            resp = requests.post(
                f'{SPEECH_SERVICE_URL}/tts/clone_pcm_profile',
                json={
                    'text': clean,
                    'voice_profile_id': voice_profile_id,
                    'language': os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese'),
                    **context_fields,
                },
                timeout=timeout,
            )
            voice_mode = 'voice_id_cache'
        else:
            ref_path = Path(str(voice_profile.get('reference_audio_path') or ''))
            if not ref_path.exists():
                return {'ok': False, 'error': f'voice_reference_missing: {ref_path}'}
            ref_text = str(voice_profile.get('ref_text') or '').strip()
            with ref_path.open('rb') as f:
                resp = requests.post(
                    f'{SPEECH_SERVICE_URL}/tts/clone_pcm',
                    files={'file': (voice_profile.get('filename') or ref_path.name, f, voice_profile.get('content_type') or 'application/octet-stream')},
                    data={
                        'text': clean,
                        'ref_text': ref_text,
                        'language': os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese'),
                        'x_vector_only_mode': 'true' if not ref_text else 'false',
                    },
                    timeout=timeout,
                )
            voice_mode = 'reference_audio_post'
        fallback_to_default = False
        fallback_reason = ''
    elif persona_voice_profile:
        prepared = _ensure_voice_profile_prepared(persona_voice_profile, timeout=timeout)
        voice_profile_id = str(prepared.get('voice_profile_id') or '')
        if prepared.get('ok') and voice_profile_id:
            resp = requests.post(
                f'{SPEECH_SERVICE_URL}/tts/clone_pcm_profile',
                json={
                    'text': clean,
                    'voice_profile_id': voice_profile_id,
                    'language': os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese'),
                    **context_fields,
                },
                timeout=timeout,
            )
            voice_mode = 'persona_asset_voice_profile'
        else:
            ref_path = Path(str(persona_voice_profile.get('reference_audio_path') or ''))
            ref_text = str(persona_voice_profile.get('ref_text') or '').strip()
            with ref_path.open('rb') as f:
                resp = requests.post(
                    f'{SPEECH_SERVICE_URL}/tts/clone_pcm',
                    files={'file': (persona_voice_profile.get('filename') or ref_path.name, f, persona_voice_profile.get('content_type') or 'application/octet-stream')},
                    data={
                        'text': clean,
                        'ref_text': ref_text,
                        'language': os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese'),
                        'x_vector_only_mode': 'true' if not ref_text else 'false',
                    },
                    timeout=timeout,
                )
            voice_mode = 'persona_asset_reference_audio'
        preview_data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code != 200:
            fallback_to_default = True
            fallback_reason = str(preview_data.get('detail') or preview_data.get('error') or f'http_{resp.status_code}')
            logger.warning(
                'tts persona asset voice fallback user_id=%s persona_id=%s voice_id=%s provider=%s reason=%s',
                str((persona_voice or {}).get('user_id') or ''),
                str((persona_voice or {}).get('persona_id') or ''),
                requested_voice_id[:64],
                requested_provider[:32],
                fallback_reason[:200],
            )
            resp = _default_pcm_request()
            data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
            return {
                'ok': False,
                'error': fallback_reason or 'persona_voice_failed',
                'voice_id_requested': requested_voice_id,
                'voice_provider_requested': requested_provider,
                'voice_provider_used': requested_provider or 'qwen3_tts',
                'persona_voice_requested': True,
                'persona_voice_used': False,
                'voice_fallback': False,
                'voice_fallback_reason': fallback_reason,
            }
        fallback_to_default = False
        fallback_reason = ''
    elif persona_voice:
        logger.info(
            'tts persona voice request user_id=%s persona_id=%s voice_id=%s provider=%s',
            str((persona_voice or {}).get('user_id') or ''),
            str(persona_voice.get('persona_id') or ''),
            requested_voice_id[:64],
            requested_provider[:32],
        )
        resp = requests.post(
            f'{SPEECH_SERVICE_URL}/tts/synthesize_pcm',
            json={
                'text': clean,
                'speaker': 'default',
                'emotion': emotion or 'neutral',
                'voice_id': requested_voice_id,
                'voice_provider': requested_provider,
                'voice_config': dict(persona_voice.get('voice_config') or {}),
                **context_fields,
            },
            timeout=timeout,
        )
        fallback_to_default = False
        fallback_reason = ''
        preview_data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code != 200:
            fallback_to_default = True
            fallback_reason = str(preview_data.get('detail') or preview_data.get('error') or f'http_{resp.status_code}')
            logger.warning(
                'tts persona voice fallback user_id=%s persona_id=%s voice_id=%s provider=%s reason=%s',
                str((persona_voice or {}).get('user_id') or ''),
                str((persona_voice or {}).get('persona_id') or ''),
                requested_voice_id[:64],
                requested_provider[:32],
                fallback_reason[:200],
            )
            return {
                'ok': False,
                'error': fallback_reason or 'persona_voice_failed',
                'voice_id_requested': requested_voice_id,
                'voice_provider_requested': requested_provider,
                'voice_provider_used': requested_provider or 'default',
                'persona_voice_requested': True,
                'persona_voice_used': False,
                'voice_fallback': False,
                'voice_fallback_reason': fallback_reason,
            }
    else:
        resp = _default_pcm_request()
        fallback_to_default = False
        fallback_reason = ''
    data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
    if resp.status_code != 200:
        return {'ok': False, 'error': data.get('detail') or data.get('error') or f'http_{resp.status_code}'}
    data['cache_key'] = cache_key
    data['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
    data['cache_hit'] = False
    if voice_profile:
        data.setdefault('voice_clone_mode', voice_mode)
        data.setdefault('voice_profile_cache_enabled', ENABLE_VOICE_PROFILE_CACHE)
        data.setdefault('voice_profile_cache_hit', bool(prepared.get('cache_hit')) if 'prepared' in locals() else False)
        data.setdefault('voice_profile_prepare_ms', prepared.get('prepare_ms') if 'prepared' in locals() else None)
        data.setdefault('voice_profile_id_used', str(prepared.get('voice_profile_id') or '') if 'prepared' in locals() else '')
        data.setdefault('voice_provider_used', 'voice_clone')
    elif persona_voice_profile:
        data.setdefault('voice_clone_mode', voice_mode)
        data.setdefault('voice_profile_cache_enabled', ENABLE_VOICE_PROFILE_CACHE)
        data.setdefault('voice_profile_cache_hit', bool(prepared.get('cache_hit')) if 'prepared' in locals() else False)
        data.setdefault('voice_profile_prepare_ms', prepared.get('prepare_ms') if 'prepared' in locals() else None)
        data.setdefault('voice_profile_id_used', str(prepared.get('voice_profile_id') or '') if 'prepared' in locals() else '')
        data.setdefault('voice_id_requested', requested_voice_id)
        data.setdefault('voice_provider_requested', requested_provider)
        data.setdefault('voice_provider_used', requested_provider or 'qwen3_tts')
        data.setdefault('persona_voice_requested', True)
        data.setdefault('persona_voice_used', True)
        data.setdefault('voice_fallback', fallback_to_default)
        data.setdefault('voice_fallback_reason', fallback_reason)
    elif persona_voice:
        data.setdefault('voice_id_requested', requested_voice_id)
        data.setdefault('voice_provider_requested', requested_provider)
        data.setdefault('voice_provider_used', requested_provider or 'default')
        data.setdefault('persona_voice_requested', True)
        data.setdefault('persona_voice_used', True)
        data.setdefault('voice_fallback', fallback_to_default)
        data.setdefault('voice_fallback_reason', fallback_reason)
    else:
        data.setdefault('voice_provider_used', 'default')
    if cache_enabled and not data.get('voice_fallback'):
        _put_tts_cache(cache_key, data)
    return data


def _iter_tts_segment_stream_events(
    text: str,
    emotion: str,
    voice_profile: Optional[Dict[str, Any]],
    persona_voice: Optional[Dict[str, Any]] = None,
    *,
    tts_context: Optional[Dict[str, Any]] = None,
) -> Iterator[Dict[str, Any]]:
    """Stream one TTS segment from speech_service realtime endpoint."""
    clean = (text or '').strip()
    if not clean:
        yield {'type': 'tts_error', 'error': 'text_empty'}
        return
    timeout = max(10, int(os.getenv('CHATROBOT_TTS_SEGMENT_TIMEOUT_SEC', '180')))
    requested_voice_id = str((persona_voice or {}).get('voice_id') or '')
    requested_provider = str((persona_voice or {}).get('voice_provider') or 'default')
    fallback_to_default = False
    fallback_reason = ''
    realtime_prepared: Dict[str, Any] = {}
    context_fields = _tts_context_fields(tts_context)
    request_body = {'text': clean, 'speaker': 'default', 'emotion': emotion or 'neutral', **context_fields}
    if voice_profile or _persona_voice_profile(persona_voice):
        realtime_prepared = _ensure_realtime_voice_profile_prepared(voice_profile, persona_voice, timeout=timeout)
        if not realtime_prepared.get('ok') or not str(realtime_prepared.get('voice') or ''):
            fallback_to_default = True
            fallback_reason = str(realtime_prepared.get('error') or 'realtime_voice_profile_prepare_failed')
            logger.warning(
                'tts realtime voice prepare fallback user_id=%s persona_id=%s voice_id=%s provider=%s reason=%s',
                str((persona_voice or {}).get('user_id') or ''),
                str((persona_voice or {}).get('persona_id') or ''),
                str((voice_profile or persona_voice or {}).get('voice_id') or '')[:64],
                requested_provider[:32],
                fallback_reason[:200],
            )
            yield {
                'type': 'tts_error',
                'error': fallback_reason,
                'voice_profile_id_used': str(realtime_prepared.get('voice_profile_id') or ''),
                'voice_profile_prepare_ms': realtime_prepared.get('prepare_ms'),
                'voice_profile_cache_hit': bool(realtime_prepared.get('cache_hit')),
                'voice_clone_mode': 'realtime_prepare_failed',
                'voice_fallback': False,
                'voice_fallback_reason': fallback_reason,
            }
            return
        else:
            request_body.update({
                'voice_id': str(realtime_prepared.get('voice') or ''),
                'voice_provider': 'qwen3_tts_vc_realtime',
                'voice_config': {
                    'voice_profile_id': str(realtime_prepared.get('voice_profile_id') or ''),
                    'target_model': str(realtime_prepared.get('target_model') or DASHSCOPE_TTS_VC_REALTIME_MODEL),
                },
            })
    elif persona_voice:
        request_body.update({
            'voice_id': requested_voice_id,
            'voice_provider': requested_provider,
            'voice_config': dict(persona_voice.get('voice_config') or {}),
        })
    resp = requests.post(
        f'{SPEECH_SERVICE_URL}/tts/synthesize_stream',
        json=request_body,
        stream=True,
        timeout=(10, timeout),
    )
    if resp.status_code != 200:
        detail = ''
        try:
            detail = str(resp.json().get('detail') or resp.json().get('error') or '')
        except Exception:
            detail = resp.text[:500]
        if persona_voice and not realtime_prepared:
            logger.warning(
                'tts persona stream fail_closed user_id=%s persona_id=%s voice_id=%s provider=%s reason=%s',
                str((persona_voice or {}).get('user_id') or ''),
                str((persona_voice or {}).get('persona_id') or ''),
                requested_voice_id[:64],
                requested_provider[:32],
                (detail or f'http_{resp.status_code}')[:200],
            )
            yield {'type': 'tts_error', 'error': detail or f'http_{resp.status_code}', 'voice_fallback': False, 'voice_fallback_reason': detail or f'http_{resp.status_code}'}
            return
        else:
            yield {
                'type': 'tts_error',
                'error': detail or f'http_{resp.status_code}',
                'voice_profile_id_used': str(realtime_prepared.get('voice_profile_id') or ''),
                'voice_profile_prepare_ms': realtime_prepared.get('prepare_ms'),
                'voice_profile_cache_hit': bool(realtime_prepared.get('cache_hit')),
                'voice_clone_mode': 'realtime_voice_id' if realtime_prepared else 'none',
            }
            return
    for line in resp.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            event = json.loads(str(line))
        except Exception as exc:
            yield {'type': 'tts_error', 'error': f'invalid_tts_stream_event: {exc}'}
            return
        if isinstance(event, dict):
            if realtime_prepared:
                event.setdefault('voice_id_requested', str((voice_profile or persona_voice or {}).get('voice_id') or ''))
                event.setdefault('voice_provider_requested', str((persona_voice or {}).get('voice_provider') or ('voice_clone' if voice_profile else requested_provider)))
                event.setdefault('voice_provider_used', 'default' if fallback_to_default else 'qwen3_tts_vc_realtime')
                event.setdefault('voice_profile_id_used', str(realtime_prepared.get('voice_profile_id') or ''))
                event.setdefault('voice_profile_prepare_ms', realtime_prepared.get('prepare_ms'))
                event.setdefault('voice_profile_cache_hit', bool(realtime_prepared.get('cache_hit')))
                event.setdefault('voice_clone_mode', 'realtime_prepare_failed' if fallback_to_default else 'realtime_voice_id')
                event.setdefault('voice_fallback', fallback_to_default)
                event.setdefault('voice_fallback_reason', fallback_reason)
                event.setdefault('true_model_streaming', not fallback_to_default)
            elif persona_voice:
                event.setdefault('voice_id_requested', requested_voice_id)
                event.setdefault('voice_provider_requested', requested_provider)
                event.setdefault('voice_provider_used', 'default' if fallback_to_default else requested_provider)
                event.setdefault('voice_fallback', fallback_to_default)
                event.setdefault('voice_fallback_reason', fallback_reason)
            yield event


def _ensure_voice_profile_prepared(voice_profile: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    if not ENABLE_VOICE_PROFILE_CACHE:
        return {'ok': False, 'cache_hit': False, 'error': 'voice_profile_cache_disabled'}
    voice_id = str(voice_profile.get('voice_id') or '').strip()
    if not voice_id:
        return {'ok': False, 'cache_hit': False, 'error': 'missing_voice_id'}
    with _VOICE_PROFILE_PREPARED_LOCK:
        cached = _VOICE_PROFILE_PREPARED.get(voice_id)
        if cached:
            return {**cached, 'cache_hit': True}

    ref_path = Path(str(voice_profile.get('reference_audio_path') or ''))
    if not ref_path.exists():
        return {'ok': False, 'cache_hit': False, 'error': f'voice_reference_missing: {ref_path}'}
    ref_text = str(voice_profile.get('ref_text') or '').strip()
    t0 = time.perf_counter()
    try:
        with ref_path.open('rb') as f:
            resp = requests.post(
                f'{SPEECH_SERVICE_URL}/tts/voice_profile/prepare',
                files={'file': (voice_profile.get('filename') or ref_path.name, f, voice_profile.get('content_type') or 'application/octet-stream')},
                data={
                    'voice_profile_id': voice_id,
                    'ref_text': ref_text,
                    'language': os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese'),
                    'x_vector_only_mode': 'true' if not ref_text else 'false',
                },
                timeout=timeout,
            )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code != 200 or not data.get('ok'):
            return {'ok': False, 'cache_hit': False, 'error': data.get('error') or f'http_{resp.status_code}'}
        prepared = {
            'ok': True,
            'voice_profile_id': str(data.get('voice_profile_id') or voice_id),
            'prepare_ms': round((time.perf_counter() - t0) * 1000, 2),
            'speech_prepare_ms': data.get('prepare_ms'),
        }
        with _VOICE_PROFILE_PREPARED_LOCK:
            if voice_id not in _VOICE_PROFILE_PREPARED:
                _VOICE_PROFILE_PREPARED_ORDER.append(voice_id)
            _VOICE_PROFILE_PREPARED[voice_id] = prepared
            while len(_VOICE_PROFILE_PREPARED_ORDER) > VOICE_PROFILE_CACHE_MAX_ITEMS:
                old = _VOICE_PROFILE_PREPARED_ORDER.pop(0)
                _VOICE_PROFILE_PREPARED.pop(old, None)
        return {**prepared, 'cache_hit': False}
    except Exception as exc:
        return {'ok': False, 'cache_hit': False, 'error': str(exc), 'prepare_ms': round((time.perf_counter() - t0) * 1000, 2)}


def _profile_realtime_voice_id(profile: Mapping[str, Any]) -> str:
    voice = str(profile.get('realtime_voice') or '').strip()
    target_model = str(profile.get('realtime_target_model') or '').strip()
    if voice and target_model == DASHSCOPE_TTS_VC_REALTIME_MODEL:
        return voice
    return ''


def _persist_session_realtime_voice_profile(voice_profile: Dict[str, Any], prepared: Mapping[str, Any]) -> None:
    voice_id = str(voice_profile.get('voice_id') or '').strip()
    if not voice_id:
        return
    updates = {
        'realtime_voice_profile_id': str(prepared.get('voice_profile_id') or voice_id),
        'realtime_voice': str(prepared.get('voice') or ''),
        'realtime_target_model': str(prepared.get('target_model') or DASHSCOPE_TTS_VC_REALTIME_MODEL),
        'realtime_prepared_at': datetime.now(_app_timezone()).isoformat(),
    }
    voice_profile.update(updates)
    try:
        _sync_profile_store_compat()
        with VOICE_PROFILE_LOCK:
            existing = dict(VOICE_PROFILES.get(voice_id, {}))
            if existing:
                existing.update(updates)
                VOICE_PROFILES[voice_id] = existing
            _profile_store._persist_voice_profiles()
    except Exception as exc:
        logger.warning('tts realtime voice profile persist failed voice_id=%s err=%s', voice_id, exc)


def _persist_persona_realtime_voice_profile(persona_voice: Mapping[str, Any], prepared: Mapping[str, Any]) -> None:
    user_id = str(persona_voice.get('user_id') or '').strip()
    persona_id = str(persona_voice.get('persona_id') or '').strip()
    voice_id = str(persona_voice.get('voice_id') or '').strip()
    if not user_id or not persona_id or not voice_id:
        return
    updates = {
        'realtime_voice_profile_id': str(prepared.get('voice_profile_id') or voice_id),
        'realtime_voice': str(prepared.get('voice') or ''),
        'realtime_target_model': str(prepared.get('target_model') or DASHSCOPE_TTS_VC_REALTIME_MODEL),
        'realtime_prepared_at': datetime.now(_app_timezone()).isoformat(),
    }
    try:
        config = dict(persona_voice.get('voice_config') or {})
        config.update(updates)
        if isinstance(persona_voice, dict):
            persona_voice['voice_config'] = config
        asset = persona_asset_service.store.get_voice_asset(user_id, persona_id, voice_id)
        if asset:
            asset_config = dict(asset.get('voice_config') or {})
            asset_config.update(updates)
            persona_asset_service.store.update_voice_asset(
                user_id,
                persona_id,
                voice_id,
                {'voice_config': asset_config},
            )
        persona_service.bind_persona_voice(
            user_id,
            persona_id,
            {
                'voice_id': voice_id,
                'voice_name': str(persona_voice.get('voice_name') or ''),
                'voice_provider': str(persona_voice.get('voice_provider') or 'qwen3_tts'),
                'voice_config': config,
            },
        )
    except Exception as exc:
        logger.warning('tts realtime persona voice persist failed user_id=%s persona_id=%s voice_id=%s err=%s', user_id, persona_id, voice_id, exc)


def _ensure_realtime_voice_profile_prepared(
    voice_profile: Optional[Dict[str, Any]],
    persona_voice: Optional[Dict[str, Any]] = None,
    *,
    timeout: int,
) -> Dict[str, Any]:
    source = voice_profile or _persona_voice_profile(persona_voice)
    if not source:
        return {'ok': False, 'error': 'missing_voice_profile'}
    existing_voice = _profile_realtime_voice_id(source)
    voice_profile_id = str(source.get('realtime_voice_profile_id') or f"{source.get('voice_id') or 'voice'}:realtime")
    if existing_voice:
        return {
            'ok': True,
            'cache_hit': True,
            'voice_profile_id': voice_profile_id,
            'voice': existing_voice,
            'target_model': DASHSCOPE_TTS_VC_REALTIME_MODEL,
            'prepare_ms': 0.0,
        }
    ref_path = Path(str(source.get('reference_audio_path') or ''))
    if not ref_path.exists():
        return {'ok': False, 'cache_hit': False, 'error': f'voice_reference_missing: {ref_path}'}
    ref_text = str(source.get('ref_text') or '').strip()
    t0 = time.perf_counter()
    try:
        with ref_path.open('rb') as f:
            resp = requests.post(
                f'{SPEECH_SERVICE_URL}/tts/voice_profile/prepare',
                files={'file': (source.get('filename') or ref_path.name, f, source.get('content_type') or 'application/octet-stream')},
                data={
                    'voice_profile_id': voice_profile_id,
                    'ref_text': ref_text,
                    'language': str(source.get('language') or os.getenv('QWEN_TTS_DEFAULT_LANGUAGE', 'Chinese')),
                    'x_vector_only_mode': 'true' if not ref_text else 'false',
                    'target_model': DASHSCOPE_TTS_VC_REALTIME_MODEL,
                },
                timeout=timeout,
            )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code != 200 or not data.get('ok') or not str(data.get('voice') or ''):
            return {'ok': False, 'cache_hit': False, 'error': data.get('error') or data.get('detail') or f'http_{resp.status_code}', 'prepare_ms': round((time.perf_counter() - t0) * 1000, 2)}
        prepared = {
            'ok': True,
            'cache_hit': bool(data.get('cache_hit')),
            'voice_profile_id': str(data.get('voice_profile_id') or voice_profile_id),
            'voice': str(data.get('voice') or ''),
            'target_model': str(data.get('target_model') or DASHSCOPE_TTS_VC_REALTIME_MODEL),
            'prepare_ms': round((time.perf_counter() - t0) * 1000, 2),
            'speech_prepare_ms': data.get('prepare_ms'),
        }
        if voice_profile:
            _persist_session_realtime_voice_profile(voice_profile, prepared)
        elif persona_voice:
            _persist_persona_realtime_voice_profile(persona_voice, prepared)
        return prepared
    except Exception as exc:
        return {'ok': False, 'cache_hit': False, 'error': str(exc), 'prepare_ms': round((time.perf_counter() - t0) * 1000, 2)}


def _audio_events_from_tts_payload(segment_id: int, text: str, payload: Dict[str, Any], voice_profile: Optional[Dict[str, Any]]) -> Iterator[Dict[str, Any]]:
    pcm_b64 = str(payload.get('pcm_b64') or '')
    if not pcm_b64:
        yield {'type': 'tts_error', 'segment_id': segment_id, 'text': text, 'error': payload.get('error') or 'missing_pcm_b64'}
        return
    try:
        pcm = base64.b64decode(pcm_b64)
    except Exception as exc:
        yield {'type': 'tts_error', 'segment_id': segment_id, 'text': text, 'error': f'invalid_pcm_b64: {exc}'}
        return
    sample_rate = int(payload.get('sample_rate') or TTS_SAMPLE_RATE)
    audio_url = str(payload.get('audio_url') or '')
    voice_id = str((voice_profile or {}).get('voice_id') or payload.get('voice_id_requested') or '')
    voice_provider = str(payload.get('voice_provider_used') or ('voice_clone' if voice_profile else 'default'))
    yield {
        'type': 'tts_segment_start',
        'segment_id': segment_id,
        'text': text,
        'voice_id': voice_id,
        'voice_provider': voice_provider,
        'voice_clone_enabled': bool(voice_profile),
        'voice_fallback': bool(payload.get('voice_fallback')),
        'voice_fallback_reason': str(payload.get('voice_fallback_reason') or ''),
    }
    yield {
        'type': 'audio_meta',
        'segment_id': segment_id,
        'text': text,
        'sample_rate': sample_rate,
        'channels': int(payload.get('channels') or 1),
        'format': payload.get('format') or 'pcm_s16le',
        'audio_url': audio_url,
        'cache_hit': bool(payload.get('cache_hit')),
        'voice_id': voice_id,
        'voice_provider': voice_provider,
        'voice_fallback': bool(payload.get('voice_fallback')),
        'voice_fallback_reason': str(payload.get('voice_fallback_reason') or ''),
    }
    for offset in range(0, len(pcm), TTS_STREAM_CHUNK_SIZE):
        chunk = pcm[offset : offset + TTS_STREAM_CHUNK_SIZE]
        chunk_index = offset // TTS_STREAM_CHUNK_SIZE
        yield {
            'type': 'audio_chunk',
            'segment_id': segment_id,
            'seq': chunk_index,
            'chunk_index': chunk_index,
            'pcm_b64': base64.b64encode(chunk).decode('ascii'),
            'byte_length': len(chunk),
            'sample_rate': sample_rate,
            'cache_hit': bool(payload.get('cache_hit')),
        }
    yield {
        'type': 'tts_segment_end',
        'segment_id': segment_id,
        'text': text,
        'audio_url': audio_url,
        'voice_id': voice_id,
        'voice_provider': voice_provider,
        'voice_fallback': bool(payload.get('voice_fallback')),
        'voice_fallback_reason': str(payload.get('voice_fallback_reason') or ''),
        'pcm_bytes': len(pcm),
        'sample_rate': sample_rate,
        'generate_ms': payload.get('generate_ms') or payload.get('clone_ms'),
        'total_ms': payload.get('total_ms'),
    }


def _tts_context_fields(tts_context: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    ctx = dict(tts_context or {})
    out: Dict[str, Any] = {}
    for key in ('session_id', 'stream_id', 'tts_request_id'):
        value = str(ctx.get(key) or '').strip()
        if value:
            out[key] = value
    try:
        turn_id = int(ctx.get('turn_id') or 0)
    except Exception:
        turn_id = 0
    if turn_id > 0:
        out['turn_id'] = turn_id
    return out


def _internal_service_url(base_url: str, url: str) -> str:
    clean = str(url or '').strip()
    if not clean:
        return ''
    if clean.startswith('http://') or clean.startswith('https://'):
        return clean
    if clean.startswith('/'):
        return f'{base_url}{clean}'
    return f'{base_url}/{clean}'


class TTSAudioEventStreamer:
    """Background pseudo-streaming TTS: text segments in, audio NDJSON events out."""

    def __init__(
        self,
        session_id: str,
        emotion: str,
        voice_profile: Optional[Dict[str, Any]],
        speak_policy: Optional[Dict[str, Any]] = None,
        persona: Optional[Dict[str, Any]] = None,
        turn_id: int = 0,
        stream_id: str = '',
        stale_check: Optional[Any] = None,
    ) -> None:
        self.session_id = session_id
        self.turn_id = int(turn_id or 0)
        self.stream_id = str(stream_id or '')
        self.stale_check = stale_check
        self.emotion = emotion or 'neutral'
        self.persona = dict(persona or {})
        self.persona_voice_requested = _normalize_persona_voice(self.persona)
        self.voice_profile = None if self.persona_voice_requested else (voice_profile if VOICE_CLONE_ENABLED else None)
        self.persona_voice = self.persona_voice_requested if self.voice_profile is None else None
        self.persona_voice_profile = _persona_voice_profile(self.persona_voice)
        self.realtime_allowed = bool(TTS_REALTIME_STREAM_ENABLED)
        self.tts_mode = 'voice_clone' if self.voice_profile else ('persona_voice' if self.persona_voice else 'preset')
        self.speak_policy = dict(speak_policy or get_tts_speak_policy('chat'))
        self.speak_max_chars = int(self.speak_policy.get('max_chars') or TTS_SPEAK_MAX_CHARS)
        self.segmenter = TextSegmentQueue(min_chars=TTS_SEGMENT_MIN_CHARS, max_chars=TTS_SEGMENT_MAX_CHARS)
        self.segment_queue: "queue.Queue[Optional[tuple[int, str]]]" = queue.Queue()
        self.event_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self.segment_meta: Dict[int, Dict[str, Any]] = {}
        self.segment_id = 0
        self.segments: List[str] = []
        self.audio_urls: List[str] = []
        self._spoken_chars = 0
        self.started_at = time.perf_counter()
        self.metrics_lock = threading.Lock()
        self.metrics: Dict[str, Any] = {
            'streaming_mode': 'sentence_pseudo_streaming',
            'true_model_streaming': self.realtime_allowed,
            'tts_enabled': TTS_ENABLED,
            'tts_realtime_stream_enabled': TTS_REALTIME_STREAM_ENABLED,
            'tts_parallel_segments': TTS_PARALLEL_SEGMENTS,
            'tts_cache_enabled': ENABLE_TTS_CACHE,
            'tts_speak_summary_only': TTS_SPEAK_SUMMARY_ONLY,
            'tts_speak_max_chars': TTS_SPEAK_MAX_CHARS,
            'tts_speak_max_chars_effective': self.speak_max_chars,
            'tts_speak_intent_policy': self.speak_policy.get('name', 'fallback'),
            'tts_speech_truncated': False,
            'tts_original_chars': 0,
            'tts_speak_chars': 0,
            'estimated_tts_speak_seconds': 0.0,
            'first_sentence_emit_ms': None,
            'text_queue_done_ms': None,
            'sentence_segment_count': 0,
            'each_sentence_chars': [],
            'sentence_split_policy': [],
            'first_segment_chars': 0,
            'avg_sentence_chars': 0.0,
            'max_sentence_chars': 0,
            'tts_first_request_ms': None,
            'tts_first_audio_ms': None,
            'tts_total_ms': 0.0,
            'tts_wall_ms': 0.0,
            'tts_segment_count': 0,
            'each_tts_segment_ms': [],
            'max_tts_segment_ms': 0.0,
            'avg_tts_segment_ms': 0.0,
            'tts_output_audio_ms': 0.0,
            'tts_output_bytes': 0,
            'tts_cache_hits': 0,
            'tts_cache_misses': 0,
            'tts_cache_hit_rate': 0.0,
            'tts_cache_items': 0,
            'tts_cache_evictions': 0,
            'tts_cache_key_debug': [],
            'quick_ack_enabled': ENABLE_TTS_QUICK_ACK,
            'quick_ack_text': '',
            'quick_ack_emotion': TTS_QUICK_ACK_EMOTION,
            'quick_ack_cache_hit': False,
            'quick_ack_realtime_enabled': TTS_QUICK_ACK_REALTIME_ENABLED,
            'quick_ack_first_audio_ms': None,
            'quick_ack_done_ms': None,
            'voice_profile_cache_enabled': ENABLE_VOICE_PROFILE_CACHE,
            'voice_profile_cache_hit': False,
            'voice_profile_prepare_ms': None,
            'voice_profile_id_used': '',
            'voice_clone_mode': 'none',
            'persona_voice_id': str((self.persona_voice_requested or {}).get('voice_id') or ''),
            'persona_voice_provider': str((self.persona_voice_requested or {}).get('voice_provider') or ''),
            'persona_voice_requested': bool(self.persona_voice_requested),
            'persona_voice_used': bool(self.persona_voice),
            'persona_voice_fallback': False,
            'tts_mode_effective': self.tts_mode,
            'audio_push_first_chunk_ms': None,
            'audio_push_done_ms': None,
            'audio_chunk_count': 0,
            'audio_total_bytes': 0,
        }
        task = create_task_record(
            user_id=session_id,
            session_id=session_id,
            task_type='tts',
            status='running',
            metadata={
                'emotion': self.emotion,
                'persona_id': str(self.persona.get('id') or self.persona.get('persona_id') or ''),
                'voice_id': str((self.voice_profile or {}).get('voice_id') or ''),
                'persona_voice_id': str((self.persona_voice_requested or {}).get('voice_id') or ''),
                'tts_mode': self.tts_mode,
                'policy': self.speak_policy.get('name', 'fallback'),
            },
        )
        self.task_id = str(task.get('task_id') or '')
        logger.info(
            'tts.voice.select user_id=%s persona_id=%s requested_persona_voice=%s effective_mode=%s effective_voice_id=%s fallback_default=%s',
            self.session_id,
            str(self.persona.get('id') or self.persona.get('persona_id') or ''),
            str((self.persona_voice_requested or {}).get('voice_id') or ''),
            self.tts_mode,
            str((self.voice_profile or {}).get('voice_id') or (self.persona_voice or {}).get('voice_id') or 'default'),
            self.tts_mode == 'preset',
        )
        self._finished = False
        self._cancelled = False
        self._thread = threading.Thread(target=self._run, name=f'tts-stream-{session_id}', daemon=True)
        self._thread.start()

    def _is_stale(self) -> bool:
        if self._cancelled:
            return True
        if self.stale_check is None:
            return False
        try:
            stale = not bool(self.stale_check())
        except Exception:
            return False
        if stale:
            self._cancelled = True
        return stale

    def _context_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {'session_id': self.session_id}
        if self.turn_id > 0:
            payload['turn_id'] = self.turn_id
        if self.stream_id:
            payload['stream_id'] = self.stream_id
        return payload

    def _stamp_event(self, evt: Dict[str, Any]) -> Dict[str, Any]:
        evt.update(self._context_payload())
        return evt

    def _tts_request_context(self, segment_id: int) -> Dict[str, Any]:
        ctx = self._context_payload()
        if self.stream_id:
            ctx['tts_request_id'] = f'{self.stream_id}:seg{segment_id}'
        return ctx

    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000, 2)

    def _set_metric_once(self, key: str, value: Any) -> None:
        with self.metrics_lock:
            if self.metrics.get(key) is None:
                self.metrics[key] = value

    def _update_metric(self, key: str, value: Any) -> None:
        with self.metrics_lock:
            self.metrics[key] = value

    def _add_metric(self, key: str, delta: float | int) -> None:
        with self.metrics_lock:
            self.metrics[key] = (self.metrics.get(key) or 0) + delta

    def _record_segment_timing(self, elapsed_ms: float, payload: Dict[str, Any]) -> None:
        with self.metrics_lock:
            cache_snapshot = _tts_cache_snapshot()
            self.metrics['tts_segment_count'] = int(self.metrics.get('tts_segment_count') or 0) + 1
            self.metrics.setdefault('each_tts_segment_ms', []).append(round(elapsed_ms, 2))
            values = list(self.metrics.get('each_tts_segment_ms') or [])
            self.metrics['max_tts_segment_ms'] = round(max(values), 2) if values else 0.0
            self.metrics['avg_tts_segment_ms'] = round(sum(values) / len(values), 2) if values else 0.0
            self.metrics['tts_total_ms'] = round(sum(values), 2)
            key_debug = str(payload.get('cache_key_debug') or '')
            if key_debug:
                self.metrics.setdefault('tts_cache_key_debug', []).append(key_debug)
            if payload.get('cache_hit'):
                self.metrics['tts_cache_hits'] = int(self.metrics.get('tts_cache_hits') or 0) + 1
            else:
                self.metrics['tts_cache_misses'] = int(self.metrics.get('tts_cache_misses') or 0) + 1
            total_cache_checks = int(self.metrics.get('tts_cache_hits') or 0) + int(self.metrics.get('tts_cache_misses') or 0)
            self.metrics['tts_cache_hit_rate'] = round((int(self.metrics.get('tts_cache_hits') or 0) / total_cache_checks), 4) if total_cache_checks else 0.0
            self.metrics['tts_cache_items'] = cache_snapshot.get('items', 0)
            self.metrics['tts_cache_evictions'] = cache_snapshot.get('evictions', 0)
            if payload.get('voice_clone_mode'):
                self.metrics['voice_clone_mode'] = payload.get('voice_clone_mode')
            if payload.get('voice_profile_id_used'):
                self.metrics['voice_profile_id_used'] = payload.get('voice_profile_id_used')
            if payload.get('voice_profile_cache_hit'):
                self.metrics['voice_profile_cache_hit'] = True
            if payload.get('voice_profile_prepare_ms') is not None:
                self.metrics['voice_profile_prepare_ms'] = payload.get('voice_profile_prepare_ms')
            if payload.get('voice_fallback'):
                self.metrics['persona_voice_fallback'] = True
            if payload.get('voice_provider_used'):
                self.metrics['tts_mode_effective'] = 'voice_clone' if self.voice_profile else ('persona_voice' if payload.get('voice_provider_used') != 'default' else 'preset')
            if payload.get('true_model_streaming'):
                self.metrics['true_model_streaming'] = True
            sample_rate = int(payload.get('sample_rate') or TTS_SAMPLE_RATE)
            pcm_bytes = int(payload.get('pcm_bytes') or 0)
            self.metrics['tts_output_bytes'] = int(self.metrics.get('tts_output_bytes') or 0) + pcm_bytes
            if sample_rate > 0 and pcm_bytes > 0:
                self.metrics['tts_output_audio_ms'] = round(
                    float(self.metrics.get('tts_output_audio_ms') or 0.0) + (pcm_bytes / 2 / sample_rate * 1000),
                    2,
                )
            meta = self.segment_meta.get(int(payload.get('_segment_id', -1)), {})
            if meta.get('quick_ack'):
                self.metrics['quick_ack_cache_hit'] = bool(payload.get('cache_hit'))
                if self.metrics.get('quick_ack_first_audio_ms') is None:
                    self.metrics['quick_ack_first_audio_ms'] = self._elapsed_ms()
                self.metrics['quick_ack_done_ms'] = self._elapsed_ms()

    def _synthesize_segment_payload(self, segment_id: int, text: str) -> Dict[str, Any]:
        meta = self.segment_meta.get(segment_id, {})
        emotion = TTS_QUICK_ACK_EMOTION if meta.get('quick_ack') else self.emotion
        t0 = time.perf_counter()
        try:
            payload = _post_tts_segment_pcm(
                text,
                emotion,
                self.voice_profile,
                self.persona_voice,
                cache_enabled=(TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True),
                tts_context=self._tts_request_context(segment_id),
            )
        except TypeError:
            # Keep older tests and monkeypatched call sites compatible.
            payload = _post_tts_segment_pcm(text, emotion, self.voice_profile)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        payload['_segment_id'] = segment_id
        payload['_elapsed_ms'] = round(elapsed_ms, 2)
        return payload

    def _emit_synthesized_segment(self, segment_id: int, text: str, payload: Dict[str, Any]) -> None:
        elapsed_ms = float(payload.get('_elapsed_ms') or 0.0)
        if not payload.get('ok'):
            self.event_queue.put(self._stamp_event({
                'type': 'tts_error',
                'segment_id': segment_id,
                'text': text,
                'error': payload.get('error') or 'tts_failed',
                'elapsed_ms': round(elapsed_ms, 2),
            }))
            return
        self._set_metric_once('tts_first_audio_ms', self._elapsed_ms())
        self._record_segment_timing(elapsed_ms, payload)
        audio_url = str(payload.get('audio_url') or '')
        if audio_url:
            self.audio_urls.append(audio_url)
        for evt in _audio_events_from_tts_payload(segment_id, text, payload, self.voice_profile):
            if self._is_stale():
                logger.info('tts stale segment stopped session=%s turn=%s stream=%s segment=%s', self.session_id, self.turn_id, self.stream_id, segment_id)
                return
            if evt.get('type') == 'audio_chunk':
                self._record_audio_chunk(int(evt.get('byte_length') or 0))
            evt['elapsed_from_tts_start_ms'] = self._elapsed_ms()
            evt.setdefault('elapsed_ms', round(elapsed_ms, 2))
            self.event_queue.put(self._stamp_event(evt))

    def _run_realtime_serial(self) -> None:
        while True:
            item = self.segment_queue.get()
            try:
                if item is None:
                    self._update_metric('audio_push_done_ms', self._elapsed_ms())
                    first_request_ms = self.metrics.get('tts_first_request_ms')
                    if first_request_ms is not None:
                        self._update_metric('tts_wall_ms', round(self._elapsed_ms() - float(first_request_ms), 2))
                    return
                segment_id, text = item
                if self._is_stale():
                    logger.info('tts stale worker stop session=%s turn=%s stream=%s segment=%s', self.session_id, self.turn_id, self.stream_id, segment_id)
                    return
                meta = self.segment_meta.get(segment_id, {})
                emotion = TTS_QUICK_ACK_EMOTION if meta.get('quick_ack') else self.emotion
                t0 = time.perf_counter()
                self._set_metric_once('tts_first_request_ms', self._elapsed_ms())
                self.event_queue.put(self._stamp_event({
                    'type': 'tts_queue_dequeue',
                    'segment_id': segment_id,
                    'text': text,
                    'elapsed_from_tts_start_ms': self._elapsed_ms(),
                    'realtime_stream': not (meta.get('quick_ack') and not TTS_QUICK_ACK_REALTIME_ENABLED),
                }))
                cache_key = _tts_cache_key(text, emotion, self.voice_profile, self.persona_voice)
                cached = _get_tts_cache(cache_key) if (ENABLE_TTS_CACHE and (TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True)) else None
                if cached is not None:
                    cached['_segment_id'] = segment_id
                    cached['_elapsed_ms'] = round((time.perf_counter() - t0) * 1000, 2)
                    cached['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
                    self._emit_synthesized_segment(segment_id, text, cached)
                    continue
                if meta.get('quick_ack') and not TTS_QUICK_ACK_REALTIME_ENABLED:
                    payload = self._synthesize_segment_payload(segment_id, text)
                    payload['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
                    self._emit_synthesized_segment(segment_id, text, payload)
                    continue
                saw_audio = False
                saw_error = ''
                pcm_bytes = 0
                audio_url = ''
                sample_rate = TTS_SAMPLE_RATE
                stream_payload: Dict[str, Any] = {}
                try:
                    stream_iter = _iter_tts_segment_stream_events(text, emotion, self.voice_profile, self.persona_voice, tts_context=self._tts_request_context(segment_id))
                except TypeError:
                    stream_iter = _iter_tts_segment_stream_events(text, emotion, self.voice_profile)
                for evt in stream_iter:
                    if self._is_stale():
                        logger.info('tts stale realtime stop session=%s turn=%s stream=%s segment=%s', self.session_id, self.turn_id, self.stream_id, segment_id)
                        return
                    event_type = str(evt.get('type') or '')
                    evt['segment_id'] = segment_id
                    evt.setdefault('text', text)
                    evt['elapsed_from_tts_start_ms'] = self._elapsed_ms()
                    if event_type == 'audio_meta':
                        sample_rate = int(evt.get('sample_rate') or sample_rate)
                    elif event_type == 'audio_chunk':
                        saw_audio = True
                        self._set_metric_once('tts_first_audio_ms', self._elapsed_ms())
                        byte_length = int(evt.get('byte_length') or 0)
                        pcm_bytes += byte_length
                        self._record_audio_chunk(byte_length)
                    elif event_type == 'tts_segment_end':
                        audio_url = str(evt.get('audio_url') or '')
                        if audio_url:
                            self.audio_urls.append(audio_url)
                    elif event_type == 'tts_error':
                        saw_error = str(evt.get('error') or 'tts_stream_failed')
                        break
                    for key in (
                        'voice_provider_used',
                        'voice_profile_id_used',
                        'voice_profile_prepare_ms',
                        'voice_profile_cache_hit',
                        'voice_clone_mode',
                        'true_model_streaming',
                    ):
                        if key in evt:
                            stream_payload[key] = evt.get(key)
                    self.event_queue.put(self._stamp_event(evt))
                elapsed_ms = (time.perf_counter() - t0) * 1000
                if saw_error and not saw_audio:
                    logger.warning('tts realtime failed; falling back session=%s segment=%s err=%s', self.session_id, segment_id, saw_error)
                    try:
                        payload = _post_tts_segment_pcm(
                            text,
                            emotion,
                            self.voice_profile,
                            self.persona_voice,
                            cache_enabled=(TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True),
                            tts_context=self._tts_request_context(segment_id),
                        )
                    except TypeError:
                        payload = _post_tts_segment_pcm(text, emotion, self.voice_profile)
                    payload['_segment_id'] = segment_id
                    payload['_elapsed_ms'] = round((time.perf_counter() - t0) * 1000, 2)
                    self._emit_synthesized_segment(segment_id, text, payload)
                    continue
                payload = {
                    'ok': bool(saw_audio),
                    'cache_hit': False,
                    'sample_rate': sample_rate,
                    'pcm_bytes': pcm_bytes,
                    'audio_url': audio_url,
                    '_segment_id': segment_id,
                    **stream_payload,
                }
                self._record_segment_timing(elapsed_ms, payload)
            except Exception as exc:
                logger.exception('tts realtime stream worker failed session=%s: %s', self.session_id, exc)
                self.event_queue.put(self._stamp_event({'type': 'tts_error', 'segment_id': item[0] if item else -1, 'error': str(exc)}))
            finally:
                self.segment_queue.task_done()

    def _record_audio_chunk(self, byte_length: int) -> None:
        with self.metrics_lock:
            if self.metrics.get('audio_push_first_chunk_ms') is None:
                self.metrics['audio_push_first_chunk_ms'] = self._elapsed_ms()
            self.metrics['audio_chunk_count'] = int(self.metrics.get('audio_chunk_count') or 0) + 1
            self.metrics['audio_total_bytes'] = int(self.metrics.get('audio_total_bytes') or 0) + int(byte_length or 0)
            self.metrics['audio_push_done_ms'] = self._elapsed_ms()
            first_request_ms = self.metrics.get('tts_first_request_ms')
            if first_request_ms is not None:
                self.metrics['tts_wall_ms'] = round(self.metrics['audio_push_done_ms'] - float(first_request_ms), 2)

    def snapshot_metrics(self) -> Dict[str, Any]:
        with self.metrics_lock:
            return json.loads(json.dumps(self.metrics, ensure_ascii=False))

    def _run(self) -> None:
        if self.realtime_allowed:
            self._run_realtime_serial()
            return

        input_done = False
        next_emit_id = 0
        pending: Dict[int, Tuple[str, concurrent.futures.Future[Dict[str, Any]]]] = {}
        max_workers = max(1, TTS_PARALLEL_SEGMENTS)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=f'tts-seg-{self.session_id}') as executor:
            while True:
                while not input_done and len(pending) < max_workers:
                    try:
                        item = self.segment_queue.get(timeout=0.05)
                    except queue.Empty:
                        break
                    try:
                        if item is None:
                            input_done = True
                            continue
                        segment_id, text = item
                        if self._is_stale():
                            logger.info('tts stale parallel stop session=%s turn=%s stream=%s segment=%s', self.session_id, self.turn_id, self.stream_id, segment_id)
                            return
                        self._set_metric_once('tts_first_request_ms', self._elapsed_ms())
                        self.event_queue.put(self._stamp_event({
                            'type': 'tts_queue_dequeue',
                            'segment_id': segment_id,
                            'text': text,
                            'elapsed_from_tts_start_ms': self._elapsed_ms(),
                            'parallel_workers': max_workers,
                        }))
                        pending[segment_id] = (text, executor.submit(self._synthesize_segment_payload, segment_id, text))
                    except Exception as exc:
                        logger.exception('tts stream submit failed session=%s: %s', self.session_id, exc)
                        self.event_queue.put(self._stamp_event({'type': 'tts_error', 'segment_id': item[0] if item else -1, 'error': str(exc)}))
                    finally:
                        self.segment_queue.task_done()

                emitted = False
                while next_emit_id in pending:
                    text, future = pending[next_emit_id]
                    if not future.done():
                        break
                    try:
                        payload = future.result()
                        if self._is_stale():
                            logger.info('tts stale parallel emit skipped session=%s turn=%s stream=%s segment=%s', self.session_id, self.turn_id, self.stream_id, next_emit_id)
                            return
                        self._emit_synthesized_segment(next_emit_id, text, payload)
                    except Exception as exc:
                        logger.exception('tts stream worker failed session=%s: %s', self.session_id, exc)
                        self.event_queue.put(self._stamp_event({'type': 'tts_error', 'segment_id': next_emit_id, 'text': text, 'error': str(exc)}))
                    finally:
                        pending.pop(next_emit_id, None)
                        next_emit_id += 1
                        emitted = True

                if input_done and not pending:
                    self._update_metric('audio_push_done_ms', self._elapsed_ms())
                    first_request_ms = self.metrics.get('tts_first_request_ms')
                    if first_request_ms is not None:
                        self._update_metric('tts_wall_ms', round(self._elapsed_ms() - float(first_request_ms), 2))
                    return
                if not emitted:
                    time.sleep(0.01)

    def _enqueue_segment(self, text: str, *, quick_ack: bool = False, split_reason: str = '') -> None:
        if self._is_stale():
            return
        clean = (text or '').strip()
        if not clean:
            return
        if TTS_SPEAK_SUMMARY_ONLY and not quick_ack:
            remaining = self.speak_max_chars - self._spoken_chars
            if remaining <= 0:
                self._update_metric('tts_speech_truncated', True)
                return
            if len(clean) > remaining:
                clean = _cut_at_natural_boundary(clean, remaining)
                self._update_metric('tts_speech_truncated', True)
            if not clean:
                return
        segment_id = self.segment_id
        self.segment_id += 1
        self.segment_meta[segment_id] = {'quick_ack': quick_ack, 'split_reason': split_reason}
        self.segments.append(clean)
        if not quick_ack:
            self._spoken_chars += len(clean)
        with self.metrics_lock:
            if not quick_ack and self.metrics.get('first_sentence_emit_ms') is None:
                self.metrics['first_sentence_emit_ms'] = self._elapsed_ms()
            if quick_ack:
                self.metrics['quick_ack_text'] = clean
            else:
                self.metrics['sentence_segment_count'] = int(self.metrics.get('sentence_segment_count') or 0) + 1
                self.metrics.setdefault('each_sentence_chars', []).append(len(clean))
                self.metrics.setdefault('sentence_split_policy', []).append(split_reason or 'unknown')
                chars = list(self.metrics.get('each_sentence_chars') or [])
                self.metrics['first_segment_chars'] = chars[0] if chars else 0
                self.metrics['avg_sentence_chars'] = round(sum(chars) / len(chars), 2) if chars else 0.0
                self.metrics['max_sentence_chars'] = max(chars) if chars else 0
        self.event_queue.put(self._stamp_event({
            'type': 'tts_segment_queued',
            'segment_id': segment_id,
            'text': clean,
            'quick_ack': quick_ack,
            'split_reason': split_reason,
            'elapsed_from_tts_start_ms': self._elapsed_ms(),
        }))
        self.segment_queue.put((segment_id, clean))

    def push_quick_ack(self, text: str) -> None:
        if not ENABLE_TTS_QUICK_ACK or not TTS_STREAM_ENABLED:
            return
        if not TTS_QUICK_ACK_USE_CACHE:
            self._update_metric('quick_ack_cache_hit', False)
        clean = (text or '').strip()[:TTS_QUICK_ACK_MAX_CHARS]
        if not clean:
            return
        self._enqueue_segment(clean, quick_ack=True, split_reason='quick_ack')

    def push_delta(self, text: str) -> None:
        if self._is_stale():
            return
        if not TTS_STREAM_ENABLED:
            return
        self.segmenter.push(text)
        while True:
            segment = self.segmenter.pop_ready()
            if segment is None:
                break
            self._enqueue_segment(segment, split_reason=self.segmenter.last_popped_reason)

    def push_final_text(self, text: str) -> None:
        if self._is_stale():
            self.segment_queue.put(None)
            return
        with self.metrics_lock:
            self.metrics['tts_original_chars'] = len(str(text or ''))
        text = _summarize_text_for_tts(text, self.speak_max_chars, self.speak_policy)
        with self.metrics_lock:
            self.metrics['tts_speak_chars'] = len(text or '')
            self.metrics['estimated_tts_speak_seconds'] = round(len(text or '') / 3.5, 2)
            self.metrics['tts_speech_truncated'] = bool(self.metrics.get('tts_speech_truncated')) or len(str(text or '')) < int(self.metrics.get('tts_original_chars') or 0)
        if TTS_STREAM_ENABLED:
            self.segmenter.push(text)
        self.finish_text()

    def mark_original_text(self, text: str) -> None:
        original_chars = len(str(text or ''))
        with self.metrics_lock:
            self.metrics['tts_original_chars'] = original_chars
            if original_chars and self._spoken_chars < original_chars:
                self.metrics['tts_speech_truncated'] = True

    def finish_text(self) -> None:
        if self._finished:
            return
        self._finished = True
        if not TTS_STREAM_ENABLED:
            self.segment_queue.put(None)
            self._update_metric('text_queue_done_ms', self._elapsed_ms())
            return
        for segment in self.segmenter.drain():
            self._enqueue_segment(segment, split_reason=self.segmenter.last_popped_reason)
        with self.metrics_lock:
            self.metrics['tts_speak_chars'] = self._spoken_chars
            self.metrics['estimated_tts_speak_seconds'] = round(self._spoken_chars / 3.5, 2)
        self._update_metric('text_queue_done_ms', self._elapsed_ms())
        self.segment_queue.put(None)

    def drain_events(self) -> Iterator[Dict[str, Any]]:
        while True:
            try:
                evt = self.event_queue.get_nowait()
            except queue.Empty:
                return
            if evt is not None:
                yield evt

    def iter_until_done(self) -> Iterator[Dict[str, Any]]:
        while self._thread.is_alive() or not self.event_queue.empty():
            if self._cancelled and self.event_queue.empty():
                return
            try:
                evt = self.event_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if evt is not None:
                yield evt
        for evt in self.drain_events():
            yield evt


def _attach_tts_state(state: Dict[str, Any], streamer: TTSAudioEventStreamer) -> None:
    spoken_segments = [
        text
        for idx, text in enumerate(streamer.segments)
        if not streamer.segment_meta.get(idx, {}).get('quick_ack')
    ]
    state['tts_text'] = ''.join(spoken_segments)
    state['tts_segments'] = spoken_segments
    state['tts_audio_urls'] = list(streamer.audio_urls)
    state['tts_audio_url'] = streamer.audio_urls[0] if streamer.audio_urls else ''
    state['voice_output'] = state.get('tts_audio_url', '') or state.get('response', '')
    state['tts_mode'] = streamer.tts_mode
    state['tts_voice_clone'] = dict(streamer.voice_profile or {})
    state['tts_persona_voice'] = dict(streamer.persona_voice or streamer.persona_voice_requested or {})
    state['tts_voice_id'] = str((streamer.voice_profile or {}).get('voice_id') or (streamer.persona_voice or {}).get('voice_id') or '')
    state['tts_voice_provider'] = 'voice_clone' if streamer.voice_profile else str((streamer.persona_voice or {}).get('voice_provider') or 'default')
    state['tts_stream_metrics'] = streamer.snapshot_metrics()
    state['tts_task_id'] = str(streamer.task_id or '')
    output_resource_id = ''
    first_audio_url = str(state.get('tts_audio_url') or '')
    if first_audio_url:
        output_resource = register_remote_resource(
            owner_user_id=streamer.session_id,
            session_id=streamer.session_id,
            resource_type='tts_audio_output',
            upstream_url=_internal_service_url(SPEECH_SERVICE_URL, first_audio_url),
            content_type='audio/wav',
            metadata={'task_id': streamer.task_id, 'audio_urls': list(streamer.audio_urls)},
        )
        output_resource_id = str(output_resource.get('resource_id') or '')
    update_task_record(
        streamer.task_id,
        status='success',
        output_resource_id=output_resource_id,
        metadata=state.get('tts_stream_metrics') or {},
    )


def _public_vision_url(url: str) -> str:
    clean = str(url or '').strip()
    if not clean:
        return ''
    if clean.startswith('http://') or clean.startswith('https://'):
        return clean
    if clean.startswith('/'):
        return clean
    return '/' + clean


def _is_flashhead_2d_mode(mode: str) -> bool:
    return str(mode or '').strip().lower() in {'flashhead_2d', 'soulx_flashhead', '2d_clone'}


def _is_realtime_2d_mode(mode: str) -> bool:
    return str(mode or '').strip().lower() in {
        'musetalk',
        'musetalk_v15',
        'realtime_2d',
    }


def _is_flashhead_frame_stream_mode() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'flashhead_frames'


def _is_flashhead_webrtc_stream_mode() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'webrtc'


def _is_flashhead_webrtc_sync_stream_mode() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'webrtc_sync'


def _is_flashhead_av_ws_stream_mode() -> bool:
    return (DIGITAL_HUMAN_STREAM_MODE or '').strip().lower() == 'ws_av_clocked'


def _normalize_flashhead_stream_mode(value: str = '', fallback: str = '') -> str:
    mode = str(value or '').strip().lower()
    if mode in {'flashhead_frames', 'webrtc', 'webrtc_sync', 'ws_av_clocked', 'segment_video'}:
        return mode
    fallback_mode = str(fallback or DIGITAL_HUMAN_STREAM_MODE or '').strip().lower()
    if fallback_mode in {'flashhead_frames', 'webrtc', 'webrtc_sync', 'ws_av_clocked', 'segment_video'}:
        return fallback_mode
    return 'flashhead_frames'


def _digital_human_ice_servers() -> List[Dict[str, Any]]:
    servers = DIGITAL_HUMAN_WEBRTC_ICE_SERVERS
    if not isinstance(servers, list):
        return []
    return [dict(item) for item in servers if isinstance(item, dict)]


class DigitalHumanSegmentEventStreamer:
    """Forward TTS segment outputs to the 2D digital-human realtime branch."""

    def __init__(
        self,
        session_id: str,
        turn_id: int,
        emotion: str,
        mode: str,
        face_profile: Optional[Dict[str, Any]] = None,
        persona_avatar: Optional[Dict[str, Any]] = None,
        stream_mode: str = '',
    ) -> None:
        self.session_id = str(session_id or 'default')
        self.turn_id = int(turn_id or 0)
        self.emotion = str(emotion or 'neutral')
        self.mode = str(mode or DIGITAL_HUMAN_MODE or 'flashhead_2d')
        self.stream_mode = _normalize_flashhead_stream_mode(stream_mode, DIGITAL_HUMAN_STREAM_MODE)
        self.face_profile = dict(face_profile or {})
        self.persona_avatar_requested = dict(persona_avatar or {})
        self.persona_avatar = dict(persona_avatar or {})
        self.avatar_fallback = False
        self.avatar_fallback_reason = ''
        self.enabled = bool(
            DIGITAL_HUMAN_CLIENT_ENABLED
            and DIGITAL_HUMAN_2D_ENABLED
            and DIGITAL_HUMAN_2D_SEGMENT_MODE
            and (_is_flashhead_2d_mode(self.mode) or _is_realtime_2d_mode(self.mode))
        )
        self.segment_queue: 'queue.Queue[Optional[Dict[str, Any]]]' = queue.Queue()
        self.event_queue: 'queue.Queue[Dict[str, Any]]' = queue.Queue()
        self.segment_count = 0
        self.success_count = 0
        self.error_count = 0
        self.submitted_segment_ids: set[int] = set()
        self.emitted_segment_ids: set[int] = set()
        self.pcm_stream_enabled = bool(DIGITAL_HUMAN_FLASHHEAD_PCM_STREAM and _is_flashhead_2d_mode(self.mode))
        self.pcm_sample_rate = TTS_SAMPLE_RATE
        self._pcm_buffer = bytearray()
        self._pcm_text_parts: List[str] = []
        self._pcm_seen_segment_ids: set[int] = set()
        self.started_at = time.perf_counter()
        self.metrics: Dict[str, Any] = {
            'pcm_stream_enabled': self.pcm_stream_enabled,
            'first_pcm_flush_ms': None,
            'first_video_segment_ms': None,
            'pcm_micro_chunk_count': 0,
            'avg_flashhead_chunk_ms': 0.0,
            'flashhead_chunk_ms': [],
        }
        self.flashhead_session_id = f'{self.session_id}_turn{self.turn_id:04d}_{uuid4().hex[:8]}'
        self.flashhead_session_started = False
        self.flashhead_session_error = ''
        self._finished_input = False
        self._thread: Optional[threading.Thread] = None
        logger.info(
            'digital_human.avatar.select user_id=%s persona_id=%s requested_avatar_id=%s requested_provider=%s mode=%s custom_face=%s',
            self.session_id,
            str((self.persona_avatar_requested or {}).get('persona_id') or ''),
            str((self.persona_avatar_requested or {}).get('avatar_id') or '')[:64],
            str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default')[:32],
            self.mode,
            bool(self.face_profile.get('reference_image_path')),
        )
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run,
                name=f'dh-segments-{self.session_id}-{self.turn_id}',
                daemon=True,
            )
            self._thread.start()

    def _is_frame_stream_mode(self) -> bool:
        return self.stream_mode == 'flashhead_frames'

    def _is_webrtc_stream_mode(self) -> bool:
        return self.stream_mode == 'webrtc'

    def _is_webrtc_sync_stream_mode(self) -> bool:
        return self.stream_mode == 'webrtc_sync'

    def _is_av_ws_stream_mode(self) -> bool:
        return self.stream_mode == 'ws_av_clocked'

    def _is_segment_video_mode(self) -> bool:
        return self.stream_mode == 'segment_video'

    def _control_stream_mode(self) -> str:
        return self.stream_mode if self.stream_mode in {'webrtc', 'webrtc_sync', 'ws_av_clocked'} else ''

    def snapshot(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        flashhead_frame_stream = bool(_is_flashhead_2d_mode(self.mode) and self._is_frame_stream_mode())
        flashhead_webrtc = bool(_is_flashhead_2d_mode(self.mode) and self._is_webrtc_stream_mode())
        flashhead_webrtc_sync = bool(_is_flashhead_2d_mode(self.mode) and self._is_webrtc_sync_stream_mode())
        flashhead_av_ws = bool(_is_flashhead_2d_mode(self.mode) and self._is_av_ws_stream_mode())
        flashhead_segment_video = bool(_is_flashhead_2d_mode(self.mode) and self._is_segment_video_mode())
        flashhead_webrtc_any = bool(flashhead_webrtc or flashhead_webrtc_sync)
        stream_active = bool(_is_realtime_2d_mode(self.mode) or flashhead_frame_stream or flashhead_webrtc_any or flashhead_av_ws)
        return {
            'ok': True,
            'status': 'streaming' if (_is_realtime_2d_mode(self.mode) or flashhead_webrtc_any) else 'segment_streaming',
            'mode': self.mode,
            'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
            'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
            'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
            'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
            'avatar_fallback': self.avatar_fallback,
            'avatar_fallback_reason': self.avatar_fallback_reason,
            'message': (
                '2D 数字人已切换为统一 A/V WebSocket 严格同步模式。'
                if flashhead_av_ws
                else (
                '2D 数字人已切换为 FlashHead WebRTC 帧音频同步流模式。'
                if flashhead_webrtc_sync
                else (
                '2D 数字人已切换为 FlashHead WebRTC 连续音视频流模式。'
                if flashhead_webrtc
                else (
                '2D 数字人已切换为 FlashHead WebSocket 逐帧流模式。'
                if flashhead_frame_stream
                else ('2D 数字人已切换为 FlashHead 视频片段队列模式。' if flashhead_segment_video else ('2D 数字人已切换为实时流模式。' if _is_realtime_2d_mode(self.mode) else '2D 数字人已切换为按 TTS 片段生成并队列播放。'))
                )
                )
                )
            ),
            'segment_mode_active': True,
            'real_request_sent': True,
            'turn_id': self.turn_id,
            'session_id': self.session_id,
            'flashhead_session_id': self.flashhead_session_id if _is_flashhead_2d_mode(self.mode) else '',
            'stream_url': (f'/ws/av/{self.session_id}' if flashhead_av_ws else (f'/ws/avatar/{self.session_id}' if stream_active else '')),
            'av_stream_url': f'/ws/av/{self.session_id}' if flashhead_av_ws else '',
            'stream_mode': self.stream_mode if (stream_active or flashhead_segment_video) else '',
            'fallback_stream_mode': 'flashhead_frames' if flashhead_webrtc_any else '',
            'ice_servers': _digital_human_ice_servers() if flashhead_webrtc_any else [],
            'suppress_local_tts': bool(flashhead_webrtc_any or flashhead_av_ws),
            'webrtc_primary': bool(flashhead_webrtc_any),
            'frame_stream_primary': flashhead_frame_stream,
            'clock_mode': 'frame_audio_sync' if flashhead_webrtc_sync else ('audio_master' if flashhead_av_ws else ''),
            'video_url': '',
            'metrics': self._metrics_snapshot(),
        }

    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started_at) * 1000, 2)

    def _metrics_snapshot(self) -> Dict[str, Any]:
        snapshot = dict(self.metrics)
        snapshot['flashhead_chunk_ms'] = list(snapshot.get('flashhead_chunk_ms') or [])
        return snapshot

    def _record_pcm_flush(self, audio_duration_ms: float) -> None:
        if self.metrics.get('first_pcm_flush_ms') is None:
            self.metrics['first_pcm_flush_ms'] = self._elapsed_ms()
        self.metrics['pcm_micro_chunk_count'] = int(self.metrics.get('pcm_micro_chunk_count') or 0) + 1
        self.metrics['last_pcm_chunk_audio_ms'] = round(audio_duration_ms, 2)

    def _record_flashhead_elapsed(self, elapsed_ms: float) -> None:
        values = list(self.metrics.get('flashhead_chunk_ms') or [])
        values.append(round(elapsed_ms, 2))
        self.metrics['flashhead_chunk_ms'] = values
        self.metrics['avg_flashhead_chunk_ms'] = round(sum(values) / len(values), 2) if values else 0.0

    def _record_first_video_segment(self) -> None:
        if self.metrics.get('first_video_segment_ms') is None:
            self.metrics['first_video_segment_ms'] = self._elapsed_ms()

    @staticmethod
    def _pcm_wav_b64(pcm: bytes, sample_rate: int) -> str:
        out = io.BytesIO()
        with wave.open(out, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(int(sample_rate or TTS_SAMPLE_RATE))
            wav.writeframes(pcm)
        return base64.b64encode(out.getvalue()).decode('ascii')

    @staticmethod
    def _pcm_bytes_for_ms(sample_rate: int, duration_ms: int) -> int:
        raw = int(int(sample_rate or TTS_SAMPLE_RATE) * 2 * max(0, int(duration_ms)) / 1000)
        return max(2, raw - (raw % 2))

    def _pcm_buffer_duration_ms(self) -> float:
        if self.pcm_sample_rate <= 0:
            return 0.0
        return len(self._pcm_buffer) / 2 / self.pcm_sample_rate * 1000

    def _remember_pcm_text(self, text: str) -> None:
        clean = str(text or '').strip()
        if clean and (not self._pcm_text_parts or self._pcm_text_parts[-1] != clean):
            self._pcm_text_parts.append(clean)

    def _enqueue_pcm_micro_chunk(self, *, trigger_event: str, final: bool = False) -> bool:
        if not self._pcm_buffer:
            return False
        pcm = bytes(self._pcm_buffer)
        if final:
            min_bytes = self._pcm_bytes_for_ms(self.pcm_sample_rate, DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS)
            if len(pcm) < min_bytes:
                pcm += b'\x00' * (min_bytes - len(pcm))
        audio_duration_ms = len(pcm) / 2 / max(1, self.pcm_sample_rate) * 1000
        segment_index = self.segment_count
        self.segment_count += 1
        text = ''.join(self._pcm_text_parts).strip()
        self._pcm_buffer.clear()
        self._pcm_text_parts = []
        self._record_pcm_flush(audio_duration_ms)
        filename = f'flashhead_pcm_{self.turn_id:04d}_{segment_index:04d}.wav'
        item = {
            'session_id': self.session_id,
            'turn_id': self.turn_id,
            'segment_index': segment_index,
            'segment_id': segment_index,
            'text': text,
            'audio_url': '',
            'audio_b64': self._pcm_wav_b64(pcm, self.pcm_sample_rate),
            'filename': filename,
            'sample_rate': self.pcm_sample_rate,
            'audio_duration_ms': round(audio_duration_ms, 2),
            'pcm_stream': True,
            'trigger_event': trigger_event,
            'stream_mode': self._control_stream_mode(),
        }
        self.segment_queue.put(item)
        self.event_queue.put(
            {
                'type': 'digital_human_segment_queued',
                'session_id': self.session_id,
                'turn_id': self.turn_id,
                'segment_index': segment_index,
                'segment_id': segment_index,
                'text': text,
                'audio_url': '',
                'mode': self.mode,
                'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                'avatar_fallback': self.avatar_fallback,
                'avatar_fallback_reason': self.avatar_fallback_reason,
                'trigger_event': trigger_event,
                'audio_duration_ms': round(audio_duration_ms, 2),
                'pcm_stream': True,
                'stream_mode': self._control_stream_mode(),
                'fallback_stream_mode': 'flashhead_frames' if (self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode()) else '',
                'suppress_local_tts': bool(self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode() or self._is_av_ws_stream_mode()),
                'webrtc_primary': bool(self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode()),
                'av_stream_url': f'/ws/av/{self.session_id}' if self._is_av_ws_stream_mode() else '',
                'clock_mode': 'frame_audio_sync' if self._is_webrtc_sync_stream_mode() else ('audio_master' if self._is_av_ws_stream_mode() else ''),
                'metrics': self._metrics_snapshot(),
                'message': 'TTS PCM 小片段已就绪，FlashHead 正在提前生成数字人视频片段。',
            }
        )
        return True

    def _handle_flashhead_pcm_event(self, evt: Mapping[str, Any], segment_meta: Mapping[int, Dict[str, Any]]) -> bool:
        if not self.pcm_stream_enabled:
            return False
        event_type = str(evt.get('type') or '')
        if event_type not in {'audio_meta', 'audio_chunk', 'tts_segment_end'}:
            return False
        try:
            segment_id = int(evt.get('segment_id') if evt.get('segment_id') is not None else -1)
        except Exception:
            segment_id = -1
        meta = dict(segment_meta.get(segment_id, {})) if segment_id >= 0 else {}
        if meta.get('quick_ack'):
            return True

        sample_rate = int(evt.get('sample_rate') or self.pcm_sample_rate or TTS_SAMPLE_RATE)
        if sample_rate > 0:
            self.pcm_sample_rate = sample_rate
        self._remember_pcm_text(str(evt.get('text') or ''))

        if event_type == 'audio_meta':
            return not str(evt.get('audio_url') or '').strip()

        if event_type == 'audio_chunk':
            pcm_b64 = str(evt.get('pcm_b64') or '')
            if not pcm_b64:
                return True
            try:
                pcm = base64.b64decode(pcm_b64)
            except Exception as exc:
                logger.warning('digital human pcm chunk decode failed session=%s turn=%s segment=%s err=%s', self.session_id, self.turn_id, segment_id, exc)
                return True
            if not pcm:
                return True
            if len(pcm) % 2:
                pcm = pcm[:-1]
            if self._is_av_ws_stream_mode():
                try:
                    requests.post(
                        f'{VISION_SERVICE_URL}/flashhead/av/audio_chunk',
                        json={
                            'session_id': self.flashhead_session_id,
                            'stream_session_id': self.session_id,
                            'stream_mode': 'ws_av_clocked',
                            'chunk_index': int(self.segment_count or 0),
                            'audio_b64': base64.b64encode(pcm).decode('ascii'),
                            'sample_rate': self.pcm_sample_rate,
                            'turn_id': self.turn_id,
                            'text': str(evt.get('text') or ''),
                        },
                        timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                    )
                except Exception as exc:
                    logger.warning('digital human av audio mirror failed session=%s turn=%s segment=%s err=%s', self.session_id, self.turn_id, segment_id, exc)
            self._pcm_seen_segment_ids.add(segment_id)
            self._pcm_buffer.extend(pcm)
            threshold = (
                DIGITAL_HUMAN_FLASHHEAD_FIRST_CHUNK_MS
                if int(self.metrics.get('pcm_micro_chunk_count') or 0) == 0
                else DIGITAL_HUMAN_FLASHHEAD_CHUNK_MS
            )
            if self._pcm_buffer_duration_ms() >= threshold:
                self._enqueue_pcm_micro_chunk(trigger_event='audio_chunk')
            return True

        if event_type == 'tts_segment_end' and segment_id in self._pcm_seen_segment_ids:
            if self._pcm_buffer_duration_ms() >= DIGITAL_HUMAN_FLASHHEAD_MIN_FLUSH_MS:
                self._enqueue_pcm_micro_chunk(trigger_event='tts_segment_end')
            return True
        return False

    def enqueue_from_tts_event(
        self,
        evt: Mapping[str, Any],
        segment_meta: Mapping[int, Dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        event_type = str(evt.get('type') or '')
        if self._handle_flashhead_pcm_event(evt, segment_meta):
            return
        if event_type not in {'audio_meta', 'tts_segment_end'}:
            return
        try:
            segment_id = int(evt.get('segment_id') if evt.get('segment_id') is not None else -1)
        except Exception:
            segment_id = -1
        if segment_id in self.submitted_segment_ids:
            return
        meta = dict(segment_meta.get(segment_id, {})) if segment_id >= 0 else {}
        if meta.get('quick_ack'):
            return
        audio_url = str(evt.get('audio_url') or '').strip()
        if not audio_url:
            if event_type == 'audio_meta':
                logger.info(
                    'digital human waits for tts_segment_end session=%s turn=%s segment_id=%s reason=audio_url_not_ready',
                    self.session_id,
                    self.turn_id,
                    segment_id,
                )
                return
            logger.warning(
                'digital human segment skipped session=%s turn=%s segment_id=%s reason=missing_audio_url',
                self.session_id,
                self.turn_id,
                segment_id,
            )
            return
        text = str(evt.get('text') or '').strip()
        segment_index = self.segment_count
        self.segment_count += 1
        self.submitted_segment_ids.add(segment_id)
        self.segment_queue.put(
            {
                'session_id': self.session_id,
                'turn_id': self.turn_id,
                'segment_index': segment_index,
                'segment_id': segment_id,
                'text': text,
                'audio_url': audio_url,
                'sample_rate': int(evt.get('sample_rate') or 0),
                'stream_mode': self._control_stream_mode(),
            }
        )
        self.event_queue.put(
            {
                'type': 'digital_human_segment_queued',
                'session_id': self.session_id,
                'turn_id': self.turn_id,
                'segment_index': segment_index,
                'segment_id': segment_id,
                'text': text,
                'audio_url': audio_url,
                'mode': self.mode,
                'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                'avatar_fallback': self.avatar_fallback,
                'avatar_fallback_reason': self.avatar_fallback_reason,
                'trigger_event': event_type,
                'stream_mode': self._control_stream_mode(),
                'fallback_stream_mode': 'flashhead_frames' if (self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode()) else '',
                'suppress_local_tts': bool(self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode() or self._is_av_ws_stream_mode()),
                'webrtc_primary': bool(self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode()),
                'av_stream_url': f'/ws/av/{self.session_id}' if self._is_av_ws_stream_mode() else '',
                'clock_mode': 'frame_audio_sync' if self._is_webrtc_sync_stream_mode() else ('audio_master' if self._is_av_ws_stream_mode() else ''),
                'message': (
                    '音频文件已就绪，FlashHead 已和 TTS 播放并行提交。'
                    if _is_flashhead_2d_mode(self.mode)
                    else (
                        '音频文件已就绪，MuseTalk 已和 TTS 播放并行提交。'
                        if event_type == 'audio_meta'
                        else 'TTS 实时音频落盘完成，MuseTalk 已提交。'
                    )
                ),
            }
        )

    def finish(self) -> None:
        if not self.enabled or self._finished_input:
            return
        self._finished_input = True
        if self.pcm_stream_enabled:
            self._enqueue_pcm_micro_chunk(trigger_event='finish', final=True)
        self.segment_queue.put(None)

    def drain_events(self) -> Iterator[Dict[str, Any]]:
        while True:
            try:
                evt = self.event_queue.get_nowait()
            except queue.Empty:
                return
            if evt is not None:
                yield evt

    def iter_until_done(self) -> Iterator[Dict[str, Any]]:
        if not self.enabled:
            return
        while (self._thread and self._thread.is_alive()) or not self.event_queue.empty():
            try:
                evt = self.event_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if evt is not None:
                yield evt
        for evt in self.drain_events():
            yield evt

    def should_fallback_full_video(self) -> bool:
        return bool(
            self.enabled
            and DIGITAL_HUMAN_2D_FALLBACK_FULL_VIDEO
            and self.segment_count > 0
            and self.success_count == 0
        )

    def _segment_payload(self, item: Mapping[str, Any]) -> Dict[str, Any]:
        avatar_image_path = _persona_avatar_source_image_path(self.persona_avatar)
        payload = {
            'text': str(item.get('text') or ''),
            'emotion': self.emotion,
            'user_id': self.session_id,
            'mode': self.mode,
            'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
            'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or ''),
            'avatar_config': dict((self.persona_avatar or {}).get('avatar_config') or {}),
            'audio_url': str(item.get('audio_url') or ''),
            'audio_urls': [str(item.get('audio_url') or '')],
            'session_id': self.session_id,
            'turn_id': self.turn_id,
            'segment_index': int(item.get('segment_index') or 0),
        }
        if self.face_profile.get('reference_image_path'):
            payload['image_path'] = str(self.face_profile.get('reference_image_path') or '')
        elif avatar_image_path:
            payload['image_path'] = avatar_image_path
        return payload

    def _ensure_flashhead_session(self) -> None:
        if self.flashhead_session_started:
            return
        avatar_image_path = _persona_avatar_source_image_path(self.persona_avatar)
        payload = {
            'session_id': self.flashhead_session_id,
            'stream_session_id': self.session_id,
            'stream_mode': self._control_stream_mode(),
            'turn_id': self.turn_id,
            'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
            'image_path': str(self.face_profile.get('reference_image_path') or avatar_image_path or ''),
            'model_type': '',
        }
        resp = requests.post(
            f'{VISION_SERVICE_URL}/flashhead/session/start',
            json=payload,
            timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
        )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        if resp.status_code >= 400 or not bool(data.get('ok', str(data.get('status') or '') == 'success')):
            raise RuntimeError(str(data.get('message') or data.get('status') or f'http_{resp.status_code}'))
        self.flashhead_session_started = True

    def _request_segment(self, item: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._segment_payload(item)
        segment_index = int(item.get('segment_index') or 0)
        audio_url = str(item.get('audio_url') or '')
        endpoint = '/avatar/speak' if _is_realtime_2d_mode(self.mode) else '/vision/clone2d'
        try:
            if _is_flashhead_2d_mode(self.mode):
                self._ensure_flashhead_session()
                flashhead_webrtc = self._is_webrtc_stream_mode()
                flashhead_webrtc_sync = self._is_webrtc_sync_stream_mode()
                flashhead_webrtc_any = bool(flashhead_webrtc or flashhead_webrtc_sync)
                flashhead_av_ws = self._is_av_ws_stream_mode()
                payload = {
                    'session_id': self.flashhead_session_id,
                    'stream_session_id': self.session_id,
                    'chunk_index': segment_index,
                    'audio_url': audio_url,
                    'audio_b64': str(item.get('audio_b64') or ''),
                    'filename': str(item.get('filename') or ''),
                    'text': str(item.get('text') or ''),
                    'turn_id': self.turn_id,
                    'sample_rate': int(item.get('sample_rate') or 0),
                    'stream_mode': 'webrtc_sync' if flashhead_webrtc_sync else ('webrtc' if flashhead_webrtc else ('ws_av_clocked' if flashhead_av_ws else '')),
                }
                t0 = time.perf_counter()
                endpoint_path = (
                    '/flashhead/webrtc-sync/audio'
                    if flashhead_webrtc_sync
                    else ('/flashhead/webrtc/audio' if flashhead_webrtc else '/flashhead/session/push_audio_chunk')
                )
                try:
                    resp = requests.post(
                        f'{VISION_SERVICE_URL}{endpoint_path}',
                        json=payload,
                        timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                    )
                except Exception:
                    if not flashhead_webrtc_any:
                        raise
                    payload['stream_mode'] = 'flashhead_frames'
                    resp = requests.post(
                        f'{VISION_SERVICE_URL}/flashhead/session/push_audio_chunk',
                        json=payload,
                        timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                    )
                self._record_flashhead_elapsed((time.perf_counter() - t0) * 1000)
                data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
                video_url = _public_vision_url(str(data.get('video_chunk_url') or data.get('video_url') or ''))
                details = data.get('details') if isinstance(data.get('details'), dict) else {}
                mse_chunk_url = _public_vision_url(str(data.get('mse_chunk_url') or details.get('mse_chunk_url') or ''))
                mse_mime = str(data.get('mse_mime') or details.get('mse_mime') or '')
                status = str(data.get('status') or f'http_{resp.status_code}')
                flashhead_frame_stream = self._is_frame_stream_mode()
                if (
                    flashhead_webrtc_any
                    and resp.status_code < 400
                    and status in {'streaming', 'success'}
                    and not video_url
                ):
                    self.success_count += 1
                    self._record_first_video_segment()
                    return {
                        'type': 'digital_human_stream',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'stream_url': f'/ws/avatar/{self.session_id}',
                        'stream_mode': 'webrtc_sync' if flashhead_webrtc_sync else 'webrtc',
                        'fallback_stream_mode': 'flashhead_frames',
                        'ice_servers': _digital_human_ice_servers(),
                        'suppress_local_tts': True,
                        'webrtc_primary': True,
                        'frame_stream_primary': False,
                        'clock_mode': 'frame_audio_sync' if flashhead_webrtc_sync else '',
                        'mp4_fallback': False,
                        'mode': data.get('mode') or self.mode,
                        'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                        'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                        'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                        'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                        'avatar_fallback': self.avatar_fallback,
                        'avatar_fallback_reason': self.avatar_fallback_reason,
                        'message': data.get('message') or ('FlashHead WebRTC 同步音视频流已接收音频片段。' if flashhead_webrtc_sync else 'FlashHead WebRTC 音视频流已接收音频片段。'),
                        'details': data.get('details') or {},
                        'audio_duration_ms': item.get('audio_duration_ms'),
                        'pcm_stream': bool(item.get('pcm_stream')),
                        'metrics': self._metrics_snapshot(),
                        'video_includes_audio': True,
                        'is_final': False,
                    }
                if (
                    flashhead_av_ws
                    and resp.status_code < 400
                    and status in {'streaming', 'success'}
                ):
                    self.success_count += 1
                    self._record_first_video_segment()
                    return {
                        'type': 'digital_human_stream',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'stream_url': f'/ws/av/{self.session_id}',
                        'av_stream_url': f'/ws/av/{self.session_id}',
                        'stream_mode': 'ws_av_clocked',
                        'clock_mode': 'audio_master',
                        'suppress_local_tts': True,
                        'frame_stream_primary': False,
                        'mp4_fallback': bool(video_url),
                        'fallback_video_url': video_url,
                        'fallback_mse_chunk_url': mse_chunk_url,
                        'fallback_mse_mime': mse_mime,
                        'mode': data.get('mode') or self.mode,
                        'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                        'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                        'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                        'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                        'avatar_fallback': self.avatar_fallback,
                        'avatar_fallback_reason': self.avatar_fallback_reason,
                        'message': data.get('message') or 'FlashHead 统一 A/V WebSocket 已接收音频片段。',
                        'details': data.get('details') or {},
                        'audio_duration_ms': item.get('audio_duration_ms'),
                        'pcm_stream': bool(item.get('pcm_stream')),
                        'metrics': self._metrics_snapshot(),
                        'video_includes_audio': False,
                        'is_final': False,
                    }
                if (
                    flashhead_frame_stream
                    and resp.status_code < 400
                    and status in {'streaming', 'success'}
                ):
                    self.success_count += 1
                    self._record_first_video_segment()
                    return {
                        'type': 'digital_human_stream',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'stream_url': f'/ws/avatar/{self.session_id}',
                        'stream_mode': 'flashhead_frames',
                        'frame_stream_primary': True,
                        'mp4_fallback': bool(video_url),
                        'fallback_video_url': video_url,
                        'fallback_mse_chunk_url': mse_chunk_url,
                        'fallback_mse_mime': mse_mime,
                        'mode': data.get('mode') or self.mode,
                        'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                        'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                        'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                        'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                        'avatar_fallback': self.avatar_fallback,
                        'avatar_fallback_reason': self.avatar_fallback_reason,
                        'message': data.get('message') or 'FlashHead WebSocket 帧流已接收音频片段。',
                        'details': data.get('details') or {},
                        'audio_duration_ms': item.get('audio_duration_ms'),
                        'pcm_stream': bool(item.get('pcm_stream')),
                        'metrics': self._metrics_snapshot(),
                        'video_includes_audio': False,
                        'is_final': False,
                    }
                if resp.status_code < 400 and str(data.get('status') or '') == 'success' and video_url:
                    self.success_count += 1
                    self.emitted_segment_ids.add(segment_index)
                    self._record_first_video_segment()
                    return {
                        'type': 'digital_human_segment',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'video_url': video_url,
                        'mse_chunk_url': mse_chunk_url,
                        'mse_mime': mse_mime,
                        'mode': data.get('mode') or self.mode,
                        'stream_mode': '',
                        'frame_stream_primary': False,
                        'mp4_fallback': False,
                        'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                        'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                        'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                        'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                        'avatar_fallback': self.avatar_fallback,
                        'avatar_fallback_reason': self.avatar_fallback_reason,
                        'message': data.get('message') or 'FlashHead 视频片段已生成。',
                        'details': data.get('details') or {},
                        'audio_duration_ms': item.get('audio_duration_ms'),
                        'pcm_stream': bool(item.get('pcm_stream')),
                        'metrics': self._metrics_snapshot(),
                        'video_includes_audio': True,
                        'is_final': False,
                    }
                if resp.status_code < 400 and status == 'pending':
                    return {
                        'type': 'digital_human_segment_pending',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'mode': data.get('mode') or self.mode,
                        'message': data.get('message') or 'FlashHead 音频片段已缓存，等待 finish flush。',
                        'details': data.get('details') or {},
                        'audio_duration_ms': item.get('audio_duration_ms'),
                        'pcm_stream': bool(item.get('pcm_stream')),
                        'metrics': self._metrics_snapshot(),
                        'video_includes_audio': False,
                        'is_final': False,
                    }
                raise RuntimeError(str(data.get('message') or status or 'flashhead_chunk_failed'))

            resp = requests.post(
                f'{VISION_SERVICE_URL}{endpoint}',
                json=payload,
                timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
            )
            data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
            video_url = _public_vision_url(str(data.get('video_url') or ''))
            stream_url = _public_vision_url(str(data.get('stream_url') or ''))
            stream_mode = str(data.get('stream_mode') or '').strip().lower()
            if (
                resp.status_code < 400
                and _is_realtime_2d_mode(self.mode)
                and str(data.get('status') or '') in {'streaming', 'queued', 'success'}
                and stream_url
            ):
                self.success_count += 1
                return {
                    'type': 'digital_human_stream',
                    'session_id': self.session_id,
                    'turn_id': self.turn_id,
                    'segment_index': segment_index,
                    'text': str(item.get('text') or ''),
                    'audio_url': audio_url,
                    'stream_url': stream_url,
                    'stream_mode': stream_mode or 'websocket',
                    'task_id': data.get('task_id') or '',
                    'poll_url': data.get('poll_url') or '',
                    'mode': data.get('mode') or self.mode,
                    'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                    'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                    'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                    'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                    'avatar_fallback': self.avatar_fallback,
                    'avatar_fallback_reason': self.avatar_fallback_reason,
                    'message': data.get('message') or '实时数字人流已接收音频片段。',
                    'details': data.get('details') or {},
                    'video_includes_audio': False,
                    'is_final': False,
                }
            if resp.status_code < 400 and str(data.get('status') or '') == 'success' and video_url:
                self.success_count += 1
                self.emitted_segment_ids.add(segment_index)
                return {
                    'type': 'digital_human_segment',
                    'session_id': self.session_id,
                    'turn_id': self.turn_id,
                    'segment_index': segment_index,
                    'text': str(item.get('text') or ''),
                    'audio_url': audio_url,
                    'video_url': video_url,
                    'mode': data.get('mode') or self.mode,
                    'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                    'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                    'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                    'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                    'avatar_fallback': self.avatar_fallback,
                    'avatar_fallback_reason': self.avatar_fallback_reason,
                    'message': data.get('message') or '2D 数字人视频片段已生成。',
                    'details': data.get('details') or {},
                    'video_includes_audio': True,
                    'is_final': False,
                }
            status = str(data.get('status') or f'http_{resp.status_code}')
            message = str(data.get('message') or status or 'digital_human_segment_failed')
            raise RuntimeError(message)
        except Exception as exc:
            if self.persona_avatar and not self.avatar_fallback:
                self.avatar_fallback = True
                self.avatar_fallback_reason = str(exc)
                logger.warning(
                    'digital human avatar fallback session=%s turn=%s segment=%s persona_id=%s avatar_id=%s provider=%s err=%s',
                    self.session_id,
                    self.turn_id,
                    segment_index,
                    str((self.persona_avatar_requested or {}).get('persona_id') or ''),
                    str((self.persona_avatar_requested or {}).get('avatar_id') or '')[:64],
                    str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default')[:32],
                    self.avatar_fallback_reason,
                )
                self.persona_avatar = {}
                return self._request_segment(item)
            self.error_count += 1
            logger.warning(
                'digital human segment failed session=%s turn=%s segment=%s audio=%s err=%s',
                self.session_id,
                self.turn_id,
                segment_index,
                audio_url,
                exc,
            )
            return {
                'type': 'digital_human_segment_error',
                'session_id': self.session_id,
                'turn_id': self.turn_id,
                'segment_index': segment_index,
                'text': str(item.get('text') or ''),
                'audio_url': audio_url,
                'error': str(exc),
                'mode': self.mode,
                'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                'avatar_fallback': self.avatar_fallback,
                'avatar_fallback_reason': self.avatar_fallback_reason,
                'pcm_stream': bool(item.get('pcm_stream')),
                'metrics': self._metrics_snapshot(),
            }

    def _finish_segment_events(self, finish_details: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if not (_is_flashhead_2d_mode(self.mode) and self._is_segment_video_mode()):
            return []
        chunks = finish_details.get('chunks') if isinstance(finish_details, Mapping) else []
        if not isinstance(chunks, list):
            return []
        events: List[Dict[str, Any]] = []
        for chunk in chunks:
            if not isinstance(chunk, Mapping):
                continue
            segment_index = int(chunk.get('segment_index') or chunk.get('chunk_index') or 0)
            if segment_index in self.emitted_segment_ids:
                continue
            video_url = _public_vision_url(str(chunk.get('video_chunk_url') or chunk.get('video_url') or ''))
            if not video_url:
                continue
            mse_chunk_url = _public_vision_url(str(chunk.get('mse_chunk_url') or ''))
            mse_mime = str(chunk.get('mse_mime') or '')
            self.success_count += 1
            self.emitted_segment_ids.add(segment_index)
            self._record_first_video_segment()
            events.append(
                {
                    'type': 'digital_human_segment',
                    'session_id': self.session_id,
                    'flashhead_session_id': self.flashhead_session_id,
                    'turn_id': self.turn_id,
                    'segment_index': segment_index,
                    'text': str(chunk.get('text') or ''),
                    'audio_url': '',
                    'video_url': video_url,
                    'mse_chunk_url': mse_chunk_url,
                    'mse_mime': mse_mime,
                    'mode': chunk.get('mode') or self.mode,
                    'stream_mode': '',
                    'frame_stream_primary': False,
                    'mp4_fallback': False,
                    'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                    'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                    'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                    'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                    'avatar_fallback': self.avatar_fallback,
                    'avatar_fallback_reason': self.avatar_fallback_reason,
                    'message': 'FlashHead finish flush 视频片段已生成。',
                    'details': dict(chunk),
                    'video_includes_audio': True,
                    'is_final': False,
                    'metrics': self._metrics_snapshot(),
                }
            )
        return events

    def _run(self) -> None:
        input_done = False
        pending: Dict[int, concurrent.futures.Future[Dict[str, Any]]] = {}
        max_workers = 1 if _is_flashhead_2d_mode(self.mode) else max(1, DIGITAL_HUMAN_2D_MAX_CONCURRENT_SEGMENTS)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix=f'dh-seg-{self.session_id}-{self.turn_id}',
        ) as executor:
            while True:
                while not input_done and len(pending) < max_workers:
                    try:
                        item = self.segment_queue.get(timeout=0.05)
                    except queue.Empty:
                        break
                    try:
                        if item is None:
                            input_done = True
                            continue
                        segment_index = int(item.get('segment_index') or 0)
                        pending[segment_index] = executor.submit(self._request_segment, item)
                    finally:
                        self.segment_queue.task_done()

                finished: List[int] = []
                for segment_index, future in list(pending.items()):
                    if not future.done():
                        continue
                    try:
                        self.event_queue.put(future.result())
                    except Exception as exc:
                        self.error_count += 1
                        self.event_queue.put(
                            {
                                'type': 'digital_human_segment_error',
                                'session_id': self.session_id,
                                'turn_id': self.turn_id,
                                'segment_index': segment_index,
                                'error': str(exc),
                                'mode': self.mode,
                                'metrics': self._metrics_snapshot(),
                            }
                        )
                    finished.append(segment_index)
                for segment_index in finished:
                    pending.pop(segment_index, None)

                if input_done and not pending:
                    finish_details: Dict[str, Any] = {}
                    if _is_flashhead_2d_mode(self.mode) and self.flashhead_session_started:
                        try:
                            resp = requests.post(
                                f'{VISION_SERVICE_URL}/flashhead/session/finish',
                                json={
                                    'session_id': self.flashhead_session_id,
                                    'merge': not (self._is_webrtc_stream_mode() or self._is_webrtc_sync_stream_mode()),
                                    'cleanup': False,
                                },
                                timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                            )
                            finish_details = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
                        except Exception as exc:
                            finish_details = {'ok': False, 'status': 'error', 'message': str(exc)}
                    for finish_event in self._finish_segment_events(finish_details):
                        self.event_queue.put(finish_event)
                    final_video_url = _public_vision_url(str(finish_details.get('final_video_url') or ''))
                    self.event_queue.put(
                        {
                            'type': 'digital_human_segment_done',
                            'session_id': self.session_id,
                            'flashhead_session_id': self.flashhead_session_id if _is_flashhead_2d_mode(self.mode) else '',
                            'turn_id': self.turn_id,
                            'total_segments': self.segment_count,
                            'success_segments': self.success_count,
                            'failed_segments': self.error_count,
                            'mode': self.mode,
                            'avatar_id_requested': str((self.persona_avatar_requested or {}).get('avatar_id') or ''),
                            'avatar_provider_requested': str((self.persona_avatar_requested or {}).get('avatar_provider') or 'default'),
                            'avatar_id': str((self.persona_avatar or {}).get('avatar_id') or ''),
                            'avatar_provider': str((self.persona_avatar or {}).get('avatar_provider') or 'default'),
                            'avatar_fallback': self.avatar_fallback,
                            'avatar_fallback_reason': self.avatar_fallback_reason,
                            'finish': finish_details,
                            'final_video_url': final_video_url,
                            'merged': bool(final_video_url or finish_details.get('merged')),
                            'metrics': self._metrics_snapshot(),
                        }
                    )
                    return
                if not finished:
                    time.sleep(0.01)


def _generate_digital_human(state: Dict[str, Any]) -> Dict[str, Any]:
    """Call vision_service for talking-image digital-human video."""
    audio_urls = [str(url) for url in (state.get('tts_audio_urls') or []) if str(url or '').strip()]
    audio_url = str(state.get('tts_audio_url') or (audio_urls[0] if audio_urls else '') or '')
    session_id = str(state.get('session_id') or 'default')
    persona_avatar = _normalize_persona_avatar(state.get('persona'))
    persona_avatar_image_path = _persona_avatar_source_image_path(persona_avatar)
    requested_avatar_id = str((persona_avatar or {}).get('avatar_id') or '')
    requested_avatar_provider = str((persona_avatar or {}).get('avatar_provider') or 'default')
    mode, provider_fallback, provider_fallback_reason = _avatar_mode_from_binding(persona_avatar)
    effective_avatar = {} if provider_fallback_reason.startswith('unsupported_avatar_provider:') else dict(persona_avatar or {})
    face_profile = {} if effective_avatar else (get_active_digital_human_face(session_id) or {})
    payload = {
        'text': str(state.get('response') or state.get('tts_text') or ''),
        'emotion': str(state.get('emotion') or 'neutral'),
        'user_id': session_id,
        'mode': mode,
        'audio_url': audio_url,
        'audio_urls': audio_urls,
        'session_id': session_id,
        'turn_id': int(state.get('turn_id') or 0),
    }
    if effective_avatar:
        payload['avatar_id'] = str(effective_avatar.get('avatar_id') or '')
        payload['avatar_provider'] = str(effective_avatar.get('avatar_provider') or '')
        payload['avatar_config'] = dict(effective_avatar.get('avatar_config') or {})
    if face_profile and face_profile.get('reference_image_path'):
        payload['image_path'] = str(face_profile.get('reference_image_path') or '')
    elif persona_avatar_image_path:
        payload['image_path'] = persona_avatar_image_path
    logger.info(
        'digital_human.avatar.select user_id=%s persona_id=%s requested_avatar_id=%s requested_provider=%s effective_mode=%s custom_face=%s',
        session_id,
        str((persona_avatar or {}).get('persona_id') or ''),
        requested_avatar_id[:64],
        requested_avatar_provider[:32],
        mode,
        bool(face_profile and face_profile.get('reference_image_path')),
    )
    if not DIGITAL_HUMAN_CLIENT_ENABLED:
        return {
            'ok': True,
            'status': 'browser_fallback',
            'mode': mode,
            'message': '后端数字人视频生成未启用；请启用 DIGITAL_HUMAN_CLIENT_ENABLED 和 vision_service 后驱动真人照片。',
            'avatar_id_requested': requested_avatar_id,
            'avatar_provider_requested': requested_avatar_provider,
            'avatar_id': str(effective_avatar.get('avatar_id') or ''),
            'avatar_provider': str(effective_avatar.get('avatar_provider') or 'default'),
            'avatar_fallback': provider_fallback,
            'avatar_fallback_reason': provider_fallback_reason,
            'request': payload,
            'face_profile': face_profile or {},
            'real_request_sent': False,
            'animation_data': {'talking': bool(audio_urls or audio_url), 'source': 'tts_audio_stream'},
            'video_url': '',
        }
    local_task_id = ''

    def _request_payload_for_avatar(avatar_binding: Optional[Dict[str, Any]], *, force_default_mode: bool = False) -> Dict[str, Any]:
        next_payload = dict(payload)
        if force_default_mode:
            next_payload['mode'] = DIGITAL_HUMAN_MODE
        if avatar_binding:
            next_payload['avatar_id'] = str(avatar_binding.get('avatar_id') or '')
            next_payload['avatar_provider'] = str(avatar_binding.get('avatar_provider') or '')
            next_payload['avatar_config'] = dict(avatar_binding.get('avatar_config') or {})
            avatar_image_path = _persona_avatar_source_image_path(avatar_binding)
            if not face_profile.get('reference_image_path') and avatar_image_path:
                next_payload['image_path'] = avatar_image_path
        else:
            next_payload.pop('avatar_id', None)
            next_payload.pop('avatar_provider', None)
            next_payload.pop('avatar_config', None)
            if not face_profile.get('reference_image_path'):
                next_payload.pop('image_path', None)
        return next_payload

    try:
        active_avatar = dict(effective_avatar or {})
        active_payload = _request_payload_for_avatar(active_avatar)
        resp = requests.post(
            f'{VISION_SERVICE_URL}/vision/generate',
            json=active_payload,
            timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
        )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        avatar_fallback = provider_fallback
        avatar_fallback_reason = provider_fallback_reason
        if (
            active_avatar
            and (resp.status_code >= 400 or str(data.get('status') or '') not in {'success', 'queued', 'busy', 'disabled', 'unavailable'})
        ):
            avatar_fallback = True
            avatar_fallback_reason = str(data.get('message') or data.get('status') or f'http_{resp.status_code}')
            logger.warning(
                'digital human avatar fallback user_id=%s persona_id=%s avatar_id=%s provider=%s reason=%s',
                session_id,
                str((active_avatar or {}).get('persona_id') or ''),
                requested_avatar_id[:64],
                requested_avatar_provider[:32],
                avatar_fallback_reason[:200],
            )
            active_avatar = {}
            active_payload = _request_payload_for_avatar(None, force_default_mode=True)
            resp = requests.post(
                f'{VISION_SERVICE_URL}/vision/generate',
                json=active_payload,
                timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
            )
            data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        video_url = _public_vision_url(str(data.get('video_url') or ''))
        stream_url = _public_vision_url(str(data.get('stream_url') or ''))
        remote_task_id = str(data.get('task_id') or '')
        status_value = data.get('status') or ('http_error' if resp.status_code >= 400 else 'unknown')
        output_resource_id = ''
        resource_url = ''
        if video_url:
            resource = register_remote_resource(
                owner_user_id=session_id,
                session_id=session_id,
                resource_type='digital_human_video',
                upstream_url=_internal_service_url(VISION_SERVICE_URL, video_url),
                content_type='video/mp4',
                metadata={
                    'remote_task_id': remote_task_id,
                    'mode': str(data.get('mode') or active_payload.get('mode') or DIGITAL_HUMAN_MODE),
                    'avatar_id': str((active_avatar or {}).get('avatar_id') or ''),
                    'avatar_provider': str((active_avatar or {}).get('avatar_provider') or 'default'),
                },
            )
            output_resource_id = str(resource.get('resource_id') or '')
            resource_url = resource_access_url(output_resource_id)
        task = create_task_record(
            user_id=session_id,
            session_id=session_id,
            task_type='digital_human',
            task_id=remote_task_id,
            status='success' if output_resource_id else str(status_value),
            error_message='' if resp.status_code < 400 else str(data.get('message') or ''),
            output_resource_id=output_resource_id,
            remote_task_id=remote_task_id,
            remote_poll_url=str(data.get('poll_url') or ''),
            metadata={
                'mode': str(data.get('mode') or active_payload.get('mode') or DIGITAL_HUMAN_MODE),
                'queued': bool(data.get('queued')),
                'stream_mode': str(data.get('stream_mode') or ''),
                'avatar_id': str((active_avatar or {}).get('avatar_id') or ''),
                'avatar_provider': str((active_avatar or {}).get('avatar_provider') or 'default'),
                'avatar_fallback': avatar_fallback,
                'avatar_fallback_reason': avatar_fallback_reason,
            },
        )
        local_task_id = str(task.get('task_id') or remote_task_id or '')
        return {
            'ok': resp.status_code < 400 and str(data.get('status') or '') in {'success', 'queued', 'busy', 'disabled', 'unavailable'},
            'status_code': resp.status_code,
            'status': status_value,
            'mode': data.get('mode') or active_payload.get('mode') or DIGITAL_HUMAN_MODE,
            'message': data.get('message') or '',
            'avatar_id_requested': requested_avatar_id,
            'avatar_provider_requested': requested_avatar_provider,
            'avatar_id': str((active_avatar or {}).get('avatar_id') or ''),
            'avatar_provider': str((active_avatar or {}).get('avatar_provider') or 'default'),
            'avatar_fallback': avatar_fallback,
            'avatar_fallback_reason': avatar_fallback_reason,
            'task_id': local_task_id,
            'poll_url': task_status_url(local_task_id),
            'queued': bool(data.get('queued')),
            'real_time_fallback': bool(data.get('real_time_fallback')),
            'video_url': video_url,
            'resource_id': output_resource_id,
            'resource_url': resource_url,
            'stream_url': stream_url,
            'stream_mode': data.get('stream_mode') or '',
            'animation_data': data.get('animation_data') or {'talking': bool(audio_urls or audio_url)},
            'available': data.get('available') or {},
            'details': data.get('details') or {},
            'face_profile': face_profile or {},
            'request': active_payload,
            'real_request_sent': True,
        }
    except Exception as exc:
        logger.warning('digital human generation failed session=%s: %s', state.get('session_id'), exc)
        task = create_task_record(
            user_id=session_id,
            session_id=session_id,
            task_type='digital_human',
            status='failed',
            error_message=str(exc),
            metadata={
                'mode': mode,
                'avatar_id': requested_avatar_id,
                'avatar_provider': requested_avatar_provider,
            },
        )
        return {
            'ok': False,
            'status': 'error',
            'mode': mode,
            'message': str(exc),
            'avatar_id_requested': requested_avatar_id,
            'avatar_provider_requested': requested_avatar_provider,
            'avatar_id': str((effective_avatar or {}).get('avatar_id') or ''),
            'avatar_provider': str((effective_avatar or {}).get('avatar_provider') or 'default'),
            'avatar_fallback': provider_fallback,
            'avatar_fallback_reason': provider_fallback_reason,
            'task_id': str(task.get('task_id') or ''),
            'poll_url': task_status_url(str(task.get('task_id') or '')),
            'video_url': '',
            'request': payload,
            'face_profile': face_profile or {},
            'real_request_sent': True,
            'animation_data': {'talking': bool(audio_urls or audio_url), 'source': 'tts_audio_stream'},
        }


try:
    from cognitive_module.orchestration.chat_graph import bind_runtime as _bind_chat_graph_runtime
except Exception:
    from orchestration.chat_graph import bind_runtime as _bind_chat_graph_runtime
try:
    from cognitive_module.auth import AuthService
except Exception:
    from auth import AuthService
try:
    from cognitive_module.services.persona_service import PersonaService
except Exception:
    from services.persona_service import PersonaService
try:
    from cognitive_module.services.persona_asset_service import PersonaAssetService
except Exception:
    from services.persona_asset_service import PersonaAssetService
import sys as _sys

ChatGraph = _bind_chat_graph_runtime(_sys.modules[__name__])
app = FastAPI(title='LangGraph ChatRobot')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])
_load_voice_profiles()
_load_digital_human_faces()
auth_service = AuthService()
persona_service = PersonaService(auth_service.store)
persona_asset_service = PersonaAssetService(auth_service.store, persona_service)
chat_graph = ChatGraph()
utterance_aggregator = UtteranceAggregator(
    call_llm_with_retry,
    max_segments=UTTERANCE_AGGREGATION_MAX_SEGMENTS,
    history_turns=UTTERANCE_AGGREGATION_HISTORY_TURNS,
    pending_expires_ms=UTTERANCE_AGGREGATION_PENDING_EXPIRES_MS,
    llm_timeout_s=UTTERANCE_AGGREGATION_LLM_TIMEOUT_SEC,
)
_frontend_candidates = [
    Path(__file__).resolve().parent / 'frontend',
    Path(__file__).resolve().parents[1] / 'frontend',
]
frontend_dir = next((it for it in _frontend_candidates if it.exists()), _frontend_candidates[0])
app.mount('/static', StaticFiles(directory=str(frontend_dir)), name='static')

try:
    from cognitive_module.api.routes import install_routes
except Exception:
    from api.routes import install_routes
import sys as _sys

install_routes(app, _sys.modules[__name__])
