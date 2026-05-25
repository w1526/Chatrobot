"""聊天机器人主 API：LangGraph 编排、Tavily 检索、情绪（仅内部）、对接 ASR/LLM。"""
from __future__ import annotations

import concurrent.futures
import base64
import hashlib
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
    from memory.mem0_memory import Mem0MemoryService as RedisLocalMem0Service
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
ENABLE_TTS_CACHE = os.getenv('ENABLE_TTS_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_CACHE_MAX_ITEMS = max(8, min(1024, int(os.getenv('TTS_CACHE_MAX_ITEMS', '128'))))
TTS_SPEAK_SUMMARY_ONLY = os.getenv('TTS_SPEAK_SUMMARY_ONLY', '0').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_SPEAK_MAX_CHARS = max(80, min(1200, int(os.getenv('TTS_SPEAK_MAX_CHARS', '1000'))))
ENABLE_TTS_QUICK_ACK = TTS_ENABLED and os.getenv('ENABLE_TTS_QUICK_ACK', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
TTS_QUICK_ACK_USE_CACHE = os.getenv('TTS_QUICK_ACK_USE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
TTS_QUICK_ACK_MAX_CHARS = max(4, min(20, int(os.getenv('TTS_QUICK_ACK_MAX_CHARS', '20'))))
TTS_QUICK_ACK_EMOTION = (os.getenv('TTS_QUICK_ACK_EMOTION', 'neutral').strip() or 'neutral')
TTS_PARALLEL_SEGMENTS = max(1, min(8, int(os.getenv('TTS_PARALLEL_SEGMENTS', '3'))))
VOICE_CLONE_ENABLED = TTS_ENABLED and os.getenv('VOICE_CLONE_ENABLED', '1').strip().lower() in ('1', 'true', 'yes', 'on', '开')
ENABLE_VOICE_PROFILE_CACHE = os.getenv('ENABLE_VOICE_PROFILE_CACHE', '1').strip().lower() in ('1', 'true', 'yes', 'on')
VOICE_PROFILE_CACHE_MAX_ITEMS = max(1, min(128, int(os.getenv('VOICE_PROFILE_CACHE_MAX_ITEMS', '32'))))
VOICE_CLONE_DIR = Path(os.getenv('VOICE_CLONE_DIR', '/app/data/voice_clone'))
MAX_REFERENCE_AUDIO_SIZE_MB = max(1, int(os.getenv('MAX_REFERENCE_AUDIO_SIZE_MB', '20')))
MAX_REFERENCE_AUDIO_DURATION_SEC = max(3.0, float(os.getenv('MAX_REFERENCE_AUDIO_DURATION_SEC', '30')))
VOICE_CLONE_EXTS = {'.wav', '.mp3', '.flac', '.m4a'}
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
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY', '').strip()
_TAVILY_DEPTH_RAW = os.getenv('TAVILY_SEARCH_DEPTH', 'basic').strip().lower()
TAVILY_SEARCH_DEPTH = _TAVILY_DEPTH_RAW if _TAVILY_DEPTH_RAW in ('basic', 'advanced') else 'basic'
TAVILY_MAX_RESULTS = max(1, min(10, int(os.getenv('TAVILY_MAX_RESULTS', '3'))))
TAVILY_HTTP_TIMEOUT = max(5, int(os.getenv('TAVILY_HTTP_TIMEOUT', '20')))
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
MEM0_WRITE_ASYNC = os.getenv('MEM0_WRITE_ASYNC', '').strip().lower() in ('1', 'true', 'yes', 'on')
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
        'musetalk': 'livetalking_musetalk',
        'livetalking': 'livetalking_musetalk',
        'livetalking_musetalk': 'livetalking_musetalk',
        'musetalk_v15': 'livetalking_musetalk',
        'realtime_2d': 'livetalking_musetalk',
        'mock': 'mock',
        'none': 'none',
        'off': 'none',
        'disabled': 'none',
    }
    return aliases.get(key) or str(fallback or 'flashhead_2d').strip() or 'flashhead_2d'


DIGITAL_HUMAN_MODE = _normalize_digital_human_2d(
    os.getenv('DIGITAL_HUMAN_2D'),
    os.getenv('DIGITAL_HUMAN_MODE', 'flashhead_2d'),
)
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
SINGLE_USER_MODE = os.getenv('SINGLE_USER_MODE', 'true').strip().lower() in ('1', 'true', 'yes', 'on')
PRIMARY_USER_ID = os.getenv('PRIMARY_USER_ID', 'wangca').strip() or 'wangca'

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
REACT_MAX_RESEARCH_STEPS = max(1, min(6, int(os.getenv('CHATROBOT_REACT_MAX_RESEARCH_STEPS', '4'))))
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
        return PRIMARY_USER_ID
    sid = (raw_session_id or '').strip()
    return sid or 'default'


def requested_or_primary_user_id(raw_user_id: Optional[str]) -> str:
    """单用户模式下允许省略 user_id，多用户模式下仅做原样清洗。"""
    sid = (raw_user_id or '').strip()
    if sid:
        return sid
    if SINGLE_USER_MODE:
        return PRIMARY_USER_ID
    return ''


VOICE_PROFILES_PATH = VOICE_CLONE_DIR / 'voice_profiles.json'
VOICE_PROFILES: Dict[str, Dict[str, Any]] = {}
SESSION_VOICE_IDS: Dict[str, str] = {}
VOICE_PROFILE_LOCK = threading.Lock()
DIGITAL_HUMAN_FACE_PROFILES_PATH = DIGITAL_HUMAN_FACE_DIR / 'face_profiles.json'
DIGITAL_HUMAN_FACE_PROFILES: Dict[str, Dict[str, Any]] = {}
SESSION_DIGITAL_HUMAN_FACE_IDS: Dict[str, str] = {}
DIGITAL_HUMAN_FACE_LOCK = threading.Lock()


def _load_voice_profiles() -> None:
    global VOICE_PROFILES, SESSION_VOICE_IDS
    try:
        if VOICE_PROFILES_PATH.exists():
            data = json.loads(VOICE_PROFILES_PATH.read_text(encoding='utf-8'))
            VOICE_PROFILES = dict(data.get('profiles') or {})
            SESSION_VOICE_IDS = {str(k): str(v) for k, v in (data.get('sessions') or {}).items() if v}
    except Exception as exc:
        logger.warning('voice profile metadata load failed: %s', exc)
        VOICE_PROFILES = {}
        SESSION_VOICE_IDS = {}


def _persist_voice_profiles() -> None:
    try:
        VOICE_CLONE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {'profiles': VOICE_PROFILES, 'sessions': SESSION_VOICE_IDS}
        VOICE_PROFILES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as exc:
        logger.warning('voice profile metadata persist failed: %s', exc)


def _ffprobe_duration_sec(path: Path) -> Optional[float]:
    try:
        with wave.open(str(path), 'rb') as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            if rate > 0:
                return round(frames / float(rate), 3)
    except Exception:
        pass
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        return None
    try:
        res = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', str(path)],
            capture_output=True,
            timeout=8,
        )
        if res.returncode == 0:
            raw = (res.stdout or b'').decode('utf-8', errors='ignore').strip()
            return round(float(raw), 3)
    except Exception:
        return None
    return None


def validate_reference_audio(filename: str, size_bytes: int, duration_sec: Optional[float] = None) -> None:
    ext = Path(filename or '').suffix.lower()
    if ext not in VOICE_CLONE_EXTS:
        raise ValueError(f'unsupported_audio_format: only wav/mp3/flac/m4a are supported, got {ext or "none"}')
    max_bytes = MAX_REFERENCE_AUDIO_SIZE_MB * 1024 * 1024
    if size_bytes <= 0:
        raise ValueError('empty_reference_audio')
    if size_bytes > max_bytes:
        raise ValueError(f'reference_audio_too_large: max {MAX_REFERENCE_AUDIO_SIZE_MB}MB')
    if duration_sec is not None and duration_sec > MAX_REFERENCE_AUDIO_DURATION_SEC:
        raise ValueError(f'reference_audio_too_long: max {MAX_REFERENCE_AUDIO_DURATION_SEC:g}s')


def save_voice_profile(
    session_id: str,
    audio_bytes: bytes,
    filename: str,
    content_type: str = '',
    ref_text: str = '',
) -> Dict[str, Any]:
    if not VOICE_CLONE_ENABLED:
        raise ValueError('voice_clone_disabled')
    sid = resolve_session_id(session_id)
    validate_reference_audio(filename, len(audio_bytes))
    VOICE_CLONE_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(filename or '').suffix.lower()
    voice_id = f'{sid}_{int(time.time())}_{uuid4().hex[:10]}'
    path = VOICE_CLONE_DIR / f'{voice_id}{ext}'
    path.write_bytes(audio_bytes)
    duration_sec = _ffprobe_duration_sec(path)
    try:
        validate_reference_audio(filename, len(audio_bytes), duration_sec)
    except ValueError:
        path.unlink(missing_ok=True)
        raise
    profile = {
        'voice_id': voice_id,
        'session_id': sid,
        'reference_audio_path': str(path),
        'filename': filename or path.name,
        'content_type': content_type or '',
        'size_bytes': len(audio_bytes),
        'duration_sec': duration_sec,
        'ref_text': ref_text or '',
        'uploaded_at': datetime.now(_app_timezone()).isoformat(),
        'enabled': True,
    }
    with VOICE_PROFILE_LOCK:
        VOICE_PROFILES[voice_id] = profile
        SESSION_VOICE_IDS[sid] = voice_id
        _persist_voice_profiles()
    return dict(profile)


def reset_voice_profile(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with VOICE_PROFILE_LOCK:
        previous = SESSION_VOICE_IDS.pop(sid, '')
        _persist_voice_profiles()
    return {'ok': True, 'session_id': sid, 'voice_clone_enabled': False, 'previous_voice_id': previous}


def get_voice_status(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with VOICE_PROFILE_LOCK:
        voice_id = SESSION_VOICE_IDS.get(sid, '')
        profile = dict(VOICE_PROFILES.get(voice_id, {})) if voice_id else {}
    active = bool(VOICE_CLONE_ENABLED and voice_id and profile and Path(profile.get('reference_audio_path', '')).exists())
    if not active:
        return {
            'ok': True,
            'session_id': sid,
            'voice_clone_enabled': False,
            'voice_id': '',
            'profile': {},
            'clone_available': VOICE_CLONE_ENABLED,
        }
    return {
        'ok': True,
        'session_id': sid,
        'voice_clone_enabled': True,
        'voice_id': voice_id,
        'profile': profile,
        'clone_available': VOICE_CLONE_ENABLED,
    }


def get_active_voice_profile(session_id: str) -> Optional[Dict[str, Any]]:
    status = get_voice_status(session_id)
    if status.get('voice_clone_enabled'):
        return dict(status.get('profile') or {})
    return None


def _load_digital_human_faces() -> None:
    global DIGITAL_HUMAN_FACE_PROFILES, SESSION_DIGITAL_HUMAN_FACE_IDS
    try:
        if DIGITAL_HUMAN_FACE_PROFILES_PATH.exists():
            data = json.loads(DIGITAL_HUMAN_FACE_PROFILES_PATH.read_text(encoding='utf-8'))
            DIGITAL_HUMAN_FACE_PROFILES = dict(data.get('profiles') or {})
            SESSION_DIGITAL_HUMAN_FACE_IDS = {
                str(k): str(v) for k, v in (data.get('sessions') or {}).items() if v
            }
    except Exception as exc:
        logger.warning('digital human face metadata load failed: %s', exc)
        DIGITAL_HUMAN_FACE_PROFILES = {}
        SESSION_DIGITAL_HUMAN_FACE_IDS = {}


def _persist_digital_human_faces() -> None:
    try:
        DIGITAL_HUMAN_FACE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {'profiles': DIGITAL_HUMAN_FACE_PROFILES, 'sessions': SESSION_DIGITAL_HUMAN_FACE_IDS}
        DIGITAL_HUMAN_FACE_PROFILES_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    except Exception as exc:
        logger.warning('digital human face metadata persist failed: %s', exc)


def _detect_image_ext(image_bytes: bytes, filename: str = '') -> str:
    ext = Path(filename or '').suffix.lower()
    if ext == '.jpg':
        ext = '.jpeg'
    if image_bytes.startswith(b'\xff\xd8\xff'):
        return '.jpeg'
    if image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        return '.png'
    if image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
        return '.webp'
    if ext in DIGITAL_HUMAN_FACE_EXTS:
        return ext
    return ''


def validate_digital_human_face(filename: str, content_type: str, image_bytes: bytes) -> str:
    max_bytes = MAX_DIGITAL_HUMAN_FACE_SIZE_MB * 1024 * 1024
    if not image_bytes:
        raise ValueError('empty_face_image')
    if len(image_bytes) > max_bytes:
        raise ValueError(f'face_image_too_large: max {MAX_DIGITAL_HUMAN_FACE_SIZE_MB}MB')
    ext = _detect_image_ext(image_bytes, filename)
    if ext not in DIGITAL_HUMAN_FACE_EXTS:
        raise ValueError('unsupported_face_image_format: only jpg/png/webp are supported')
    normalized_content_type = str(content_type or '').lower().split(';', 1)[0].strip()
    if normalized_content_type and not normalized_content_type.startswith('image/') and normalized_content_type not in {'application/octet-stream', 'binary/octet-stream'}:
        raise ValueError('unsupported_face_image_content_type')
    return '.jpg' if ext == '.jpeg' else ext


def save_digital_human_face_profile(
    session_id: str,
    image_bytes: bytes,
    filename: str,
    content_type: str = '',
) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    ext = validate_digital_human_face(filename, content_type, image_bytes)
    DIGITAL_HUMAN_FACE_DIR.mkdir(parents=True, exist_ok=True)
    face_id = f'{sid}_{int(time.time())}_{uuid4().hex[:10]}'
    path = DIGITAL_HUMAN_FACE_DIR / f'{face_id}{ext}'
    path.write_bytes(image_bytes)
    profile = {
        'face_id': face_id,
        'session_id': sid,
        'reference_image_path': str(path),
        'filename': filename or path.name,
        'content_type': content_type or f'image/{ext.lstrip(".")}',
        'size_bytes': len(image_bytes),
        'uploaded_at': datetime.now(_app_timezone()).isoformat(),
        'enabled': True,
        'image_url': f'/api/digital-human/face/file/{face_id}',
    }
    with DIGITAL_HUMAN_FACE_LOCK:
        DIGITAL_HUMAN_FACE_PROFILES[face_id] = profile
        SESSION_DIGITAL_HUMAN_FACE_IDS[sid] = face_id
        _persist_digital_human_faces()
    return dict(profile)


def reset_digital_human_face_profile(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with DIGITAL_HUMAN_FACE_LOCK:
        previous = SESSION_DIGITAL_HUMAN_FACE_IDS.pop(sid, '')
        _persist_digital_human_faces()
    return {'ok': True, 'session_id': sid, 'custom_face_enabled': False, 'previous_face_id': previous}


def get_digital_human_face_status(session_id: str) -> Dict[str, Any]:
    sid = resolve_session_id(session_id)
    with DIGITAL_HUMAN_FACE_LOCK:
        face_id = SESSION_DIGITAL_HUMAN_FACE_IDS.get(sid, '')
        profile = dict(DIGITAL_HUMAN_FACE_PROFILES.get(face_id, {})) if face_id else {}
    active = bool(face_id and profile and Path(profile.get('reference_image_path', '')).exists())
    if not active:
        return {'ok': True, 'session_id': sid, 'custom_face_enabled': False, 'face_id': '', 'profile': {}}
    profile['image_url'] = f'/api/digital-human/face/file/{face_id}'
    return {'ok': True, 'session_id': sid, 'custom_face_enabled': True, 'face_id': face_id, 'profile': profile}


def get_active_digital_human_face(session_id: str) -> Optional[Dict[str, Any]]:
    status = get_digital_human_face_status(session_id)
    if status.get('custom_face_enabled'):
        return dict(status.get('profile') or {})
    return None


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
    'tts.first_audio',
    'audio_push',
})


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
        'status': 'implemented_tavily',
        'implemented': True,
        'notes': '根据 action_executor 的内容服务调用分支构建 Tavily 查询，并把结构化搜索结果注入 llm决策中枢。',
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
    """按 Langgraph流程图.png 节点顺序输出耗时；最后追加用户体感首音频输出。"""
    flow_rows = aggregate_timings_for_flowchart(timings)
    if not flow_rows:
        return (
            '| 序号 | 流程图节点 | 耗时(ms) |\n|------|------------|----------:|\n'
            '| （无） | — | — |\n'
        )
    lines = [
        '| 序号 | 流程图节点 | 耗时(ms) |',
        '|------|------------|----------:|',
    ]
    for i, r in enumerate(flow_rows, 1):
        ms = float(r.get('elapsed_ms', 0))
        name = str(r.get('node', '')).replace('|', '\\|')
        lines.append(f'| {i} | {name} | {ms:.2f} |')
    return '\n'.join(lines)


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
        date_text = {'today': '今天', 'tomorrow': '明天'}.get(date, date or '今天')
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'weather_lookup' if is_today_like(date) and city else 'tavily_search',
                'search_query': f"{city}{date_text}天气预报".strip(),
                'reason': 'weather_query',
                'append_time_context': bool(date and not is_today_like(date)),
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
                    'search_query': f"{topic or cleaned or text} 最新新闻".strip(),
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
                    'search_query': ' '.join(part for part in (topic, mood, cleaned or text) if part).strip() or text,
                    'reason': 'content_request_search',
                }
            )
            return decision

    if resolved_intent == 'health_consult' and (explicit_search or time_sensitive or health_search):
        decision.update(
            {
                'need_external_search': True,
                'tool_needed': 'tavily_search',
                'search_query': _build_health_search_query(text, slot_map),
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
                'search_query': f"{cleaned or text} 最新新闻".strip(),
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
                'search_query': f"{cleaned or text} 最新 结果 数据".strip(),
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
                'search_query': query,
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
    if text in {'tomorrow', '明天'}:
        return 'tomorrow'
    if text in {'后天'}:
        return 'after_tomorrow'
    return 'today'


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
        threading.Thread(target=self.refresh_many, args=(cities,), name='weather-cache-prefetch', daemon=True).start()

    def refresh_many(self, cities: List[str]) -> None:
        for city in cities or []:
            try:
                self.refresh_city(city, force=False)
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
        code = int(h('weather_code', d('weather_code', -1)) or -1)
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


def tavily_search(
    query: str,
    session_id: str,
    user_text: str,
    max_results: Optional[int] = None,
) -> Dict[str, Any]:
    """调用 Tavily Search API；成功/失败均写 search_pipeline 追踪。返回含 answer、results、error 等。"""
    mr = TAVILY_MAX_RESULTS if max_results is None else max(1, min(10, max_results))
    empty: Dict[str, Any] = {
        'ok': False,
        'provider': 'tavily',
        'query': query,
        'answer': '',
        'results': [],
        'http_status': None,
        'error': None,
        'elapsed_ms': 0,
    }
    if not TAVILY_API_KEY:
        empty['error'] = 'TAVILY_API_KEY missing'
        write_search_trace(
            f"[session] {session_id}\n[user] {user_text}\n[Tavily] SKIPPED: no API key configured\n"
        )
        return empty

    payload = {
        'api_key': TAVILY_API_KEY,
        'query': query,
        'search_depth': TAVILY_SEARCH_DEPTH,
        'max_results': mr,
        'include_answer': True,
        'include_raw_content': False,
    }
    req_meta = {
        'url': 'https://api.tavily.com/search',
        'query': query,
        'search_depth': payload['search_depth'],
        'max_results': mr,
        'include_answer': True,
        'api_key': '***REDACTED***',
    }
    t0 = time.time()
    try:
        r = requests.post('https://api.tavily.com/search', json=payload, timeout=TAVILY_HTTP_TIMEOUT)
        elapsed = int((time.time() - t0) * 1000)
        empty['http_status'] = r.status_code
        empty['elapsed_ms'] = elapsed
        if r.status_code != 200:
            empty['error'] = f'HTTP {r.status_code}: {r.text[:500]}'
            write_search_trace(
                f"[session] {session_id}\n[user] {user_text}\n"
                f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}\n"
                f"[Tavily RESPONSE] status={r.status_code} body={r.text[:800]}\n"
            )
            return empty
        d = r.json()
        answer = (d.get('answer') or '').strip()
        results = d.get('results', [])[:mr]
        empty['ok'] = True
        empty['answer'] = answer
        empty['results'] = results
        lines = [
            f"[session] {session_id}",
            f"[user] {user_text}",
            f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}",
            f"[Tavily RESPONSE] status={r.status_code} elapsed_ms={elapsed}",
            f"[Tavily answer] {answer[:2000] if answer else '(empty)'}",
        ]
        for i, it in enumerate(results, 1):
            title = (it.get('title') or '').strip()
            url = (it.get('url') or '').strip()
            content = (it.get('content') or '').strip()
            lines.append(f"[Tavily result {i}] title={title}\n  url={url}\n  content={content[:1200]}")
        write_search_trace('\n'.join(lines))
        return empty
    except Exception as e:
        elapsed = int((time.time() - t0) * 1000)
        empty['elapsed_ms'] = elapsed
        empty['error'] = str(e)
        write_search_trace(
            f"[session] {session_id}\n[user] {user_text}\n"
            f"[Tavily REQUEST] {json.dumps(req_meta, ensure_ascii=False)}\n"
            f"[Tavily ERROR] {e}\n"
        )
        return empty


def build_search_context_from_tavily(data: Dict[str, Any]) -> str:
    """将 Tavily 返回拼成多段文本，注入 LLM 的「检索参考」区块。"""
    parts: List[str] = []
    ans = data.get('answer', '')
    if ans:
        parts.append(f'摘要: {ans}')
    for i, it in enumerate(data.get('results', []) or [], 1):
        title = (it.get('title') or '').strip()
        url = (it.get('url') or '').strip()
        content = (it.get('content') or '').strip()
        line = f"{i}. {title}\n   {content}"
        if url:
            line += f"\n   来源: {url}"
        parts.append(line)
    if not parts:
        err = str(data.get('error') or '').strip()
        if err:
            return f"Tavily搜索服务暂不可用：{err}"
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
        items.append({'title': 'Tavily answer', 'url': '', 'content': answer, 'query': query, 'source': 'tavily_answer', 'trusted': False})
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
                'source': 'tavily_result',
                'trusted': True,
                'score': item.get('score'),
            }
        )
    return items


def _evidence_text(evidence_items: List[Mapping[str, Any]], max_chars: int = 6000, *, trusted_only: bool = True) -> str:
    parts: List[str] = []
    for i, item in enumerate(evidence_items, 1):
        if trusted_only and item.get('source') == 'tavily_answer':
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
        home = _extract_home_from_search(text, str(facts.get('target_entity') or '')) if facts.get('target_entity') else ''
        if home and _is_supported_value(home, evidence_items):
            facts['hometown_or_birthplace'] = home
    if 'province' not in facts:
        province = _extract_province_for_place(text, str(facts.get('hometown_or_birthplace') or '')) if facts.get('hometown_or_birthplace') else ''
        if province and _is_supported_value(province, evidence_items):
            facts['province'] = province
    if 'capital' not in facts:
        capital = _extract_capital_for_province(text, str(facts.get('province') or '')) if facts.get('province') else ''
        if capital and _is_supported_value(capital, evidence_items):
            facts['capital'] = capital
    for relation in ('director', 'coach', 'alma_mater'):
        if relation not in facts:
            value = _extract_named_relation(text, relation)
            if value:
                facts[relation] = value
    if 'answer' not in facts:
        for item in evidence_items:
            if str(item.get('source') or '') == 'tavily_answer' and str(item.get('content') or '').strip():
                if _infer_required_facts(question) == ['answer']:
                    facts['answer'] = str(item.get('content') or '').strip()
                break
    return facts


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
    missing = _missing_required_facts(question, facts)
    answer = _compose_research_answer(question, facts) if not missing else ''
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
) -> tuple[bool, str, str, float]:
    """POST ASR，返回 (ok, raw_text, err_detail, elapsed_ms)。"""
    t0 = time.perf_counter()
    ok_asr = False
    raw_text = ''
    err_detail = ''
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
        else:
            err_detail = str(data.get('error', 'unknown'))
    except Exception as e:
        err_detail = str(e)
    return ok_asr, raw_text, err_detail, (time.perf_counter() - t0) * 1000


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
            ok_asr, raw_text, err_detail, ms_asr = fut_asr.result()
            emotion_preset, ms_sv = fut_sv.result()
        wall_ms = (time.perf_counter() - t_par) * 1000
        chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
        chunks.extend(timing_chunk_elapsed('asr.sensevoice_emotion', ms_sv))
        chunks.extend(timing_chunk_elapsed('asr.parallel_asr_emotion', wall_ms))
        return ok_asr, raw_text, err_detail, emotion_preset, chunks
    ok_asr, raw_text, err_detail, ms_asr = _timed_asr_transcribe(
        audio_bytes,
        filename,
        content_type,
        session_id,
        chunk_id,
        is_final,
        vad_verify,
    )
    chunks.extend(timing_chunk_elapsed('asr.transcribe', ms_asr))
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


def call_llm_with_retry(prompt: str, retries: int = 3, interval_s: int = 2) -> tuple[str, str]:
    """POST 本地 LLM 服务；失败重试。返回 (回复文本, 简短元信息字符串)。"""
    last_error = ''
    for _ in range(retries):
        try:
            t0 = time.time()
            resp = requests.post(f'{LLM_URL}/v1/chat/completions', json={'prompt': prompt}, timeout=90)
            dt = int((time.time() - t0) * 1000)
            data = resp.json()
            if resp.status_code == 200 and data.get('ok'):
                text = (data.get('text') or '').strip() or '我在认真听，请再说一次。'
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


def _voice_cache_id(voice_profile: Optional[Dict[str, Any]]) -> str:
    if not voice_profile:
        return 'preset'
    return str(voice_profile.get('voice_id') or voice_profile.get('reference_audio_path') or 'voice_clone')


def _tts_cache_key(text: str, emotion: str, voice_profile: Optional[Dict[str, Any]]) -> str:
    model_version = os.getenv('TTS_MODEL_VERSION', 'qwen3_tts')
    raw = '|'.join([
        model_version,
        _voice_cache_id(voice_profile),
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
        text = '好的，我在听。'
    elif intent == 'chat':
        text = '嗯，我听到了。'
    else:
        text = '好的，我来看看。'
    return text[:TTS_QUICK_ACK_MAX_CHARS]


def _post_tts_segment_pcm(
    text: str,
    emotion: str,
    voice_profile: Optional[Dict[str, Any]],
    *,
    cache_enabled: bool = True,
) -> Dict[str, Any]:
    """Call speech_service for one TTS segment and return pcm_s16le payload."""
    clean = (text or '').strip()
    if not clean:
        return {'ok': False, 'error': 'text_empty'}
    cache_key = _tts_cache_key(clean, emotion, voice_profile)
    cached = _get_tts_cache(cache_key) if (ENABLE_TTS_CACHE and cache_enabled) else None
    if cached is not None:
        cached['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
        return cached
    timeout = max(10, int(os.getenv('CHATROBOT_TTS_SEGMENT_TIMEOUT_SEC', '180')))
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
    else:
        resp = requests.post(
            f'{SPEECH_SERVICE_URL}/tts/synthesize_pcm',
            json={'text': clean, 'speaker': 'default', 'emotion': emotion or 'neutral'},
            timeout=timeout,
        )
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
    if cache_enabled:
        _put_tts_cache(cache_key, data)
    return data


def _iter_tts_segment_stream_events(
    text: str,
    emotion: str,
    voice_profile: Optional[Dict[str, Any]],
) -> Iterator[Dict[str, Any]]:
    """Stream one TTS segment from speech_service realtime endpoint."""
    clean = (text or '').strip()
    if not clean:
        yield {'type': 'tts_error', 'error': 'text_empty'}
        return
    if voice_profile:
        yield {'type': 'tts_error', 'error': 'realtime_voice_clone_not_supported'}
        return
    timeout = max(10, int(os.getenv('CHATROBOT_TTS_SEGMENT_TIMEOUT_SEC', '180')))
    resp = requests.post(
        f'{SPEECH_SERVICE_URL}/tts/synthesize_stream',
        json={'text': clean, 'speaker': 'default', 'emotion': emotion or 'neutral'},
        stream=True,
        timeout=(10, timeout),
    )
    if resp.status_code != 200:
        detail = ''
        try:
            detail = str(resp.json().get('detail') or resp.json().get('error') or '')
        except Exception:
            detail = resp.text[:500]
        yield {'type': 'tts_error', 'error': detail or f'http_{resp.status_code}'}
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
    yield {
        'type': 'tts_segment_start',
        'segment_id': segment_id,
        'text': text,
        'voice_id': str((voice_profile or {}).get('voice_id') or ''),
        'voice_clone_enabled': bool(voice_profile),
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
        'pcm_bytes': len(pcm),
        'sample_rate': sample_rate,
        'generate_ms': payload.get('generate_ms') or payload.get('clone_ms'),
        'total_ms': payload.get('total_ms'),
    }


class TTSAudioEventStreamer:
    """Background pseudo-streaming TTS: text segments in, audio NDJSON events out."""

    def __init__(
        self,
        session_id: str,
        emotion: str,
        voice_profile: Optional[Dict[str, Any]],
        speak_policy: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.session_id = session_id
        self.emotion = emotion or 'neutral'
        self.voice_profile = voice_profile if VOICE_CLONE_ENABLED else None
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
            'true_model_streaming': TTS_REALTIME_STREAM_ENABLED and not bool(self.voice_profile),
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
            'quick_ack_first_audio_ms': None,
            'quick_ack_done_ms': None,
            'voice_profile_cache_enabled': ENABLE_VOICE_PROFILE_CACHE,
            'voice_profile_cache_hit': False,
            'voice_profile_prepare_ms': None,
            'voice_profile_id_used': '',
            'voice_clone_mode': 'none',
            'audio_push_first_chunk_ms': None,
            'audio_push_done_ms': None,
            'audio_chunk_count': 0,
            'audio_total_bytes': 0,
        }
        self._finished = False
        self._thread = threading.Thread(target=self._run, name=f'tts-stream-{session_id}', daemon=True)
        self._thread.start()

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
                cache_enabled=(TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True),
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
            self.event_queue.put({
                'type': 'tts_error',
                'segment_id': segment_id,
                'text': text,
                'error': payload.get('error') or 'tts_failed',
                'elapsed_ms': round(elapsed_ms, 2),
            })
            return
        self._set_metric_once('tts_first_audio_ms', self._elapsed_ms())
        self._record_segment_timing(elapsed_ms, payload)
        audio_url = str(payload.get('audio_url') or '')
        if audio_url:
            self.audio_urls.append(audio_url)
        for evt in _audio_events_from_tts_payload(segment_id, text, payload, self.voice_profile):
            if evt.get('type') == 'audio_chunk':
                self._record_audio_chunk(int(evt.get('byte_length') or 0))
            evt['elapsed_from_tts_start_ms'] = self._elapsed_ms()
            evt.setdefault('elapsed_ms', round(elapsed_ms, 2))
            self.event_queue.put(evt)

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
                meta = self.segment_meta.get(segment_id, {})
                emotion = TTS_QUICK_ACK_EMOTION if meta.get('quick_ack') else self.emotion
                t0 = time.perf_counter()
                self._set_metric_once('tts_first_request_ms', self._elapsed_ms())
                self.event_queue.put({
                    'type': 'tts_queue_dequeue',
                    'segment_id': segment_id,
                    'text': text,
                    'elapsed_from_tts_start_ms': self._elapsed_ms(),
                    'realtime_stream': True,
                })
                cache_key = _tts_cache_key(text, emotion, self.voice_profile)
                cached = _get_tts_cache(cache_key) if (ENABLE_TTS_CACHE and (TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True)) else None
                if cached is not None:
                    cached['_segment_id'] = segment_id
                    cached['_elapsed_ms'] = round((time.perf_counter() - t0) * 1000, 2)
                    cached['cache_key_debug'] = _safe_tts_cache_debug(cache_key)
                    self._emit_synthesized_segment(segment_id, text, cached)
                    continue
                saw_audio = False
                saw_error = ''
                pcm_bytes = 0
                audio_url = ''
                sample_rate = TTS_SAMPLE_RATE
                for evt in _iter_tts_segment_stream_events(text, emotion, self.voice_profile):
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
                    self.event_queue.put(evt)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                if saw_error and not saw_audio:
                    logger.warning('tts realtime failed; falling back session=%s segment=%s err=%s', self.session_id, segment_id, saw_error)
                    try:
                        payload = _post_tts_segment_pcm(
                            text,
                            emotion,
                            self.voice_profile,
                            cache_enabled=(TTS_QUICK_ACK_USE_CACHE if meta.get('quick_ack') else True),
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
                }
                self._record_segment_timing(elapsed_ms, payload)
            except Exception as exc:
                logger.exception('tts realtime stream worker failed session=%s: %s', self.session_id, exc)
                self.event_queue.put({'type': 'tts_error', 'segment_id': item[0] if item else -1, 'error': str(exc)})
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
        if TTS_REALTIME_STREAM_ENABLED and self.voice_profile is None:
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
                        self._set_metric_once('tts_first_request_ms', self._elapsed_ms())
                        self.event_queue.put({
                            'type': 'tts_queue_dequeue',
                            'segment_id': segment_id,
                            'text': text,
                            'elapsed_from_tts_start_ms': self._elapsed_ms(),
                            'parallel_workers': max_workers,
                        })
                        pending[segment_id] = (text, executor.submit(self._synthesize_segment_payload, segment_id, text))
                    except Exception as exc:
                        logger.exception('tts stream submit failed session=%s: %s', self.session_id, exc)
                        self.event_queue.put({'type': 'tts_error', 'segment_id': item[0] if item else -1, 'error': str(exc)})
                    finally:
                        self.segment_queue.task_done()

                emitted = False
                while next_emit_id in pending:
                    text, future = pending[next_emit_id]
                    if not future.done():
                        break
                    try:
                        payload = future.result()
                        self._emit_synthesized_segment(next_emit_id, text, payload)
                    except Exception as exc:
                        logger.exception('tts stream worker failed session=%s: %s', self.session_id, exc)
                        self.event_queue.put({'type': 'tts_error', 'segment_id': next_emit_id, 'text': text, 'error': str(exc)})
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
        self.event_queue.put({
            'type': 'tts_segment_queued',
            'segment_id': segment_id,
            'text': clean,
            'quick_ack': quick_ack,
            'split_reason': split_reason,
            'elapsed_from_tts_start_ms': self._elapsed_ms(),
        })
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
        if not TTS_STREAM_ENABLED:
            return
        self.segmenter.push(text)
        while True:
            segment = self.segmenter.pop_ready()
            if segment is None:
                break
            self._enqueue_segment(segment, split_reason=self.segmenter.last_popped_reason)

    def push_final_text(self, text: str) -> None:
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
    state['tts_mode'] = 'voice_clone' if streamer.voice_profile else 'preset'
    state['tts_voice_clone'] = dict(streamer.voice_profile or {})
    state['tts_stream_metrics'] = streamer.snapshot_metrics()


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
        'livetalking',
        'livetalking_musetalk',
        'realtime_2d',
    }


class DigitalHumanSegmentEventStreamer:
    """Forward TTS segment outputs to the 2D digital-human realtime branch."""

    def __init__(
        self,
        session_id: str,
        turn_id: int,
        emotion: str,
        mode: str,
        face_profile: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.session_id = str(session_id or 'default')
        self.turn_id = int(turn_id or 0)
        self.emotion = str(emotion or 'neutral')
        self.mode = str(mode or DIGITAL_HUMAN_MODE or 'flashhead_2d')
        self.face_profile = dict(face_profile or {})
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
        self.flashhead_session_id = f'{self.session_id}_turn{self.turn_id:04d}_{uuid4().hex[:8]}'
        self.flashhead_session_started = False
        self.flashhead_session_error = ''
        self._finished_input = False
        self._thread: Optional[threading.Thread] = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run,
                name=f'dh-segments-{self.session_id}-{self.turn_id}',
                daemon=True,
            )
            self._thread.start()

    def snapshot(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        return {
            'ok': True,
            'status': 'streaming' if _is_realtime_2d_mode(self.mode) else 'segment_streaming',
            'mode': self.mode,
            'message': '2D 数字人已切换为实时流模式。' if _is_realtime_2d_mode(self.mode) else '2D 数字人已切换为按 TTS 片段生成并队列播放。',
            'segment_mode_active': True,
            'real_request_sent': True,
            'turn_id': self.turn_id,
            'session_id': self.session_id,
            'flashhead_session_id': self.flashhead_session_id if _is_flashhead_2d_mode(self.mode) else '',
            'stream_url': f'/ws/avatar/{self.session_id}' if _is_realtime_2d_mode(self.mode) else '',
            'stream_mode': 'websocket' if _is_realtime_2d_mode(self.mode) else '',
            'video_url': '',
        }

    def enqueue_from_tts_event(
        self,
        evt: Mapping[str, Any],
        segment_meta: Mapping[int, Dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        event_type = str(evt.get('type') or '')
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
                'trigger_event': event_type,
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
        payload = {
            'text': str(item.get('text') or ''),
            'emotion': self.emotion,
            'user_id': self.session_id,
            'mode': self.mode,
            'audio_url': str(item.get('audio_url') or ''),
            'audio_urls': [str(item.get('audio_url') or '')],
            'session_id': self.session_id,
            'turn_id': self.turn_id,
            'segment_index': int(item.get('segment_index') or 0),
        }
        if self.face_profile.get('reference_image_path'):
            payload['image_path'] = str(self.face_profile.get('reference_image_path') or '')
        return payload

    def _ensure_flashhead_session(self) -> None:
        if self.flashhead_session_started:
            return
        payload = {
            'session_id': self.flashhead_session_id,
            'image_path': str(self.face_profile.get('reference_image_path') or ''),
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
                payload = {
                    'session_id': self.flashhead_session_id,
                    'chunk_index': segment_index,
                    'audio_url': audio_url,
                    'text': str(item.get('text') or ''),
                    'turn_id': self.turn_id,
                }
                resp = requests.post(
                    f'{VISION_SERVICE_URL}/flashhead/session/push_audio_chunk',
                    json=payload,
                    timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                )
                data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
                video_url = _public_vision_url(str(data.get('video_chunk_url') or data.get('video_url') or ''))
                if resp.status_code < 400 and str(data.get('status') or '') == 'success' and video_url:
                    self.success_count += 1
                    return {
                        'type': 'digital_human_segment',
                        'session_id': self.session_id,
                        'flashhead_session_id': self.flashhead_session_id,
                        'turn_id': self.turn_id,
                        'segment_index': segment_index,
                        'text': str(item.get('text') or ''),
                        'audio_url': audio_url,
                        'video_url': video_url,
                        'mode': data.get('mode') or self.mode,
                        'message': data.get('message') or 'FlashHead 视频片段已生成。',
                        'details': data.get('details') or {},
                        'video_includes_audio': True,
                        'is_final': False,
                    }
                status = str(data.get('status') or f'http_{resp.status_code}')
                raise RuntimeError(str(data.get('message') or status or 'flashhead_chunk_failed'))

            resp = requests.post(
                f'{VISION_SERVICE_URL}{endpoint}',
                json=payload,
                timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
            )
            data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
            video_url = _public_vision_url(str(data.get('video_url') or ''))
            stream_url = _public_vision_url(str(data.get('stream_url') or ''))
            if resp.status_code < 400 and _is_realtime_2d_mode(self.mode) and str(data.get('status') or '') in {'streaming', 'queued', 'success'} and stream_url:
                self.success_count += 1
                return {
                    'type': 'digital_human_stream',
                    'session_id': self.session_id,
                    'turn_id': self.turn_id,
                    'segment_index': segment_index,
                    'text': str(item.get('text') or ''),
                    'audio_url': audio_url,
                    'stream_url': stream_url,
                    'stream_mode': data.get('stream_mode') or 'websocket',
                    'task_id': data.get('task_id') or '',
                    'poll_url': data.get('poll_url') or '',
                    'mode': data.get('mode') or self.mode,
                    'message': data.get('message') or '实时数字人流已接收音频片段。',
                    'details': data.get('details') or {},
                    'video_includes_audio': False,
                    'is_final': False,
                }
            if resp.status_code < 400 and str(data.get('status') or '') == 'success' and video_url:
                self.success_count += 1
                return {
                    'type': 'digital_human_segment',
                    'session_id': self.session_id,
                    'turn_id': self.turn_id,
                    'segment_index': segment_index,
                    'text': str(item.get('text') or ''),
                    'audio_url': audio_url,
                    'video_url': video_url,
                    'mode': data.get('mode') or self.mode,
                    'message': data.get('message') or '2D 数字人视频片段已生成。',
                    'details': data.get('details') or {},
                    'video_includes_audio': True,
                    'is_final': False,
                }
            status = str(data.get('status') or f'http_{resp.status_code}')
            message = str(data.get('message') or status or 'digital_human_segment_failed')
            raise RuntimeError(message)
        except Exception as exc:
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
            }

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
                                json={'session_id': self.flashhead_session_id, 'merge': True, 'cleanup': False},
                                timeout=DIGITAL_HUMAN_FLASHHEAD_TIMEOUT,
                            )
                            finish_details = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
                        except Exception as exc:
                            finish_details = {'ok': False, 'status': 'error', 'message': str(exc)}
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
                            'finish': finish_details,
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
    face_profile = get_active_digital_human_face(session_id)
    payload = {
        'text': str(state.get('response') or state.get('tts_text') or ''),
        'emotion': str(state.get('emotion') or 'neutral'),
        'user_id': session_id,
        'mode': DIGITAL_HUMAN_MODE,
        'audio_url': audio_url,
        'audio_urls': audio_urls,
    }
    if face_profile and face_profile.get('reference_image_path'):
        payload['image_path'] = str(face_profile.get('reference_image_path') or '')
    if not DIGITAL_HUMAN_CLIENT_ENABLED:
        return {
            'ok': True,
            'status': 'browser_fallback',
            'mode': DIGITAL_HUMAN_MODE,
            'message': '后端数字人视频生成未启用；请启用 DIGITAL_HUMAN_CLIENT_ENABLED 和 vision_service 后驱动真人照片。',
            'request': payload,
            'face_profile': face_profile or {},
            'real_request_sent': False,
            'animation_data': {'talking': bool(audio_urls or audio_url), 'source': 'tts_audio_stream'},
            'video_url': '',
        }
    try:
        resp = requests.post(
            f'{VISION_SERVICE_URL}/vision/generate',
            json=payload,
            timeout=DIGITAL_HUMAN_CLIENT_TIMEOUT,
        )
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
        video_url = _public_vision_url(str(data.get('video_url') or ''))
        stream_url = _public_vision_url(str(data.get('stream_url') or ''))
        return {
            'ok': resp.status_code < 400 and str(data.get('status') or '') in {'success', 'queued', 'busy', 'disabled', 'unavailable'},
            'status_code': resp.status_code,
            'status': data.get('status') or ('http_error' if resp.status_code >= 400 else 'unknown'),
            'mode': data.get('mode') or DIGITAL_HUMAN_MODE,
            'message': data.get('message') or '',
            'task_id': data.get('task_id') or '',
            'poll_url': data.get('poll_url') or '',
            'queued': bool(data.get('queued')),
            'real_time_fallback': bool(data.get('real_time_fallback')),
            'video_url': video_url,
            'stream_url': stream_url,
            'stream_mode': data.get('stream_mode') or '',
            'webrtc': data.get('webrtc') or {},
            'output_path': data.get('output_path') or '',
            'animation_data': data.get('animation_data') or {'talking': bool(audio_urls or audio_url)},
            'available': data.get('available') or {},
            'details': data.get('details') or {},
            'face_profile': face_profile or {},
            'request': payload,
            'real_request_sent': True,
        }
    except Exception as exc:
        logger.warning('digital human generation failed session=%s: %s', state.get('session_id'), exc)
        return {
            'ok': False,
            'status': 'error',
            'mode': DIGITAL_HUMAN_MODE,
            'message': str(exc),
            'video_url': '',
            'request': payload,
            'face_profile': face_profile or {},
            'real_request_sent': True,
            'animation_data': {'talking': bool(audio_urls or audio_url), 'source': 'tts_audio_stream'},
        }


class ChatGraph:
    """对齐用户 Mermaid 目标流程图：ASR → 方言归一化 → 意图+槽位 (with clarification回路) → memory_retriever / 情绪 / Units / action / MCP 汇聚到 llm决策中枢 → 回复生成 / 高风险干预 → TTS / 数字人 / memory_writer。"""

    def __init__(self) -> None:
        self._dashscope_intent_slots = DashScopeStructuredIntentSlots()
        self._slot = SlotExtractor()
        if not DASHSCOPE_API_KEY:
            logger.warning(
                'DASHSCOPE_API_KEY is empty; intent+slots will use fixed-schema rule fallback until a key is set'
            )
        logger.info('intent+slots backend: dashscope model=%s', INTENT_LLM_MODEL)
        self._clarification = ClarificationService()
        self._units_detector = SensorUnitsAnomalyDetector() if SensorUnitsAnomalyDetector is not None else UnitsAnomalyDetector()
        self._reminder_tool = ReminderTool() if ReminderTool is not None else None
        self._action_executor = ActionExecutor(reminder_tool=self._reminder_tool)
        self._reminder_startup_checked_sessions: set[str] = set()
        self._reminder_scheduler = None
        if self._reminder_tool is not None and ReminderBackgroundScheduler is not None:
            try:
                interval = int(os.getenv('REMINDER_BACKGROUND_INTERVAL_SECONDS', '60'))
            except ValueError:
                interval = 60
            self._reminder_scheduler = ReminderBackgroundScheduler(self._reminder_tool, interval_seconds=interval)
            if os.getenv('REMINDER_BACKGROUND_TIMER_ENABLED', '1').strip().lower() not in {'0', 'false', 'no', 'off'}:
                self._reminder_scheduler.start()
        self._session_memory: Dict[str, List[str]] = {}
        self._pending_clarifications: Dict[str, Dict[str, Any]] = {}
        self._session_turns: Dict[str, int] = {}
        self._default_city = os.getenv('DEFAULT_CITY', '上海')
        self._weather_cache = WeatherCache(WEATHER_CACHE_PATH)
        prefetch_cities = WEATHER_PREFETCH_CITIES or [self._default_city]
        if self._default_city and self._default_city not in prefetch_cities:
            prefetch_cities.append(self._default_city)
        self._weather_cache.start_prefetch(prefetch_cities)
        self._memory_top_k = max(1, int(os.getenv('MEMORY_TOP_K', '5')))
        self._memory_min_score = max(0.0, min(1.0, float(os.getenv('MEMORY_MIN_SCORE', '0.3'))))
        self._memory_backend_mode = 'fallback_in_memory'
        self._memory_backend_degraded = True
        self._memory_backend_reason = 'not_initialized'
        try:
            if RedisLocalMem0Service is None:
                raise RuntimeError('RedisLocalMem0Service import failed')
            self._mem0 = RedisLocalMem0Service(user_id=PRIMARY_USER_ID if SINGLE_USER_MODE else 'default')
            health = self._mem0.health_check() if hasattr(self._mem0, 'health_check') else {}
            self._memory_backend_mode = str(health.get('mode') or 'mem0')
            self._memory_backend_degraded = bool(getattr(self._mem0, 'degraded', False))
            self._memory_backend_reason = str(getattr(self._mem0, 'reason', '') or '')
            logger.info(
                'memory backend: %s degraded=%s reason=%s mem0_write_async=%s',
                self._memory_backend_mode,
                self._memory_backend_degraded,
                self._memory_backend_reason or 'ok',
                MEM0_WRITE_ASYNC,
            )
        except Exception as e:
            logger.exception('local Mem0 init failed; falling back to in-process memory: %s', e)
            self._mem0 = FallbackMemoryService()
            self._memory_backend_mode = 'fallback_in_memory'
            self._memory_backend_degraded = True
            self._memory_backend_reason = str(e)
        self._app = self._build_graph()

    def _memory_backend_health(self) -> Dict[str, Any]:
        if hasattr(self._mem0, 'health_check'):
            try:
                health = dict(self._mem0.health_check())
                health.setdefault('mode', self._memory_backend_mode)
                health.setdefault('degraded', self._memory_backend_degraded)
                health.setdefault('reason', self._memory_backend_reason)
                health.setdefault('last_error', self._memory_backend_reason)
                health.setdefault('single_user_mode', SINGLE_USER_MODE)
                health.setdefault('primary_user_id', PRIMARY_USER_ID)
                health.setdefault('user_id_strategy', 'single_user_mode' if SINGLE_USER_MODE else 'session_based')
                health.setdefault('write_enabled', not bool(health.get('degraded', False)))
                health.setdefault('retrieve_enabled', True)
                health.setdefault('redis', {})
                health.setdefault('embedding', {})
                return health
            except Exception as exc:
                logger.exception('memory health check failed: %s', exc)
        return {
            'ok': False,
            'mode': self._memory_backend_mode,
            'degraded': True,
            'reason': self._memory_backend_reason,
            'last_error': self._memory_backend_reason,
            'single_user_mode': SINGLE_USER_MODE,
            'primary_user_id': PRIMARY_USER_ID,
            'user_id_strategy': 'single_user_mode' if SINGLE_USER_MODE else 'session_based',
            'write_enabled': False,
            'retrieve_enabled': False,
            'redis': {},
            'embedding': {},
        }

    def memory_health(self) -> Dict[str, Any]:
        return self._memory_backend_health()

    def weather_cache_status(self) -> Dict[str, Any]:
        return self._weather_cache.status()

    def _register_reminder_session(self, session_id: str) -> str:
        resolved_session = resolve_session_id(str(session_id or 'default'))
        if self._reminder_scheduler is not None:
            self._reminder_scheduler.register_session(resolved_session, resolved_session)
        return resolved_session

    def _run_reminder_prechecks(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'should_speak': False, 'action': 'none', 'reason': 'reminder_tool_unavailable', 'reminders': []}
        resolved_session = self._register_reminder_session(session_id)
        notifications: List[Dict[str, Any]] = []
        try:
            if resolved_session not in self._reminder_startup_checked_sessions:
                startup = self._reminder_tool.execute(
                    'startup_check',
                    {'user_id': resolved_session, 'session_id': resolved_session},
                )
                self._reminder_startup_checked_sessions.add(resolved_session)
                if startup.get('should_speak'):
                    notifications.append(startup)
            due = self._reminder_tool.execute(
                'check_due',
                {'user_id': resolved_session, 'session_id': resolved_session},
            )
            if due.get('should_speak'):
                notifications.append(due)
        except Exception as exc:
            logger.exception('reminder precheck failed session=%s: %s', resolved_session, exc)
            return {'ok': False, 'should_speak': False, 'action': 'error', 'reason': str(exc), 'reminders': []}
        if not notifications:
            return {'ok': True, 'should_speak': False, 'action': 'silent', 'reason': 'no_due_reminders', 'reminders': []}
        reminders: List[Dict[str, Any]] = []
        hints: List[str] = []
        for item in notifications:
            reminders.extend([dict(row) for row in item.get('reminders') or [] if isinstance(row, dict)])
            hint = str(item.get('message_hint') or '').strip()
            if hint and hint not in hints:
                hints.append(hint)
        return {
            'ok': True,
            'should_speak': True,
            'action': 'notify',
            'reason': 'startup_or_due_reminder',
            'reminders': reminders,
            'message_hint': ' '.join(hints),
            'items': notifications,
        }

    def list_reminders(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'items': [], 'count': 0, 'error': 'reminder_tool_unavailable'}
        resolved_session = self._register_reminder_session(session_id)
        result = self._reminder_tool.execute(
            'query',
            {'user_id': resolved_session, 'session_id': resolved_session, 'text': '我还有什么提醒？'},
        )
        return {
            'ok': bool(result.get('ok', True)),
            'user_id': resolved_session,
            'session_id': resolved_session,
            'items': list(result.get('reminders') or []),
            'count': int(((result.get('data') or {}) if isinstance(result.get('data'), dict) else {}).get('count') or len(result.get('reminders') or [])),
            'message_hint': result.get('message_hint'),
            'raw': result,
        }

    def poll_due_reminders(self, session_id: str) -> Dict[str, Any]:
        if self._reminder_tool is None:
            return {'ok': False, 'should_speak': False, 'items': [], 'error': 'reminder_tool_unavailable'}
        resolved_session = self._register_reminder_session(session_id)
        queued = self._reminder_scheduler.drain(resolved_session) if self._reminder_scheduler is not None else []
        live = self._reminder_tool.execute(
            'check_due',
            {'user_id': resolved_session, 'session_id': resolved_session},
        )
        notifications = list(queued)
        if live.get('should_speak'):
            notifications.append(live)
        if notifications:
            reminders: List[Dict[str, Any]] = []
            hints: List[str] = []
            for item in notifications:
                reminders.extend([dict(row) for row in item.get('reminders') or [] if isinstance(row, dict)])
                hint = str(item.get('message_hint') or '').strip()
                if hint and hint not in hints:
                    hints.append(hint)
            return {
                'ok': True,
                'should_speak': True,
                'action': 'notify',
                'session_id': resolved_session,
                'message_hint': ' '.join(hints),
                'reminders': reminders,
                'items': notifications,
            }
        current = self.list_reminders(resolved_session)
        return {
            'ok': True,
            'should_speak': False,
            'action': 'silent',
            'session_id': resolved_session,
            'message_hint': None,
            'reminders': list(current.get('items') or []),
            'items': [],
        }

    def list_long_term_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        try:
            return list(self._mem0.list_memories(str(user_id or 'default'), limit=max(1, int(limit))))
        except Exception as exc:
            logger.exception('list long-term memories failed: %s', exc)
            return []

    def search_long_term_memories(self, user_id: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        try:
            if hasattr(self._mem0, 'search_memory'):
                return self._normalize_memory_hits(
                    self._mem0.search_memory(str(query or ''), limit=max(1, int(top_k)), user_id=str(user_id or 'default'))
                )
            return self._normalize_memory_hits(
                self._mem0.retrieve_memory(str(user_id or 'default'), str(query or ''), top_k=max(1, int(top_k)))
            )
        except Exception as exc:
            logger.exception('search long-term memories failed: %s', exc)
            return []

    def clear_long_term_memories(self, user_id: str) -> Dict[str, Any]:
        try:
            return dict(self._mem0.clear_memories(str(user_id or 'default')))
        except Exception as exc:
            logger.exception('clear long-term memories failed: %s', exc)
            return {'ok': False, 'error': str(exc)}

    def delete_long_term_memory(self, user_id: str, memory_id: str) -> Dict[str, Any]:
        try:
            return dict(self._mem0.delete_memory(str(user_id or 'default'), str(memory_id or '')))
        except Exception as exc:
            logger.exception('delete long-term memory failed: %s', exc)
            return {'ok': False, 'error': str(exc), 'memory_id': str(memory_id or '')}

    @staticmethod
    def _memory_id(item: Mapping[str, Any]) -> str:
        return str(item.get('memory_id') or item.get('id') or item.get('uuid') or '').strip()

    def cleanup_long_term_memories(self, user_id: str, *, dry_run: bool = False, limit: Optional[int] = None) -> Dict[str, Any]:
        """Conservative low-value memory cleanup.

        Deletes low-value and exact duplicate records only. Preference conflicts are
        surfaced to the UI for human confirmation unless MEMORY_CLEANUP_DELETE_CONFLICTS=1.
        """
        resolved_user_id = str(user_id or 'default')
        scan_limit = max(1, int(limit or MEMORY_CLEANUP_MAX_SCAN))
        if select_cleanup_candidates is None:
            return {
                'ok': False,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run else 'disabled',
                'error': 'cleanup_rules_unavailable',
                'scanned': 0,
                'deleted': 0,
                'candidates': [],
            }
        try:
            items = self.list_long_term_memories(resolved_user_id, limit=scan_limit)
            selected = dict(select_cleanup_candidates(items))
            delete_items: List[Dict[str, Any]] = []
            for item in selected.get('low_value') or []:
                if self._memory_id(item):
                    delete_items.append({**dict(item), 'cleanup_reason': 'low_value'})
            for row in selected.get('duplicates') or []:
                duplicate = dict((row or {}).get('duplicate') or {})
                if self._memory_id(duplicate):
                    delete_items.append({**duplicate, 'cleanup_reason': 'duplicate'})
            if MEMORY_CLEANUP_DELETE_CONFLICTS:
                for row in selected.get('conflicts') or []:
                    for side in ('like', 'dislike'):
                        entries = list((row or {}).get(side) or [])
                        for item in entries[1:]:
                            if self._memory_id(item):
                                delete_items.append({**dict(item), 'cleanup_reason': 'conflict_extra'})

            deduped: List[Dict[str, Any]] = []
            seen_ids = set()
            for item in delete_items:
                mid = self._memory_id(item)
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                deduped.append(item)
            delete_plan = deduped[:MEMORY_CLEANUP_MAX_DELETE]

            deleted: List[Dict[str, Any]] = []
            errors: List[Dict[str, Any]] = []
            should_delete = MEMORY_CLEANUP_ENABLED and not dry_run
            if should_delete:
                for item in delete_plan:
                    mid = self._memory_id(item)
                    result = self.delete_long_term_memory(resolved_user_id, mid)
                    if result.get('ok'):
                        deleted.append({'memory_id': mid, 'content': item.get('content') or item.get('memory') or '', 'reason': item.get('cleanup_reason')})
                    else:
                        errors.append({'memory_id': mid, 'error': result.get('error') or 'delete_failed', 'reason': item.get('cleanup_reason')})

            out = {
                'ok': not errors,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run or not MEMORY_CLEANUP_ENABLED else 'auto_delete',
                'scanned': len(items),
                'candidate_count': len(delete_plan),
                'deleted': len(deleted),
                'deleted_items': deleted,
                'errors': errors,
                'low_value_count': int(selected.get('low_value_count') or 0),
                'duplicate_count': int(selected.get('duplicate_count') or 0),
                'conflict_count': int(selected.get('conflict_count') or 0),
                'candidates': [
                    {
                        'memory_id': self._memory_id(item),
                        'content': str(item.get('content') or item.get('memory') or ''),
                        'reason': item.get('cleanup_reason'),
                    }
                    for item in delete_plan
                ],
                'conflicts': selected.get('conflicts') or [],
                'delete_conflicts': MEMORY_CLEANUP_DELETE_CONFLICTS,
            }
            logger.info(
                'memory cleanup user_id=%s mode=%s scanned=%s candidates=%s deleted=%s low=%s dup=%s conflicts=%s errors=%s',
                resolved_user_id,
                out['mode'],
                out['scanned'],
                out['candidate_count'],
                out['deleted'],
                out['low_value_count'],
                out['duplicate_count'],
                out['conflict_count'],
                len(errors),
            )
            return out
        except Exception as exc:
            logger.exception('memory cleanup failed user_id=%s: %s', resolved_user_id, exc)
            return {
                'ok': False,
                'enabled': MEMORY_CLEANUP_ENABLED,
                'mode': 'dry_run' if dry_run else 'auto_delete',
                'error': str(exc),
                'scanned': 0,
                'deleted': 0,
                'candidates': [],
            }

    @staticmethod
    def _flatten_memory_text(items: Any) -> List[str]:
        flat: List[str] = []
        if not items:
            return flat
        if isinstance(items, dict):
            text = items.get('content') or items.get('text') or items.get('memory')
            if text:
                flat.append(str(text))
            for part in items.get('short_term', []) or []:
                flat.extend(ChatGraph._flatten_memory_text(part))
            for part in items.get('long_term', []) or []:
                flat.extend(ChatGraph._flatten_memory_text(part))
            summary = items.get('summary')
            if summary:
                flat.append(str(summary))
            return [x for x in flat if x]
        if isinstance(items, list):
            for item in items:
                flat.extend(ChatGraph._flatten_memory_text(item))
            return [x for x in flat if x]
        text = str(items).strip()
        if text:
            flat.append(text)
        return flat

    @staticmethod
    def _normalize_memory_hits(items: Any) -> List[Dict[str, Any]]:
        hits: List[Dict[str, Any]] = []
        if not items:
            return hits
        if isinstance(items, dict):
            if items.get('content') or items.get('memory') or items.get('text'):
                metadata = dict(items.get('metadata') or {})
                hits.append(
                    {
                        'id': str(items.get('id') or items.get('memory_id') or ''),
                        'memory_id': str(items.get('memory_id') or items.get('id') or ''),
                        'content': str(items.get('content') or items.get('memory') or items.get('text') or ''),
                        'memory_type': str(items.get('memory_type') or 'other'),
                        'score': float(items.get('score') or 0.0),
                        'metadata': metadata,
                        'created_at': str(items.get('created_at') or ''),
                        'updated_at': str(items.get('updated_at') or ''),
                        'conflict': bool(items.get('conflict') or metadata.get('conflict')),
                    }
                )
            for row in items.get('long_term', []) or []:
                hits.extend(ChatGraph._normalize_memory_hits(row))
            return hits
        if isinstance(items, list):
            for row in items:
                hits.extend(ChatGraph._normalize_memory_hits(row))
            return hits
        hits.append({'content': str(items), 'memory_type': 'other', 'score': 0.0, 'metadata': {}, 'created_at': ''})
        return hits

    def _write_memory_maybe_async(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """mem0 写入：可选后台线程（MEM0_WRITE_ASYNC），避免阻塞响应尾部。"""
        logger.info(
            'memory write request session=%s backend=%s user_text=%s assistant_text=%s',
            session_id,
            self._memory_backend_mode,
            str(user_text or '')[:300],
            str(assistant_text or '')[:300],
        )
        if MEM0_WRITE_ASYNC:

            def _run() -> None:
                try:
                    result = self._mem0.write_memory(session_id, user_text, assistant_text, context=context or {})
                    logger.info(
                        'memory write done session=%s backend=%s ok=%s written=%s errors=%s',
                        session_id,
                        self._memory_backend_mode,
                        bool((result or {}).get('ok', True)),
                        (result or {}).get('written', 0),
                        len((result or {}).get('errors', []) or []),
                    )
                except Exception as e:
                    logger.exception('mem0 async write failed session=%s: %s', session_id, e)

            threading.Thread(target=_run, daemon=True).start()
        else:
            try:
                result = self._mem0.write_memory(session_id, user_text, assistant_text, context=context or {})
                logger.info(
                    'memory write done session=%s backend=%s ok=%s written=%s errors=%s',
                    session_id,
                    self._memory_backend_mode,
                    bool((result or {}).get('ok', True)),
                    (result or {}).get('written', 0),
                    len((result or {}).get('errors', []) or []),
                )
            except Exception as e:
                logger.exception('mem0 write failed session=%s: %s', session_id, e)

    def _node_timed(self, name: str, fn, state: ChatState) -> ChatState:
        """包装图节点：记录该节点 wall time（毫秒），经 operator.add 合并。"""
        t0 = time.perf_counter()
        out = fn(state)
        chunk = timing_chunk(name, t0)
        return {**_strip_node_timings(dict(out)), 'node_timings': chunk}

    def _build_graph(self):
        """编译 FastAPI 主服务实际运行的 final ReACT LangGraph。

        旧图曾固定执行 intent_slot -> memory_retriever -> tool_router ->
        action -> mcp_content -> llm_decision_hub。现在主服务先进入统一
        llm_decision_center，由该节点一次性给出结构化决策，再按需进入
        clarification、memory、tool、高风险或回复分支。
        """
        workflow = StateGraph(ChatState)

        workflow.add_node('asr', lambda s: self._node_timed('asr', self._asr_node, s))
        workflow.add_node('dialect_normalizer', lambda s: self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        workflow.add_node('emotion', lambda s: self._node_timed('emotion', self._emotion_node, s))
        workflow.add_node('units', lambda s: self._node_timed('units', self._units_node, s))
        workflow.add_node('llm_decision_center', lambda s: self._node_timed('llm_decision_center', self._llm_decision_center_node, s))
        workflow.add_node('completeness_judge', lambda s: self._node_timed('completeness_judge', self._completeness_judge_node, s))
        workflow.add_node('clarification', lambda s: self._node_timed('clarification', self._clarify_node, s))
        workflow.add_node('memory_need_judge', lambda s: self._node_timed('memory_need_judge', self._memory_need_judge_node, s))
        workflow.add_node('memory_retriever', lambda s: self._node_timed('memory_retriever', self._memory_retriever_node, s))
        workflow.add_node('memory_result_injection', lambda s: self._node_timed('memory_result_injection', self._memory_result_injection_node, s))
        workflow.add_node('external_tool_need_judge', lambda s: self._node_timed('external_tool_need_judge', self._external_tool_need_judge_node, s))
        workflow.add_node('tool_router', lambda s: self._node_timed('tool_router', self._tool_router_node, s))
        workflow.add_node('tool_type_judge', lambda s: self._node_timed('tool_type_judge', self._tool_type_judge_node, s))
        workflow.add_node('mcp_content', lambda s: self._node_timed('mcp_content', self._mcp_content_node, s))
        workflow.add_node('tavily_search', lambda s: self._node_timed('tavily_search', self._tavily_search_node, s))
        workflow.add_node('action', lambda s: self._node_timed('action', self._action_node, s))
        workflow.add_node('tool_result_injection', lambda s: self._node_timed('tool_result_injection', self._tool_result_injection_node, s))
        workflow.add_node('high_risk_judge', lambda s: self._node_timed('high_risk_judge', self._high_risk_judge_node, s))
        workflow.add_node('high_risk_intervention', lambda s: self._node_timed('high_risk_intervention', self._high_risk_node, s))
        workflow.add_node('response_generator', lambda s: self._node_timed('response_generator', self._response_generator_node, s))
        workflow.add_node('memory_writer', lambda s: self._node_timed('memory_writer', self._memory_writer_node, s))
        workflow.add_node('memory_cleanup', lambda s: self._node_timed('memory_cleanup', self._memory_cleanup_node, s))

        workflow.set_entry_point('asr')
        workflow.add_edge('asr', 'dialect_normalizer')
        workflow.add_edge('dialect_normalizer', 'emotion')
        workflow.add_edge('emotion', 'units')
        workflow.add_edge('units', 'llm_decision_center')

        workflow.add_conditional_edges(
            'llm_decision_center',
            self._route_after_decision_center,
            {'high_risk': 'high_risk_judge', 'continue': 'completeness_judge'},
        )
        workflow.add_conditional_edges(
            'completeness_judge',
            self._route_after_completeness,
            {'clarify': 'clarification', 'complete': 'memory_need_judge'},
        )
        workflow.add_edge('clarification', 'memory_writer')
        workflow.add_conditional_edges(
            'memory_need_judge',
            self._route_after_memory_need,
            {'retrieve_memory': 'memory_retriever', 'skip_memory': 'external_tool_need_judge'},
        )
        workflow.add_edge('memory_retriever', 'memory_result_injection')
        workflow.add_edge('memory_result_injection', 'llm_decision_center')
        workflow.add_conditional_edges(
            'external_tool_need_judge',
            self._route_after_tool_need,
            {'use_tool': 'tool_router', 'skip_tool': 'high_risk_judge'},
        )
        workflow.add_edge('tool_router', 'tool_type_judge')
        workflow.add_conditional_edges(
            'tool_type_judge',
            self._route_after_tool_type,
            {
                'mcp_content': 'mcp_content',
                'tavily_search': 'tavily_search',
                'action_executor': 'action',
                'none': 'high_risk_judge',
            },
        )
        workflow.add_edge('action', 'mcp_content')
        workflow.add_edge('mcp_content', 'tool_result_injection')
        workflow.add_edge('tavily_search', 'tool_result_injection')
        workflow.add_edge('tool_result_injection', 'llm_decision_center')
        workflow.add_conditional_edges(
            'high_risk_judge',
            self._route_high_risk,
            {'high_risk': 'high_risk_intervention', 'normal': 'response_generator'},
        )
        workflow.add_edge('high_risk_intervention', 'response_generator')
        workflow.add_edge('response_generator', 'memory_writer')
        workflow.add_edge('memory_writer', 'memory_cleanup')
        workflow.add_edge('memory_cleanup', END)

        return workflow.compile()

    def _append_react_trace(self, state: ChatState, step: str, **payload: Any) -> None:
        trace = list(state.get('react_trace') or [])
        trace.append({'step': step, **payload})
        state['react_trace'] = trace[-60:]

    def _asr_node(self, state: ChatState) -> ChatState:
        """文本接口 ASR 直通；音频接口已在 /api/chat/audio 中完成 ASR。"""
        text = state.get('user_text', '')
        state.setdefault('raw_user_input', text)
        state['asr_text'] = state.get('asr_text') or text
        return state

    @staticmethod
    def _detect_high_risk(state: ChatState, text: str) -> Tuple[bool, str]:
        joined = ' '.join(
            [
                text or '',
                str(state.get('raw_text') or ''),
                str(state.get('raw_user_input') or ''),
                json.dumps(state.get('units_result') or {}, ensure_ascii=False),
                json.dumps(state.get('sensor_risk_context') or {}, ensure_ascii=False),
            ]
        )
        for keyword in (
            '胸口很闷',
            '胸口闷',
            '胸口痛',
            '胸口疼',
            '喘不过气',
            '喘不上气',
            '呼吸困难',
            '摔倒',
            '站不起来',
            '头晕得厉害',
            '失去意识',
            '不想活了',
            '想自杀',
            '救命',
            '心率异常',
            '呼吸异常',
            '体温异常',
        ):
            if keyword in joined:
                return True, f'text_keyword:{keyword}'
        risk = str(state.get('risk_level') or '').lower()
        if risk in {'high', 'critical', 'emergency'}:
            return True, f'state_risk:{risk}'
        sensor_risk = str((((state.get('sensor_risk_context') or {}).get('final_sensor_risk') or {}).get('risk_level')) or '').lower()
        if sensor_risk in {'high', 'critical', 'emergency'}:
            return True, f'units_risk:{sensor_risk}'
        for alert in state.get('units_alerts') or []:
            severity = str((alert or {}).get('severity') if isinstance(alert, dict) else alert).lower()
            if severity in {'high', 'critical', 'emergency'} or 'critical' in severity:
                return True, 'units_alerts:high'
        return False, ''

    @staticmethod
    def _should_retrieve_memory(text: str) -> bool:
        return _looks_like_self_memory_lookup(text or '') or any(
            hint in (text or '')
            for hint in (
                '你还记得',
                '你记得',
                '我之前说过',
                '之前说过',
                '上次',
                '按上次',
                '按之前',
                '之前那个',
                '我的药',
                '我的习惯',
                '我喜欢什么',
                '我喜欢的',
                '我家属',
                '我家人',
                '我的历史',
                '继续之前',
            )
        )

    @staticmethod
    def _should_use_external_tool(text: str, state: ChatState) -> bool:
        t = text or ''
        if looks_like_reminder_tool_request is not None and looks_like_reminder_tool_request(t):
            return True
        if canonicalize_intent(state.get('intent', 'chat')) == 'reminder_create':
            return True
        if (
            any(hint in t for hint in ('出门', '外出', '散步'))
            and any(hint in t for hint in ('适合', '能不能', '要不要', '方便不方便'))
            and any(hint in t for hint in ('今天', '明天', '天气', '现在'))
        ):
            return True
        if any(
            hint in t
            for hint in (
                '今年',
                '去年',
                '最近',
                '最新',
                '今天新闻',
                '冠军',
                '比赛',
                '排名',
                '政策',
                '附近',
                '医院',
                '开门',
                '营业',
                '天气',
                '气温',
                '空气质量',
                '斯诺克',
                '世锦赛',
                '澳网',
                '防诈骗',
                '反诈',
                '故事',
                '笑话',
                '音乐',
                '健康科普',
                '提醒我',
                '通知家属',
                '播放',
            )
        ):
            return True
        return bool(state.get('should_execute_action') or state.get('is_action_request'))

    @staticmethod
    def _build_tool_hint(text: str, state: ChatState) -> str:
        t = text or ''
        if looks_like_reminder_tool_request is not None and looks_like_reminder_tool_request(t):
            return 'action_executor'
        if canonicalize_intent(state.get('intent', 'chat')) == 'reminder_create':
            return 'action_executor'
        if any(k in t for k in ('提醒我', '通知家属', '播放', '联系家属')):
            return 'action_executor'
        if any(k in t for k in ('防诈骗', '反诈', '故事', '笑话', '音乐', '健康科普', '天气', '空气质量', '附近')):
            return 'mcp_content'
        if any(k in t for k in ('今年', '去年', '最近', '最新', '冠军', '比赛', '排名', '政策', '新闻', '斯诺克', '世锦赛', '澳网')):
            return 'tavily_search'
        return ''

    @staticmethod
    def _build_response_plan(next_action: str) -> str:
        return {
            'high_risk': '立即进入高风险干预，先安抚，再提示联系家属/护理中心或120。',
            'clarify': '提出一个必要且简短的澄清问题，等待用户补充。',
            'retrieve_memory': '先检索用户相关记忆并回填，再回到决策中心。',
            'use_tool': '先调用外部工具并回填结果，再回到决策中心。',
            'respond': '结合文本、情绪、UniTS、记忆和工具结果生成最终回复。',
        }.get(next_action, '生成最终回复。')

    def _llm_decision_center_node(self, state: ChatState) -> ChatState:
        """final ReACT 统一决策中心。

        当前实现复用已有结构化意图槽位能力作为决策中心内部能力；图上不再把
        intent_slot 作为固定前置节点。该节点一次性写出完整性、记忆、工具、
        风险和下一步动作，失败时走规则 fallback。
        """
        if not state.get('intent_result_after_validation'):
            try:
                state = self._intent_slot_node(state)
            except Exception as exc:
                logger.exception('llm_decision_center intent fallback session=%s err=%s', state.get('session_id'), exc)
                state.setdefault('errors', []).append({'step': 'llm_decision_center.intent_slot', 'error': str(exc)})
                state['intent'] = 'chat'
                state['slots'] = {}
                state['missing_slots'] = []
                state['need_clarification'] = False
        text = state.get('normalized_text') or state.get('user_text') or ''
        memory_rounds = int(state.get('memory_rounds') or 0)
        tool_rounds = int(state.get('tool_rounds') or 0)
        high_risk, risk_reason = self._detect_high_risk(state, text)
        if high_risk:
            state['risk_level'] = 'high'
            state['risk_reason'] = risk_reason
            state['high_risk_intervention'] = True
        elif not state.get('risk_level') or state.get('risk_level') == 'low':
            state['risk_level'] = 'normal'
        is_complete = not bool(state.get('missing_slots') or state.get('need_clarification'))
        reminder_requested = bool(
            looks_like_reminder_tool_request is not None
            and looks_like_reminder_tool_request(text)
        )
        if reminder_requested or canonicalize_intent(state.get('intent', 'chat')) == 'reminder_create':
            is_complete = True
            state['missing_slots'] = []
            state['need_clarification'] = False
        retrieved_state = state.get('memory_retrieved')
        memory_already_injected = bool(
            state.get('memory_results')
            or (isinstance(retrieved_state, dict) and bool(retrieved_state) and not retrieved_state.get('skipped'))
        )
        tool_already_injected = bool(state.get('tool_results') or state.get('mcp_result') or state.get('search_context'))
        stopped_by_round_limit = ''
        need_memory = False
        need_tool = False
        if not high_risk and is_complete and self._should_retrieve_memory(text):
            if memory_rounds < REACT_MAX_MEMORY_ROUNDS and not memory_already_injected:
                need_memory = True
            elif not memory_already_injected:
                stopped_by_round_limit = 'memory'
        if not high_risk and is_complete and not need_memory and not self._should_retrieve_memory(text) and self._should_use_external_tool(text, state):
            if tool_rounds < REACT_MAX_TOOL_ROUNDS and not tool_already_injected:
                need_tool = True
            elif not tool_already_injected:
                stopped_by_round_limit = 'tool'
        if high_risk:
            next_action = 'high_risk'
        elif not is_complete:
            next_action = 'clarify'
        elif need_memory:
            next_action = 'retrieve_memory'
        elif need_tool:
            next_action = 'use_tool'
        else:
            next_action = 'respond'

        decision = {
            'normalized_text': text,
            'intent': state.get('intent', 'chat'),
            'slots': state.get('slots', {}),
            'is_complete': is_complete,
            'clarification_question': state.get('clarification_question', ''),
            'need_memory': need_memory,
            'memory_query': text if need_memory else state.get('memory_query', ''),
            'need_tool': need_tool,
            'tool_hint': self._build_tool_hint(text, state),
            'tool_type': state.get('tool_type', ''),
            'tool_query': text if need_tool else state.get('tool_query', ''),
            'risk_level': state.get('risk_level', 'normal'),
            'risk_reason': state.get('risk_reason', ''),
            'next_action': next_action,
            'response_plan': self._build_response_plan(next_action),
            'memory_rounds': memory_rounds,
            'tool_rounds': tool_rounds,
        }
        if stopped_by_round_limit:
            decision['stopped_by_round_limit'] = stopped_by_round_limit
        state['decision_result'] = decision
        state['is_complete'] = is_complete
        state['need_memory'] = need_memory
        state['memory_query'] = decision['memory_query']
        state['need_tool'] = need_tool
        state['response_plan'] = decision['response_plan']
        state['flow_version'] = 'final_react'
        state['final_react_enabled'] = True
        state['graph_source'] = 'cognitive_module.main.ChatGraph'
        self._append_react_trace(
            state,
            'llm_decision_center',
            next_action=next_action,
            is_complete=is_complete,
            need_memory=need_memory,
            need_tool=need_tool,
            risk_level=state.get('risk_level', 'normal'),
            stopped_by_round_limit=stopped_by_round_limit,
        )
        logger.info(
            'final_react llm_decision_center session=%s graph=%s decision=%s',
            state.get('session_id'),
            state.get('graph_source'),
            json.dumps(decision, ensure_ascii=False),
        )
        return state

    def _completeness_judge_node(self, state: ChatState) -> ChatState:
        state['is_complete'] = bool((state.get('decision_result') or {}).get('is_complete', state.get('is_complete', True)))
        self._append_react_trace(state, 'completeness_judge', is_complete=state['is_complete'])
        return state

    def _memory_need_judge_node(self, state: ChatState) -> ChatState:
        need = bool((state.get('decision_result') or {}).get('need_memory') and int(state.get('memory_rounds') or 0) < REACT_MAX_MEMORY_ROUNDS)
        state['need_memory'] = need
        if not need and (state.get('decision_result') or {}).get('need_memory'):
            self._append_react_trace(state, 'memory_need_judge', need_memory=False, stopped_by_round_limit=True)
        else:
            self._append_react_trace(state, 'memory_need_judge', need_memory=need, memory_query=state.get('memory_query', ''))
        return state

    def _memory_result_injection_node(self, state: ChatState) -> ChatState:
        retrieved = state.get('memory_retrieved') if isinstance(state.get('memory_retrieved'), dict) else {}
        results = state.get('memory_results') or {
            'ok': True,
            'items': retrieved.get('memory_context') or retrieved.get('long_term') or [],
            'summary': retrieved.get('summary') or '',
        }
        state['memory_results'] = results
        state['need_memory'] = False
        self._append_react_trace(
            state,
            'memory_result_injection',
            status='ok' if results.get('ok', True) else 'failed',
            result_count=len(results.get('items') or []),
        )
        return state

    def _external_tool_need_judge_node(self, state: ChatState) -> ChatState:
        need = bool((state.get('decision_result') or {}).get('need_tool') and int(state.get('tool_rounds') or 0) < REACT_MAX_TOOL_ROUNDS)
        state['need_tool'] = need
        state['need_external_search'] = need
        if not need and (state.get('decision_result') or {}).get('need_tool'):
            self._append_react_trace(state, 'external_tool_need_judge', need_tool=False, stopped_by_round_limit=True)
        else:
            self._append_react_trace(state, 'external_tool_need_judge', need_tool=need)
        return state

    def _tool_type_judge_node(self, state: ChatState) -> ChatState:
        self._append_react_trace(state, 'tool_type_judge', tool_type=state.get('tool_type', 'none'))
        return state

    def _llm_research_decision(
        self,
        question: str,
        facts: Mapping[str, Any],
        evidence_items: List[Mapping[str, Any]],
        step_index: int,
        previous_queries: List[str],
    ) -> Dict[str, Any]:
        evidence = _evidence_text(evidence_items, max_chars=5000)
        prompt = (
            '你是检索代理的证据判断器。只能依据 evidence 判断，不要使用外部常识。\n'
            '请只输出一行 JSON，不要 Markdown。\n'
            '字段：can_answer(bool), answer(str), resolved_facts(object), missing_facts(array), next_query(str), confidence(high|medium|low)。\n'
            '如果证据不足以回答，can_answer=false，并给出下一条最有价值的搜索 query。\n'
            f'用户问题: {question}\n'
            f'已解析事实: {json.dumps(dict(facts or {}), ensure_ascii=False)}\n'
            f'已搜索 query: {json.dumps(previous_queries, ensure_ascii=False)}\n'
            f'当前步数: {step_index}/{REACT_MAX_RESEARCH_STEPS}\n'
            f'evidence:\n{evidence or "无"}\n'
        )
        try:
            raw, _meta = call_llm_with_retry(prompt, retries=1, interval_s=0)
        except Exception as exc:
            return {'error': str(exc)}
        obj = _json_object_from_llm_text(raw)
        return obj or {'raw': raw[:300]}

    def _run_iterative_research(self, state: ChatState, query: str) -> Dict[str, Any]:
        question = str(state.get('user_text') or query or '').strip()
        session_id = state.get('session_id', '')
        research_trace: List[Dict[str, Any]] = []
        evidence_items: List[Dict[str, Any]] = []
        resolved_facts: Dict[str, Any] = {}
        previous_queries: List[str] = []
        merged_payload: Dict[str, Any] = {
            'ok': False,
            'provider': 'tavily',
            'query': query,
            'queries': [],
            'answer': '',
            'results': [],
            'error': None,
            'elapsed_ms': 0,
        }
        next_query = _next_research_query(question, resolved_facts, _missing_required_facts(question, resolved_facts), []) or query
        stopped_by = ''
        answerability: Dict[str, Any] = {}

        for step_index in range(1, REACT_MAX_RESEARCH_STEPS + 1):
            next_query = str(next_query or '').strip()
            if not next_query:
                stopped_by = 'no_next_query'
                break
            if next_query in previous_queries:
                next_query = _next_research_query(question, resolved_facts, _missing_required_facts(question, resolved_facts), previous_queries)
                if not next_query:
                    stopped_by = 'duplicate_query'
                    break
            previous_queries.append(next_query)
            result = tavily_search(next_query, session_id, question, max_results=TAVILY_MAX_RESULTS)
            if step_index == 1:
                merged_payload = dict(result or {})
                merged_payload['queries'] = list(previous_queries)
            else:
                merged_payload = self._merge_research_payload(merged_payload, result, previous_queries)
            step_evidence = _research_evidence_items(result, next_query, limit=TAVILY_MAX_RESULTS)
            evidence_items.extend(step_evidence)
            resolved_facts = _extract_research_facts(question, evidence_items, resolved_facts)
            answerability = _research_answerability(question, resolved_facts, evidence_items)

            llm_decision = self._llm_research_decision(question, resolved_facts, evidence_items, step_index, previous_queries)
            llm_facts = llm_decision.get('resolved_facts') if isinstance(llm_decision.get('resolved_facts'), dict) else {}
            for k, v in llm_facts.items():
                if v and k not in resolved_facts and _is_supported_value(v, evidence_items):
                    resolved_facts[k] = v
            missing_after_llm = _missing_required_facts(question, resolved_facts)
            if isinstance(llm_decision.get('answer'), str) and llm_decision.get('can_answer') is True and not missing_after_llm:
                resolved_facts['final_answer'] = str(llm_decision.get('answer') or '').strip()
                answerability = _research_answerability(question, resolved_facts, evidence_items)
                answerability['can_answer'] = True
                answerability['answer'] = resolved_facts['final_answer']
                answerability['confidence'] = str(llm_decision.get('confidence') or answerability.get('confidence') or 'medium')
                answerability['missing_facts'] = []
            missing = list(answerability.get('missing_facts') or _missing_required_facts(question, resolved_facts))
            research_trace.append(
                {
                    'step_index': step_index,
                    'query': next_query,
                    'status': 'ok' if result.get('ok') else 'failed',
                    'result_count': len(result.get('results') or []),
                    'evidence_count': len(step_evidence),
                    'resolved_facts': dict(resolved_facts),
                    'missing_facts': missing,
                    'can_answer': bool(answerability.get('can_answer')),
                    'next_query': str(llm_decision.get('next_query') or ''),
                    'error': result.get('error') or '',
                }
            )
            if answerability.get('can_answer'):
                stopped_by = 'answerable'
                break
            if not result.get('ok') and not step_evidence:
                stopped_by = 'search_failed'
                break
            llm_next = str(llm_decision.get('next_query') or '').strip()
            next_query = llm_next or _next_research_query(question, resolved_facts, missing, previous_queries)
            if step_index >= REACT_MAX_RESEARCH_STEPS:
                stopped_by = 'max_research_steps'

        if not answerability:
            answerability = _research_answerability(question, resolved_facts, evidence_items, stopped_by=stopped_by)
        answerability['stopped_by'] = stopped_by or answerability.get('stopped_by') or ''
        merged_payload['queries'] = list(previous_queries)
        merged_payload['ok'] = bool((merged_payload.get('ok') and (merged_payload.get('answer') or merged_payload.get('results'))) or evidence_items)
        return {
            'payload': merged_payload,
            'research_trace': research_trace,
            'evidence_items': evidence_items,
            'resolved_facts': resolved_facts,
            'answerability': answerability,
            'missing_facts': list(answerability.get('missing_facts') or _missing_required_facts(question, resolved_facts)),
        }

    @staticmethod
    def _merge_research_payload(base: Mapping[str, Any], extra: Mapping[str, Any], queries: List[str]) -> Dict[str, Any]:
        merged = dict(base or {})
        answers = [str(merged.get('answer') or '').strip(), str(extra.get('answer') or '').strip()]
        merged['answer'] = '\n'.join([a for a in answers if a])
        seen: set = set()
        rows: List[Dict[str, Any]] = []
        for item in list(merged.get('results') or []) + list(extra.get('results') or []):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get('url') or item.get('title') or item.get('content') or '')[:180]
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(item))
        merged['results'] = rows[: max(TAVILY_MAX_RESULTS * REACT_MAX_RESEARCH_STEPS, TAVILY_MAX_RESULTS)]
        merged['ok'] = bool(
            (merged.get('ok') and (merged.get('answer') or merged.get('results')))
            or (extra.get('ok') and (extra.get('answer') or extra.get('results')))
        )
        merged['elapsed_ms'] = int(merged.get('elapsed_ms') or 0) + int(extra.get('elapsed_ms') or 0)
        merged['queries'] = list(queries)
        errors = [str(merged.get('error') or '').strip(), str(extra.get('error') or '').strip()]
        merged['error'] = '; '.join([e for e in errors if e]) or None
        return merged

    def _tavily_search_node(self, state: ChatState) -> ChatState:
        query = str(state.get('tool_query') or state.get('normalized_text') or state.get('user_text') or '').strip()
        research = self._run_iterative_research(state, query)
        result = research['payload']
        context = build_search_context_from_tavily(result)
        answerability = research.get('answerability') or {}
        fact_answer = str(answerability.get('answer') or '').strip() if answerability.get('can_answer') else ''
        structured = {
            'ok': bool(result.get('ok') and (result.get('answer') or result.get('results'))),
            'provider': result.get('provider') or 'tavily',
            'tool_type': 'tavily_search',
            'tool_name': 'tavily.search',
            'query': query,
            'queries': result.get('queries') or [query],
            'answer': str(result.get('answer') or ''),
            'fact_answer': fact_answer,
            'results': _tavily_result_items(result, limit=TAVILY_MAX_RESULTS),
            'preview_text': _search_preview_text(result, limit=2),
            'summary': context,
            'research_trace': research.get('research_trace') or [],
            'evidence_items': research.get('evidence_items') or [],
            'resolved_facts': research.get('resolved_facts') or {},
            'missing_facts': research.get('missing_facts') or [],
            'answerability': answerability,
            'error': result.get('error'),
            'http_status': result.get('http_status'),
            'elapsed_ms': result.get('elapsed_ms', 0),
        }
        state['search_context'] = context
        state['mcp_result'] = structured
        state['tool_results'] = structured
        state['research_trace'] = structured['research_trace']
        state['evidence_items'] = structured['evidence_items']
        state['resolved_facts'] = structured['resolved_facts']
        state['missing_facts'] = structured['missing_facts']
        state['answerability'] = structured['answerability']
        state['external_search_failed'] = not structured['ok']
        self._append_react_trace(
            state,
            'tavily_search',
            status='ok' if structured['ok'] else 'failed',
            query=query,
            queries=structured.get('queries', []),
            result_count=len(structured['results']),
            research_steps=len(structured['research_trace']),
            answerability=answerability.get('stopped_by', ''),
            can_answer=bool(answerability.get('can_answer')),
            error=structured.get('error') or '',
        )
        return state

    def _tool_result_injection_node(self, state: ChatState) -> ChatState:
        state['tool_rounds'] = int(state.get('tool_rounds') or 0) + 1
        state['need_tool'] = False
        state['need_external_search'] = False
        result = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if result.get('summary'):
            if result.get('tool_type') == 'mcp_content':
                state['mcp_context'] = str(result.get('summary') or '')
            else:
                state['search_context'] = str(result.get('summary') or '')
        self._append_react_trace(
            state,
            'tool_result_injection',
            status='ok' if result.get('ok') else 'failed',
            tool_type=result.get('tool_type', state.get('tool_type', 'none')),
        )
        return state

    def _high_risk_judge_node(self, state: ChatState) -> ChatState:
        high_risk, reason = self._detect_high_risk(state, state.get('normalized_text') or state.get('user_text') or '')
        if high_risk:
            state['risk_level'] = 'high'
            state['risk_reason'] = reason or state.get('risk_reason', '')
            state['high_risk_intervention'] = True
        self._append_react_trace(state, 'high_risk_judge', risk_level=state.get('risk_level', 'normal'), reason=state.get('risk_reason', ''))
        return state

    def _route_after_decision_center(self, state: ChatState) -> str:
        return 'high_risk' if (state.get('decision_result') or {}).get('next_action') == 'high_risk' else 'continue'

    def _route_after_completeness(self, state: ChatState) -> str:
        return 'complete' if state.get('is_complete', True) else 'clarify'

    def _route_after_memory_need(self, state: ChatState) -> str:
        return 'retrieve_memory' if state.get('need_memory') else 'skip_memory'

    def _route_after_tool_need(self, state: ChatState) -> str:
        return 'use_tool' if state.get('need_tool') else 'skip_tool'

    def _route_after_tool_type(self, state: ChatState) -> str:
        tool_type = str(state.get('tool_type') or 'none')
        if tool_type in {'mcp_content', 'tavily_search'}:
            return tool_type
        if tool_type == 'action_executor':
            return 'action_executor'
        return 'none'

    def _emotion_node(self, state: ChatState) -> ChatState:
        """写入 state['emotion']：优先使用语音 SenseVoice；纯文本走轻量规则兜底。"""
        preset = (state.get('emotion_preset') or '').strip()
        if preset in ('neutral', 'negative', 'positive', 'curious'):
            state['emotion'] = preset
        else:
            state['emotion'] = _rule_emotion_from_text(state.get('user_text', ''))
        return state

    def _intent_slot_node(self, state: ChatState) -> ChatState:
        """意图 + 槽位：首轮 DashScope 一次结构化；澄清轮 DashScope 槽位补全。"""
        session_id = state.get('session_id', 'default')
        text = state.get('user_text', '')
        turn_id = self._session_turns.get(session_id, 0) + 1
        self._session_turns[session_id] = turn_id
        pending = self._pending_clarifications.get(session_id)
        dialog_context = list(self._session_memory.get(session_id, [])[-6:])

        state['raw_text'] = text
        state['pending_before'] = dict(pending or {})
        state['intent_dialog_context'] = dialog_context
        state['llm_prompt_summary'] = build_prompt_summary(pending, dialog_context)
        state['llm_raw_output'] = ''
        state['intent_result_before_validation'] = {}
        state['intent_result_after_validation'] = {}
        state['schema_validation'] = {}
        state['turn_id'] = turn_id
        state['pending_clarification'] = {}
        state['clarification_debug'] = {}
        state['clarification_resolved'] = False
        state['clarification_cancelled'] = False
        state['clarification_switched_intent'] = False
        state['terminal_response'] = ''
        state['next_node'] = 'memory_retriever'
        state['utterance_type'] = 'unknown'
        state['should_write_memory'] = False
        state['should_execute_action'] = False
        state['requires_clarification'] = False
        state['memory_candidates'] = []

        extracted = None
        try:
            extracted = self._dashscope_intent_slots.extract(
                text,
                raw_user_text=text,
                pending_state=pending,
                dialog_context=dialog_context,
            )
        except TypeError:
            extracted = self._dashscope_intent_slots.extract(text)
        except Exception as exc:
            logger.warning('intent_slot extractor failed session=%s err=%s', session_id, exc)
            extracted = _dashscope_fallback_intent_slots(text)

        result = coerce_intent_detection_result(extracted, text, pending_state=pending, source='dashscope')
        state['llm_raw_output'] = str(result.raw_output or '')
        state['intent_result_before_validation'] = dict(result.before_validation or {})
        state['intent_result_after_validation'] = dict(result.after_validation or result.to_dict())
        state['schema_validation'] = dict(result.schema_validation or {})
        state['clarification_debug'] = dict(result.schema_validation or {})
        if result.normalized_text:
            state['normalized_text'] = result.normalized_text
        state['utterance_type'] = str(result.utterance_type or 'unknown')
        state['intent'] = canonicalize_intent(result.intent)
        state['slots'] = dict(result.slots or {})
        state['missing_slots'] = list(result.missing_slots or [])
        state['memory_candidates'] = list(result.memory_candidates or [])
        state['should_write_memory'] = bool(result.should_write_memory)
        state['should_execute_action'] = bool(result.should_execute_action)
        state['requires_clarification'] = bool(result.requires_clarification)
        state['intent_strength'] = str(getattr(result, 'intent_strength', '') or ('strong' if state['should_execute_action'] else 'soft'))
        state['is_action_request'] = bool(getattr(result, 'is_action_request', state['should_execute_action']))
        state['memory_candidate'] = bool(getattr(result, 'memory_candidate', False))
        state['clarification_question'] = str(result.clarification_question or '')
        state['clarification_resolved'] = not bool(result.missing_slots)
        state['clarification_cancelled'] = state['intent'] == 'cancel'
        state['clarification_switched_intent'] = bool(
            pending
            and state['intent'] != canonicalize_intent(pending.get('intent'))
            and state['utterance_type'] != 'answer'
        )
        state['response'] = state.get('response', '')
        state['pending_clarification'] = {}

        if state['intent'] == 'weather_query' and not state['slots'].get('city') and 'city' in state['missing_slots']:
            residence_city = self._extract_city_from_recent_memory(session_id)
            if residence_city:
                state['slots']['city'] = residence_city
                state['missing_slots'] = [slot for slot in state['missing_slots'] if slot != 'city']
                state['weather_city_source'] = 'memory_residence'
                state['clarification_question'] = ''
                state['clarification_resolved'] = not bool(state['missing_slots'])
                state['intent_result_after_validation']['slots'] = dict(state['slots'])
                state['intent_result_after_validation']['missing_slots'] = list(state['missing_slots'])
        elif state['intent'] == 'weather_query' and state['slots'].get('city') and not state.get('weather_city_source'):
            slot_city = str(state['slots'].get('city') or '').strip()
            if slot_city and slot_city not in str(text or ''):
                residence_city = self._extract_city_from_recent_memory(session_id)
                if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(slot_city):
                    state['weather_city_source'] = 'memory_residence'

        if state['intent'] == 'cancel':
            self._pending_clarifications.pop(session_id, None)
            self._session_turns.pop(session_id, None)
            state['need_clarification'] = False
            state['requires_clarification'] = False
            state['missing_slots'] = []
            state['should_execute_action'] = False
            state['next_node'] = 'memory_retriever'
            state['route'] = ['dialect_normalizer', 'intent_slot', 'memory_retriever', 'tool_router', 'units', 'action_executor', 'mcp_content', 'llm_decision_hub', 'response_generator', 'memory_writer']
            return state

        if state['missing_slots'] and state['intent_strength'] == 'strong':
            question = state['clarification_question'] or self._clarification.make_question(state['intent'], state['missing_slots'])
            state['clarification_question'] = question
            pending_state = _build_pending_clarification_state(
                state['intent'],
                state['slots'],
                state['missing_slots'],
                question,
                turn_id,
            )
            self._pending_clarifications[session_id] = pending_state
            state['pending_clarification'] = dict(pending_state)
            state['next_node'] = 'clarify'
            state['need_clarification'] = True
            state['clarification_debug'] = {
                **state['clarification_debug'],
                'reason': 'missing_required_slots',
                'intent': canonicalize_intent(state['intent']),
                'missing_slots': list(state['missing_slots']),
            }
            state['route'] = ['dialect_normalizer', 'intent_slot', 'clarify']
        else:
            self._pending_clarifications.pop(session_id, None)
            self._session_turns.pop(session_id, None)
            state['next_node'] = 'memory_retriever'
            state['need_clarification'] = False
            state['requires_clarification'] = False
            state['missing_slots'] = []
            state['route'] = ['dialect_normalizer', 'intent_slot', 'memory_retriever', 'tool_router', 'units', 'action_executor', 'mcp_content', 'llm_decision_hub', 'response_generator', 'memory_writer']
        state['clarification_cancelled'] = False
        state['requires_clarification'] = bool(state['missing_slots'])
        return state

    def _route_after_slot(self, state: ChatState) -> str:
        """Updated to support target Mermaid: after intent_slot, go to clarify or memory_retriever (for convergence to llm决策中枢)."""
        if state.get('terminal_response'):
            return 'terminate'
        if state.get('need_clarification', False):
            return 'clarify'
        return 'continue'  # maps to memory_retriever in new graph

    def _route_after_clarify(self, state: ChatState) -> str:
        """End this turn after asking for missing info; the next user reply re-enters intent_slot."""
        if state.get('need_clarification', False):
            return 'wait_user'
        return 'to_hub'

    def _route_high_risk(self, state: ChatState) -> str:
        """Route from llm决策中枢: high risk to M, else normal to response_generator."""
        if state.get('high_risk_intervention', False) or state.get('risk_level') == 'high':
            return 'high_risk'
        return 'normal'

    def _clarify_node(self, state: ChatState) -> ChatState:
        """澄清分支 (F)：支持回路。如果仍缺失槽位，设置 flag 回 D；否则准备进入 llm决策中枢。"""
        q = state.get('clarification_question', '').strip()
        state['response'] = _to_simplified_chinese(q or '为了更准确地帮你，我需要补充一点信息。')
        state['next_node'] = 'END'
        # For loop support in Mermaid (F --> D)
        if state.get('missing_slots'):
            state['need_clarification'] = True
        else:
            state['need_clarification'] = False
        return state

    def _dialect_normalizer_node(self, state: ChatState) -> ChatState:
        """C: 方言归一化 + 口语修正 (called from API or as node)."""
        text = state.get('user_text', '')
        state['normalized_text'] = normalize_asr_text(text)
        return state

    def _memory_retriever_node(self, state: ChatState) -> ChatState:
        """E: memory_retriever as an optional ReACT capability.

        The old graph always retrieved memory after slot completion. The final
        ReACT flow keeps the node in the graph but makes it a no-op unless the
        decision signals a personal/history dependent turn.
        """
        session_id = state['session_id']
        query = state.get('normalized_text') or state.get('user_text', '')
        short_memory = self._session_memory.get(session_id, [])
        high_risk_words = ['救命', '胸口剧痛', '胸口很痛', '胸口闷', '呼吸困难', '喘不过气', '喘不上气', '晕倒', '摔倒', '失去意识', '不想活了', '想自杀']
        need_memory = bool(
            state.get('need_memory')
            or state.get('intent') == 'memory_query'
            or _looks_like_self_memory_lookup(query)
            or any(k in query for k in ('你还记得', '你记得', '我之前说过', '上次', '按之前', '之前那个', '我的药', '我的习惯', '我喜欢什么音乐'))
        )
        if any(k in query for k in high_risk_words):
            need_memory = False
        state['need_memory'] = need_memory
        state['memory_query'] = query if need_memory else ''
        if not need_memory:
            state['memory_retrieved'] = {
                'long_term': [],
                'short_term': [],
                'memory_context': [],
                'conflicts': [],
                'summary': '本轮 ReACT 决策不需要记忆检索。',
                'skipped': True,
            }
            state['memory_context'] = []
            state['memory'] = []
            logger.info('memory retrieve skipped by ReACT session=%s query=%s', session_id, str(query or '')[:200])
            return state
        logger.info(
            'memory retrieve request session=%s backend=%s query=%s short_term=%s',
            session_id,
            self._memory_backend_mode,
            str(query or '')[:300],
            len(short_memory),
        )
        try:
            if hasattr(self._mem0, 'search_memory'):
                long_term = self._normalize_memory_hits(
                    self._mem0.search_memory(query, limit=self._memory_top_k, user_id=session_id)
                )
            else:
                long_term = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, query, top_k=self._memory_top_k))
        except Exception as exc:
            logger.exception('memory retrieve failed session=%s query=%s err=%s', session_id, query, exc)
            state['memory_rounds'] = int(state.get('memory_rounds') or 0) + 1
            state['memory_retrieved'] = {
                'long_term': [],
                'short_term': list(short_memory[-6:]),
                'memory_context': [],
                'conflicts': [],
                'summary': '记忆检索暂时不可用。',
                'error': str(exc),
            }
            state['memory_context'] = []
            state['memory'] = []
            state['memory_results'] = {'ok': False, 'query': query, 'items': [], 'summary': '', 'error': str(exc)}
            state.setdefault('errors', []).append({'step': 'memory_retriever', 'error': str(exc)})
            self._append_react_trace(state, 'memory_retriever', query=query, status='failed')
            return state
        memory_context = []
        conflicts = []
        for item in long_term:
            metadata = dict(item.get('metadata') or {})
            context_item = {
                'memory_id': str(item.get('memory_id') or item.get('id') or ''),
                'memory_text': str(item.get('content') or ''),
                'text': str(item.get('content') or ''),
                'type': str(item.get('memory_type') or metadata.get('memory_type') or 'other'),
                'score': float(item.get('score') or 0.0),
                'metadata': metadata,
                'created_at': str(item.get('created_at') or ''),
                'updated_at': str(item.get('updated_at') or ''),
                'conflict': bool(item.get('conflict') or metadata.get('conflict')),
            }
            memory_context.append(context_item)
            if context_item['conflict']:
                conflicts.append(context_item)
        short_term = list(short_memory[-6:])
        summary_bits = [item['content'] for item in long_term[:3] if item.get('content')]
        if conflicts:
            summary_bits.insert(0, f"检测到{len(conflicts)}条可能冲突记忆。")
        if short_term:
            summary_bits.append(f"最近对话共有{len(short_term)}条短期记忆。")
        summary = '；'.join(summary_bits) if summary_bits else '暂无长期记忆命中。'
        memory_retrieved = {
            'long_term': long_term,
            'short_term': short_term,
            'memory_context': memory_context,
            'conflicts': conflicts,
            'summary': summary,
        }
        state['memory_retrieved'] = memory_retrieved
        state['memory_context'] = memory_context
        state['memory_conflicts'] = conflicts
        state['memory'] = self._flatten_memory_text(memory_retrieved)
        write_memory_retrieval_log(
            session_id,
            'memory_retriever',
            query,
            [item.get('memory_text') or item.get('content') or '' for item in memory_context],
            short_term,
        )
        logger.info(
            'memory retrieve done session=%s backend=%s long_term=%s summary=%s memory_retrieved=%s',
            session_id,
            self._memory_backend_mode,
            len(long_term),
            summary,
            json.dumps(memory_retrieved, ensure_ascii=False),
        )
        state['memory_rounds'] = int(state.get('memory_rounds') or 0) + 1
        state['memory_results'] = {
            'ok': True,
            'query': query,
            'items': memory_context,
            'summary': summary,
            'conflicts': conflicts,
        }
        self._append_react_trace(state, 'memory_retriever', query=query, result_count=len(long_term), status='ok')
        return state

    def _tool_router_node(self, state: ChatState) -> ChatState:
        """final ReACT 工具路由：只在决策中心要求 use_tool 后执行。"""
        text_for_risk = state.get('normalized_text') or state.get('user_text', '')
        high_risk_words = ['救命', '胸口剧痛', '胸口很痛', '胸口闷', '呼吸困难', '喘不过气', '喘不上气', '晕倒', '摔倒', '失去意识', '不想活了', '想自杀']
        sensor_risk = str((((state.get('sensor_risk_context') or {}).get('final_sensor_risk') or {}).get('risk_level')) or '').lower()
        units_high = sensor_risk in {'high', 'critical', 'emergency'} or any(
            str((item or {}).get('severity', '')).lower() in {'high', 'critical'} if isinstance(item, dict) else 'critical' in str(item).lower()
            for item in (state.get('units_alerts') or [])
        )
        if any(k in text_for_risk for k in high_risk_words) or units_high:
            decision = {
                'need_external_search': False,
                'tool_needed': 'none',
                'search_query': '',
                'reason': 'high_risk_priority_skip_tools',
                'append_time_context': False,
                'max_results': TAVILY_MAX_RESULTS,
                'intent': canonicalize_intent(state.get('intent', 'chat')),
            }
            state['high_risk_intervention'] = True
            state['risk_level'] = 'high'
        else:
            react_decision = state.get('decision_result') if isinstance(state.get('decision_result'), dict) else {}
            hint = str(react_decision.get('tool_hint') or self._build_tool_hint(text_for_risk, state))
            tool_slots = state.get('slots', {}) if isinstance(state.get('slots'), dict) else {}
            default_weather_city = self._default_city
            if canonicalize_intent(state.get('intent', 'chat')) == 'weather_query':
                session_id = str(state.get('session_id') or 'default')
                slot_city = str(tool_slots.get('city') or tool_slots.get('location') or '').strip()
                if not slot_city:
                    default_weather_city = self._resolve_default_weather_city(session_id)
                elif not state.get('weather_city_source') and slot_city not in str(state.get('user_text') or ''):
                    residence_city = self._extract_city_from_recent_memory(session_id)
                    if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(slot_city):
                        state['weather_city_source'] = 'memory_residence'
            decision = build_search_decision(
                state.get('intent', 'chat'),
                tool_slots,
                state.get('user_text', ''),
                state.get('normalized_text', ''),
                default_city=default_weather_city,
            )
            if hint == 'action_executor':
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'action_executor',
                        'search_query': text_for_risk,
                        'reason': 'react_action_request',
                        'append_time_context': False,
                    }
                )
            elif hint == 'mcp_content':
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'mcp_content',
                        'search_query': text_for_risk,
                        'reason': 'react_mcp_content_request',
                        'append_time_context': False,
                    }
                )
            elif hint == 'tavily_search':
                decision.update(
                    {
                        'need_external_search': True,
                        'tool_needed': 'tavily_search',
                        'search_query': text_for_risk,
                        'reason': 'react_tavily_request',
                        'append_time_context': True,
                    }
                )
        state['tool_router_decision'] = decision
        state['need_external_search'] = bool(decision.get('need_external_search'))
        state['need_tool'] = bool(decision.get('need_external_search'))
        state['tool_needed'] = str(decision.get('tool_needed') or 'none')
        state['tool_type'] = 'tavily_search' if state['tool_needed'] == 'tavily_search' else ('mcp_content' if state['tool_needed'] in {'mcp_content', 'weather_lookup'} or state['tool_needed'].startswith('content.') else ('action_executor' if state['tool_needed'] == 'action_executor' else 'none'))
        state['tool_name'] = state['tool_needed']
        state['tool_query'] = str(decision.get('search_query') or '')
        state['external_search_failed'] = False
        self._append_react_trace(state, 'tool_router', tool_type=state.get('tool_type'), query=state.get('tool_query'), reason=decision.get('reason'))
        route = list(state.get('route') or [])
        if 'tool_router' not in route:
            insert_at = route.index('memory_retriever') + 1 if 'memory_retriever' in route else len(route)
            route.insert(insert_at, 'tool_router')
            state['route'] = route
        return state

    def _memory_writer_node(self, state: ChatState) -> ChatState:
        """显式长期记忆写入节点：只在最终回复生成后写入候选记忆，不再生成最终回复。"""
        session_id = state['session_id']
        user_text = state.get('user_text', '')
        short_memory = self._session_memory.setdefault(session_id, [])
        if 'memory_writer' not in list(state.get('route') or []):
            state['route'] = list(state.get('route') or []) + ['memory_writer']
        candidates = list(state.get('memory_candidates') or [])
        logger.info(
            'memory writer session=%s backend=%s user_text=%s memory_candidates=%s',
            session_id,
            self._memory_backend_mode,
            str(user_text or '')[:300],
            json.dumps(candidates, ensure_ascii=False),
        )
        assistant_text = state.get('response', '') or state.get('response_draft', '')
        if not assistant_text:
            assistant_text = '我听到了。'
            state['response'] = assistant_text
        state['clarification_question'] = ''
        state['need_clarification'] = False
        state['pending_clarification'] = {}
        should_write = bool(state.get('should_write_memory') or candidates or state.get('memory_candidate'))
        if state.get('intent') == 'memory_query':
            should_write = False
        try:
            if user_text and assistant_text and not state.get('memory_written'):
                memory_assistant_text = assistant_text
                if state.get('intent') == 'content_request' and _looks_like_story_request_text(user_text):
                    memory_assistant_text = '已按用户要求讲过一个故事；下次讲故事时需要重新创作，不要复述上一版。'
                self._append_short_memory(session_id, short_memory, user_text, memory_assistant_text)
                if should_write:
                    self._write_memory_maybe_async(
                        session_id,
                        user_text,
                        assistant_text,
                        context={
                            'intent': state.get('intent', ''),
                            'memory_candidate': bool(state.get('memory_candidate')),
                            'memory_candidates': candidates,
                            'created_from': 'original_user_text',
                        },
                    )
                state['memory_written'] = True
        except Exception as exc:
            logger.exception('memory writer failed session=%s err=%s', session_id, exc)
        return state

    def _memory_cleanup_node(self, state: ChatState) -> ChatState:
        """Conservative automatic cleanup after memory_writer."""
        session_id = state.get('session_id', 'default')
        if 'memory_cleanup' not in list(state.get('route') or []):
            state['route'] = list(state.get('route') or []) + ['memory_cleanup']
        if not MEMORY_CLEANUP_ENABLED:
            state['memory_cleanup'] = {
                'ok': True,
                'enabled': False,
                'mode': 'disabled',
                'scanned': 0,
                'candidate_count': 0,
                'deleted': 0,
                'deleted_items': [],
                'errors': [],
            }
            return state
        state['memory_cleanup'] = self.cleanup_long_term_memories(session_id, dry_run=False)
        return state

    def _mcp_content_node(self, state: ChatState) -> ChatState:
        """N: MCP内容服务：根据 action/intent 构建 Tavily 搜索请求，并把结果汇入 llm 决策中枢。"""
        request = self._build_mcp_content_request(state)
        state['mcp_request'] = request
        state['mcp_search_query'] = request.get('query', '')
        state['mcp_tool_name'] = request.get('tool_name', '')
        state['mcp_result'] = {}
        state['search_context'] = ''
        if not request.get('should_call'):
            state['mcp_context'] = ''
            logger.info(
                'mcp content skipped session=%s reason=%s intent=%s action_type=%s',
                state.get('session_id'),
                request.get('reason', ''),
                state.get('intent'),
                (state.get('action_plan') or {}).get('action_type'),
            )
            return state

        query = str(request.get('query') or '').strip()
        if request.get('tool_name') == 'mcp_content' and any(k in query for k in ('防诈骗', '反诈', '故事', '龙门阵', '笑话', '健康科普', '音乐')):
            result = {
                'ok': True,
                'provider': 'local_mcp_content',
                'query': query,
                'answer': _local_react_content_answer(query),
                'results': [{'title': '本地内容服务', 'url': '', 'content': _local_react_content_answer(query)}],
            }
        elif not MCP_CONTENT_SEARCH_ENABLED:
            result = {
                'ok': False,
                'provider': 'tavily',
                'query': query,
                'answer': '',
                'results': [],
                'error': 'MCP_CONTENT_SEARCH_ENABLED disabled',
            }
        elif canonicalize_intent(state.get('intent')) == 'weather_query':
            slots = state.get('slots', {}) or {}
            city = str(slots.get('city') or slots.get('location') or self._resolve_default_weather_city(str(state.get('session_id') or 'default')) or '').strip()
            if city and not state.get('weather_city_source') and city not in str(state.get('user_text') or ''):
                residence_city = self._extract_city_from_recent_memory(str(state.get('session_id') or 'default'))
                if residence_city and _normalize_city_text(residence_city) == _normalize_city_text(city):
                    state['weather_city_source'] = 'memory_residence'
            date_key = _weather_date_key(str(slots.get('date') or 'today'))
            result = self._weather_cache.lookup(city, date_key=date_key) or tavily_search(
                query,
                state.get('session_id', ''),
                state.get('user_text', ''),
                max_results=1,
            )
        else:
            result = tavily_search(
                query,
                state.get('session_id', ''),
                state.get('user_text', ''),
                max_results=int(request.get('max_results') or TAVILY_MAX_RESULTS),
            )
        context = build_search_context_from_tavily(result)
        structured = {
            'ok': bool(result.get('ok') or result.get('results') or result.get('answer')),
            'provider': result.get('provider') or 'tavily',
            'tool_type': 'mcp_content',
            'tool_name': request.get('tool_name') or 'content.search',
            'query': query,
            'answer': str(result.get('answer') or ''),
            'results': _tavily_result_items(result, limit=int(request.get('max_results') or TAVILY_MAX_RESULTS)),
            'preview_text': _search_preview_text(result, limit=2),
            'error': result.get('error'),
            'http_status': result.get('http_status'),
            'elapsed_ms': result.get('elapsed_ms', 0),
            'cache': result.get('cache'),
            'request': request,
        }
        state['mcp_result'] = structured
        state['tool_results'] = structured
        state['mcp_context'] = context
        state['search_context'] = context
        state['external_search_failed'] = not structured['ok']
        self._append_react_trace(
            state,
            'mcp_content',
            status='ok' if structured['ok'] else 'failed',
            tool_name=structured['tool_name'],
            query=query,
        )
        trace = list(state.get('react_trace') or [])
        trace.append({'step': 'tool_result_injection', 'status': 'ok' if structured['ok'] else 'failed', 'tool_type': state.get('tool_type', '')})
        state['react_trace'] = trace[-40:]
        logger.info(
            'mcp content tavily session=%s tool=%s query=%s ok=%s hits=%s error=%s',
            state.get('session_id'),
            structured['tool_name'],
            query[:300],
            structured['ok'],
            len(structured['results']),
            structured.get('error') or '',
        )
        return state

    def _build_mcp_content_request(self, state: ChatState) -> Dict[str, Any]:
        intent = canonicalize_intent(state.get('intent'))
        action_type = str((state.get('action_plan') or {}).get('action_type') or '')
        slots = state.get('slots', {}) or {}
        user_text = state.get('user_text', '')
        normalized = state.get('normalized_text') or user_text
        query = normalized
        tool_name = 'content.search'
        max_results = TAVILY_MAX_RESULTS
        tool_decision = state.get('tool_router_decision') if isinstance(state.get('tool_router_decision'), dict) else {}
        if tool_decision.get('need_external_search'):
            query = str(tool_decision.get('search_query') or normalized or user_text).strip()
            tool_name = str(tool_decision.get('tool_needed') or 'content.search')
            max_results = int(tool_decision.get('max_results') or TAVILY_MAX_RESULTS)
        raw_for_content = ' '.join(str(state.get(k) or '') for k in ('user_text', 'raw_text', 'raw_user_input', 'asr_text'))
        if any(k in raw_for_content for k in ('防诈骗', '反诈')):
            query = raw_for_content.strip() or user_text
            tool_name = 'mcp_content'

        if intent == 'weather_query':
            city = str(slots.get('city') or slots.get('location') or self._resolve_default_weather_city(str(state.get('session_id') or 'default')) or '').strip()
            date = str(slots.get('date') or '').strip()
            date_text = {'today': '今天', 'tomorrow': '明天'}.get(date, date or '今天')
            query = f"{city}{date_text}天气预报"
            tool_name = str(tool_decision.get('tool_needed') or 'content.weather.search')
        elif intent == 'content_request':
            content_type = str(slots.get('content_type') or '').strip()
            topic = str(slots.get('topic') or '').strip()
            mood = str(slots.get('mood') or '').strip()
            if content_type == 'news':
                query = f"{topic or normalized} 最新新闻"
                tool_name = 'content.news.search'
                max_results = max(3, TAVILY_MAX_RESULTS)
            elif content_type == 'story':
                query = f"{topic or mood or '适合老年人听'} 故事 素材"
                tool_name = 'content.story.search'
            elif content_type == 'music':
                query = f"{mood or topic or '舒缓'} 音乐 推荐"
                tool_name = 'content.music.search'
            elif content_type == 'joke':
                query = f"{topic or '适合老年人的'} 笑话"
                tool_name = 'content.joke.search'
            else:
                query = ' '.join(str(v) for v in [content_type, topic, mood] if v).strip() or normalized
        elif intent == 'health_consult' and not tool_decision.get('need_external_search'):
            symptom = str(slots.get('symptom') or '').strip()
            query = f"{symptom or normalized} 权威健康科普 注意事项"
            tool_name = 'content.health.search'
        if any(k in raw_for_content for k in ('防诈骗', '反诈')):
            query = raw_for_content.strip() or user_text
            tool_name = 'mcp_content'

        explicit_action = bool(state.get('should_execute_action') or state.get('is_action_request'))
        if intent == 'weather_query':
            explicit_action = True
        if intent == 'content_request' and not explicit_action and not tool_decision.get('need_external_search'):
            action_type = ''
        should_call = bool(
            tool_decision.get('need_external_search')
            or (action_type == 'mcp_content_service' and explicit_action)
            or (intent == 'weather_query')
        )
        reason = str(tool_decision.get('reason') or ('content_service_required' if should_call else 'not_content_search_turn'))
        return {
            'should_call': should_call,
            'reason': reason,
            'provider': 'tavily',
            'tool_name': tool_name,
            'query': query,
            'max_results': max_results,
            'intent': intent,
            'action_type': action_type,
            'slots': dict(slots),
            'need_external_search': bool(tool_decision.get('need_external_search')),
        }

    def _llm_decision_hub_node(self, state: ChatState) -> ChatState:
        """J: llm决策中枢 - 融合 memory, 情绪, Units, MCP, action_result 等 (重构自旧 respond)。"""
        # For now, delegate to old prepare + respond logic; will be fully split in next todo
        prep = self._respond_prepare_before_llm(state)
        if prep[0] == 'memory':
            return {**_strip_node_timings(dict(state)), 'node_timings': prep[1]}
        _, info = prep
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(info['prompt'])
        llm_chunk = timing_chunk('respond.llm', t0)  # keep for timing compatibility
        return self._respond_finalize_after_llm(state, info, answer, llm_meta, llm_chunk)

    def _response_generator_node(self, state: ChatState) -> ChatState:
        """O: final ReACT 回复生成。

        只有在决策中心判定 respond 或高风险干预后才生成回复；不会在这里再
        触发记忆检索或 Tavily 搜索。
        """
        if not state.get('response_draft'):
            tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
            reminder_hint = ''
            if tool_results.get('action_type') == 'mcp_reminder':
                reminder_hint = str(tool_results.get('message_hint') or tool_results.get('result') or '').strip()
            if reminder_hint:
                state['response_draft'] = reminder_hint
            if state.get('high_risk_intervention') or state.get('risk_level') == 'high':
                state['response_draft'] = (
                    state.get('response')
                    or '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心，情况紧急就拨打120。'
                )
            elif tool_results.get('fact_answer'):
                state['response_draft'] = str(tool_results.get('fact_answer') or '').strip()
            elif tool_results.get('ok') is False:
                state['response_draft'] = '我这边暂时没拿到可靠的最新信息，先不乱说。你可以稍后再问我一次，或者把问题说得更具体一点。'
            elif tool_results.get('tool_type') == 'tavily_search' and (tool_results.get('answerability') or {}).get('can_answer') is False:
                missing = '、'.join(str(x) for x in ((tool_results.get('answerability') or {}).get('missing_facts') or []))
                state['response_draft'] = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
            elif tool_results.get('tool_type') == 'mcp_content':
                answer = str(tool_results.get('answer') or ((tool_results.get('data') or {}) if isinstance(tool_results.get('data'), dict) else {}).get('answer') or '').strip()
                if answer:
                    state['response_draft'] = answer
            elif state.get('memory_results') and (state.get('memory_results') or {}).get('ok') is False:
                state['response_draft'] = '我这边暂时没法读取之前的记忆，所以不能乱猜你以前说过什么。你可以再告诉我一次，我会继续陪你聊。'
            elif state.get('memory_results') and not (state.get('memory_results') or {}).get('items') and self._should_retrieve_memory(state.get('normalized_text') or state.get('user_text') or ''):
                state['response_draft'] = '我认真找了一下，目前还没有找到你之前说过的相关记忆。你可以再告诉我一次，我会尽量记住。'
        if not state.get('response_draft'):
            clock = format_clock_context()
            prompt = self._build_prompt(
                state,
                clock,
                state.get('search_context', '') or state.get('mcp_context', ''),
                state.get('user_text', ''),
                state.get('normalized_text') or state.get('user_text', ''),
            )
            if (state.get('tool_results') or {}).get('ok') is False:
                prompt += '\n外部工具失败或没有可靠结果，请诚实说明暂时无法获取最新信息，不要编造。'
            try:
                t0 = time.perf_counter()
                answer, llm_meta = call_llm_with_retry(prompt)
                state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk('response_generator.llm', t0)
                if answer.startswith('LLM接口异常'):
                    raise RuntimeError(answer)
                if (
                    tool_results.get('tool_type') == 'tavily_search'
                    and tool_results.get('ok')
                    and any(k in answer for k in ('等会儿', '稍后帮你查', '暂时没查到', '没有查到'))
                    and (tool_results.get('answer') or tool_results.get('results'))
                ):
                    missing = '、'.join(str(x) for x in ((tool_results.get('answerability') or {}).get('missing_facts') or []))
                    answer = f'我查到了一些相关资料，但还缺少{missing or "关键事实"}的可靠证据，所以不能确定最终答案。'
                state['response_draft'] = answer
                state['decision_result'] = {
                    **dict(state.get('decision_result') or {}),
                    'llm_meta': llm_meta,
                    'response_draft': answer,
                }
            except Exception as exc:
                logger.warning('response_generator fallback session=%s err=%s', state.get('session_id'), exc)
                state.setdefault('errors', []).append({'step': 'response_generator', 'error': str(exc)})
                if (state.get('tool_results') or {}).get('ok') is False:
                    state['response_draft'] = '我这边暂时没拿到可靠的最新信息，先不乱说。你可以稍后再问我一次。'
                else:
                    state['response_draft'] = '我在听，你慢慢说。'
        reminder_precheck = state.get('reminder_precheck') if isinstance(state.get('reminder_precheck'), dict) else {}
        tool_results = state.get('tool_results') if isinstance(state.get('tool_results'), dict) else {}
        if (
            reminder_precheck.get('should_speak')
            and reminder_precheck.get('message_hint')
            and tool_results.get('action_type') != 'mcp_reminder'
        ):
            prefix = str(reminder_precheck.get('message_hint') or '').strip()
            draft = str(state.get('response_draft') or '').strip()
            if prefix and draft and not draft.startswith(prefix):
                state['response_draft'] = f"{prefix} {draft}"
            elif prefix and not draft:
                state['response_draft'] = prefix
        state['response_draft'] = _to_simplified_chinese(state.get('response_draft', ''))
        if state.get('response'):
            state['response'] = _to_simplified_chinese(state.get('response', ''))
        if not state.get('response'):
            state['response'] = state.get('response_draft', '已收到您的请求。')
        state['response'] = _to_simplified_chinese(state.get('response', ''))
        state['final_response'] = state.get('response', '')
        self._append_react_trace(state, 'response_generator', status='ok')
        return state

    def _send_high_risk_notification(self, state: ChatState, reason: str = '') -> Dict[str, Any]:
        existing = state.get('notification_result') or {}
        if isinstance(existing, dict) and existing.get('message_id'):
            return existing
        message = reason or '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。'
        result = send_message(
            channel='send_message',
            target='family_and_care_center',
            message=message,
            metadata={
                'session_id': state.get('session_id', ''),
                'user_text_summary': redact_text(state.get('user_text', ''), max_chars=120),
                'intent': state.get('intent', ''),
                'risk_level': state.get('risk_level', 'low'),
                'units_alerts': redact_payload(state.get('units_alerts', [])),
                'notify_targets': (state.get('action_plan') or {}).get('notify_targets', ['家属', '护理中心']),
                'ack': {'reserved': True},
                'confirm': {'reserved': True},
                'escalation': {'reserved': True},
            },
        ).to_dict()
        state['notification_result'] = result
        state['high_risk_notification'] = result
        return result

    def _high_risk_node(self, state: ChatState) -> ChatState:
        """M: 高风险干预 (通知家属/护理中心)。"""
        state['high_risk_intervention'] = True
        state['high_risk_triggered'] = True
        state['risk_level'] = 'high'
        action_result = state.get('action_result', '')
        if isinstance(action_result, dict):
            intervention_text = str(action_result.get('text') or '')
        else:
            intervention_text = str(action_result or '')
        notification_result = self._send_high_risk_notification(state, intervention_text)
        if isinstance(action_result, dict):
            action_result['notification_result'] = notification_result
            state['action_result'] = action_result
        else:
            state['action_result'] = {
                'text': intervention_text or '已触发高风险干预流程：建议立即联系家属与护理中心，必要时呼叫120。',
                'notification_result': notification_result,
            }
        if state.get('response'):
            state['response'] += '\n\n【系统高风险干预】已通知护理中心，请保持冷静。'
        else:
            state['response'] = (
                intervention_text
                or '先不要慌，马上停下手里的事，坐下或躺下慢慢呼吸。请立刻联系家属或护理中心；情况紧急就拨打120。'
            )
        self._append_react_trace(state, 'high_risk_intervention', status='ok', notification=notification_result)
        return state

    def _resolve_city_from_followup(self, session_id: str, text: str) -> str:
        t = (text or '').strip()
        if not t:
            return ''
        deictic_words = ['我所在地', '我这里', '这边', '本地', '当地', '我这']
        if any(w in t for w in deictic_words):
            city = self._extract_city_from_recent_memory(session_id)
            return city or self._default_city
        return ''

    def _resolve_default_weather_city(self, session_id: str) -> str:
        return self._extract_city_from_recent_memory(session_id) or self._default_city

    def _extract_city_from_recent_memory(self, session_id: str) -> str:
        try:
            if hasattr(self._mem0, 'search_memory'):
                memories = self._normalize_memory_hits(self._mem0.search_memory('我住在 用户现在住在 所在地', limit=12, user_id=session_id))
            elif hasattr(self._mem0, 'retrieve_memory'):
                memories = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, '我住在 用户现在住在 所在地', top_k=12))
            else:
                memories = []
        except Exception as exc:
            logger.warning('city memory lookup failed session=%s err=%s', session_id, exc)
            memories = []
        write_memory_retrieval_log(
            session_id,
            'city_slot_hint',
            '我住在 用户现在住在 所在地',
            [item.get('content', '') for item in memories],
        )
        for item in memories:
            line = str(item.get('content') or '')
            city = _extract_residence_city_from_text(line)
            if city:
                return city

        # 回退：扫描近期用户原文（由本地/官方后端各自提供）。
        recent_texts = []
        try:
            if hasattr(self._mem0, 'get_recent_user_texts'):
                recent_texts = list(self._mem0.get_recent_user_texts(session_id, limit=16))
        except Exception as exc:
            logger.warning('recent text lookup for city failed session=%s err=%s', session_id, exc)
        for user_text in reversed(recent_texts):
            city = _extract_residence_city_from_text(user_text)
            if city:
                return city
        return ''

    def _units_node(self, state: ChatState) -> ChatState:
        """UniTS 异常检测节点：只输出后台传感器风险上下文，交给 LLM 决策中枢融合。"""
        units = state.get('units', {}) or {}
        try:
            detected = self._units_detector.detect(units, session_id=str(state.get('session_id') or 'default'))
        except TypeError:
            detected = self._units_detector.detect(units)
        state['units_alerts'] = detected.get('alerts', [])
        state['units_result'] = detected.get('units_result') or detected
        state['units_model'] = detected.get('model', {})
        state['sensor_risk_context'] = detected.get('sensor_risk_context') or {
            'final_sensor_risk': {
                'risk_level': detected.get('risk_level', 'normal'),
                'confidence': 0.0,
                'summary': '未接入结构化传感器风险上下文。',
            },
            'rule_detection': {'triggered': bool(detected.get('alerts')), 'reasons': detected.get('alerts', []), 'risk_level': detected.get('risk_level', 'normal')},
            'units_detection': detected.get('units_result') or {},
        }
        return state

    def _respond_prepare_before_llm(
        self, state: ChatState
    ) -> tuple[str, List[Dict[str, Any]]] | tuple[str, Dict[str, Any]]:
        """返回 ('memory', timings) 或 ('llm', info)；在后者下 state 已写入 memory，尚未写 response。"""
        session_id = state['session_id']
        short_memory = self._session_memory.setdefault(session_id, [])

        user_text = state['user_text']
        intent = state.get('intent', 'chat')
        slots = state.get('slots', {})
        effective_user_text = user_text
        if intent == 'weather_query' and slots.get('city') and not any(k in user_text for k in ['天气', '气温', '温度']):
            effective_user_text = f"{slots.get('city')}今天天气怎么样"

        timing_parts: List[Dict[str, Any]] = []

        memory_answer = ''
        if bool(state.get('need_memory')) or not (isinstance(state.get('memory_retrieved'), dict) and state.get('memory_retrieved', {}).get('skipped')):
            t_par = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_mem = pool.submit(
                    self._compose_memory_window,
                    session_id,
                    effective_user_text,
                    short_memory,
                    trace_phase='respond_parallel',
                )
                fut_pref = pool.submit(self._answer_from_memory_if_possible, session_id, user_text)
                mem_win = fut_mem.result()
                memory_answer = fut_pref.result()
            timing_parts.extend(timing_chunk('respond.parallel_prefetch', t_par))
            state['memory'] = mem_win
        else:
            state['memory'] = []

        if memory_answer:
            state['search_context'] = ''
            state['response'] = memory_answer
            t0 = time.perf_counter()
            self._append_short_memory(session_id, short_memory, user_text, memory_answer)
            if state.get('should_write_memory') or state.get('memory_candidate'):
                self._write_memory_maybe_async(session_id, effective_user_text, memory_answer)
            state['memory_written'] = True
            timing_parts.extend(timing_chunk('respond.persist_shortcut', t0))
            return 'memory', timing_parts

        existing_mcp_context = str(state.get('mcp_context') or '').strip()
        existing_mcp_result = state.get('mcp_result') if isinstance(state.get('mcp_result'), dict) else {}
        tool_decision = state.get('tool_router_decision') if isinstance(state.get('tool_router_decision'), dict) else {}
        search_attempted = bool(tool_decision.get('need_external_search')) and not existing_mcp_context
        search_context = existing_mcp_context
        tavily_data: Dict[str, Any] = dict(existing_mcp_result or {})

        clock = format_clock_context()
        if search_attempted:
            t0 = time.perf_counter()
            tavily_query = str(tool_decision.get('search_query') or effective_user_text).strip() or effective_user_text
            if tool_decision.get('append_time_context'):
                tavily_query = f"{tavily_query}\n（时间上下文：{clock}）"
            tavily_data = tavily_search(tavily_query, session_id=session_id, user_text=effective_user_text)
            search_context = build_search_context_from_tavily(tavily_data)
            if not search_context:
                err = tavily_data.get('error') or 'no snippets'
                search_context = f'联网检索(Tavily)未得到有效摘要或结果。原因: {err}'
                state['external_search_failed'] = True
            timing_parts.extend(timing_chunk('respond.tavily', t0))

        prompt = self._build_prompt(state, clock, search_context, user_text, effective_user_text)
        info: Dict[str, Any] = {
            'prompt': prompt,
            'search_attempted': search_attempted,
            'tavily_data': tavily_data,
            'clock': clock,
            'effective_user_text': effective_user_text,
            'user_text': user_text,
            'timing_parts': timing_parts,
            'search_context': search_context,
            'tool_router_decision': dict(tool_decision),
        }
        return 'llm', info

    def _respond_finalize_after_llm(
        self,
        state: ChatState,
        info: Dict[str, Any],
        answer: str,
        llm_meta: str,
        llm_timing_parts: List[Dict[str, Any]],
    ) -> ChatState:
        """检索审计、写回 state、短期记忆与 mem0。"""
        session_id = state['session_id']
        user_text = info['user_text']
        effective_user_text = info['effective_user_text']
        short_memory = self._session_memory.setdefault(session_id, [])
        search_attempted = info['search_attempted']
        tavily_data = info['tavily_data']
        prompt = info['prompt']
        search_context = info['search_context']
        timing_parts = list(info['timing_parts']) + list(llm_timing_parts)

        if search_attempted:
            prompt_snip = prompt[:6000] + ('\n...[prompt truncated]' if len(prompt) > 6000 else '')
            write_search_trace(
                f"[session] {session_id}\n[user] {user_text}\n"
                f"[effective_user] {effective_user_text}\n"
                f"[LLM] {llm_meta}\n"
                f"[LLM PROMPT]\n{prompt_snip}\n"
                f"[LLM RESPONSE]\n{answer[:4000]}{'...[truncated]' if len(answer)>4000 else ''}\n"
            )

        state['search_context'] = search_context
        answer = _to_simplified_chinese(answer)
        state['response'] = answer
        state['decision_result'] = {
            'response_draft': answer,
            'intent': state.get('intent', ''),
            'slots': state.get('slots', {}),
            'normalized_text': state.get('normalized_text', ''),
            'is_complete': not bool(state.get('missing_slots')),
            'need_memory': bool(state.get('need_memory')),
            'memory_query': state.get('memory_query', ''),
            'need_tool': bool(state.get('need_tool') or state.get('need_external_search')),
            'tool_hint': state.get('tool_needed', 'none'),
            'risk_level': state.get('risk_level', 'low'),
            'next_action': 'high_risk' if state.get('high_risk_intervention') or state.get('risk_level') == 'high' else 'respond',
            'response_plan': '结合用户问题、情绪、UniTS、记忆结果和工具结果生成最终回复。',
            'tool_router_decision': info.get('tool_router_decision', {}),
            'search_attempted': search_attempted,
            'search_context_available': bool(search_context.strip()),
            'external_search_failed': bool(state.get('external_search_failed', False)),
            'search_preview_text': _search_preview_text(tavily_data, limit=2),
        }
        trace = list(state.get('react_trace') or [])
        trace.append({'step': 'llm_decision', 'need_memory': bool(state.get('need_memory')), 'need_tool': bool(state.get('need_tool') or state.get('need_external_search')), 'risk_level': state.get('risk_level', 'low')})
        if search_context:
            trace.append({'step': 'tool_result_injection', 'status': 'ok' if not state.get('external_search_failed') else 'failed'})
        trace.append({'step': 'response_generator', 'status': 'ok'})
        state['react_trace'] = trace[-40:]
        logger.info(
            'chat done session=%s emotion=%s search_attempted=%s tavily_hits=%s',
            session_id,
            state['emotion'],
            search_attempted,
            len(tavily_data.get('results') or []),
        )
        return {**_strip_node_timings(dict(state)), 'node_timings': timing_parts}

    def _respond_node(self, state: ChatState) -> ChatState:
        """可选 Tavily、组装 prompt、调用 LLM、写检索审计日志、更新 memory 与 response。"""
        prep = self._respond_prepare_before_llm(state)
        if prep[0] == 'memory':
            return {**_strip_node_timings(dict(state)), 'node_timings': prep[1]}
        _, info = prep
        t0 = time.perf_counter()
        answer, llm_meta = call_llm_with_retry(info['prompt'])
        llm_chunk = timing_chunk('respond.llm', t0)
        return self._respond_finalize_after_llm(state, info, answer, llm_meta, llm_chunk)

    def _compose_memory_window(
        self,
        session_id: str,
        query_text: str,
        short_memory: List[str],
        *,
        trace_phase: str = 'compose',
    ) -> List[str]:
        """组合长期记忆 + 短期记忆窗口，统一长度限制。"""
        long_memory = self._flatten_memory_text(self._mem0.retrieve_memory(session_id, query_text, top_k=self._memory_top_k))
        recent_memory = short_memory[-4:]
        if _looks_like_story_request_text(query_text):
            recent_memory = [item for item in recent_memory if not _looks_like_generated_story_memory_line(item)]
        merged = (long_memory + recent_memory)[-6:]
        write_memory_retrieval_log(session_id, trace_phase, query_text, long_memory, merged)
        return merged

    def _append_short_memory(self, session_id: str, short_memory: List[str], user_text: str, assistant_text: str) -> None:
        """统一维护会话短期记忆，避免重复代码。"""
        short_memory.extend([f"用户: {user_text}", f"助手: {assistant_text}"])
        self._session_memory[session_id] = short_memory[-20:]

    @staticmethod
    def _emotion_support_instructions(emotion: str) -> str:
        """按粗粒度情绪给出「有温度」的回复风格约束（不显式输出情绪名）。"""
        if emotion == 'negative':
            return (
                '用户语气可能偏低落或不适。请先简短共情（不必复述对方原话），避免说教、指责或轻描淡写；'
                '语气柔和、句子偏短；可给出一两条力所能及的小建议；不要用「你应该开心」类否定感受的表述。'
            )
        if emotion == 'positive':
            return '用户语气较积极。可自然呼应这份积极，保持亲切，但不要夸张奉承。'
        if emotion == 'curious':
            return '用户像在提问或探索。先直接回应问题核心，再视需要补充一两句引导。'
        return '保持耐心、尊重，用语简单清楚。'

    def _build_prompt(
        self,
        state: ChatState,
        clock: str,
        search_context: str,
        user_text: str,
        effective_user_text: str,
    ) -> str:
        """Updated to truly fuse all upstream per target Mermaid: normalized_text (C), memory_retrieved (E), mcp_context (N), units, emotion (G), action_result (L), high_risk (M). llm决策中枢 now has complete context."""
        emo = state.get('emotion', 'neutral')
        style = self._emotion_support_instructions(emo)
        normalized = state.get('normalized_text', user_text)
        memory_payload = state.get('memory_retrieved') or state.get('memory', [])
        if isinstance(memory_payload, dict):
            memory_bits: List[str] = []
            context_rows = memory_payload.get('memory_context') or memory_payload.get('long_term', []) or []
            for item in context_rows:
                if isinstance(item, dict):
                    content = str(item.get('memory_text') or item.get('content') or item.get('text') or '').strip()
                    if content:
                        marker = " 冲突待确认" if item.get('conflict') or (item.get('metadata') or {}).get('conflict') else ""
                        memory_bits.append(f"[{item.get('type') or item.get('memory_type') or 'other'} score={item.get('score', 0)}{marker}] {content}")
            for item in memory_payload.get('short_term', []) or []:
                text = str(item).strip()
                if text:
                    memory_bits.append(text)
            summary = str(memory_payload.get('summary') or '').strip()
            if summary:
                memory_bits.append(f"摘要: {summary}")
        else:
            memory_bits = self._flatten_memory_text(memory_payload)
        memory_str = ' | '.join(memory_bits[:6]) if memory_bits else '无'
        logger.info(
            'response generator read memory_retrieved session=%s memory_str=%s',
            state.get('session_id'),
            memory_str,
        )
        mcp_str = state.get('mcp_context', search_context) or '无'
        tool_router = state.get('tool_router_decision') or {}
        tool_router_str = json.dumps(tool_router, ensure_ascii=False)
        if len(tool_router_str) > 800:
            tool_router_str = tool_router_str[:800] + '...'
        sensor_risk_context = state.get('sensor_risk_context') or {}
        sensor_risk_str = json.dumps(sensor_risk_context, ensure_ascii=False)
        if len(sensor_risk_str) > 1200:
            sensor_risk_str = sensor_risk_str[:1200] + '...'
        length_instruction = get_response_length_instruction(
            str(state.get('intent', 'chat')),
            state.get('slots', {}) if isinstance(state.get('slots'), dict) else {},
            effective_user_text or user_text,
        )
        return (
            f"当前系统时间：{clock}\n"
            '你是一个面向老年用户的耐心、共情助手（四川方言用户）。\n'
            '请给出简洁、温和、可执行的建议，优先使用 normalized_text 和检索/MCP 结果。\n'
            '输出规范：最终回复必须使用中文简体；即使检索资料、标题或摘要是繁体，也要转换成简体，不要夹杂繁体字。\n'
            '融合所有上游：memory_retriever、情绪识别、Units异常、action_result、MCP内容服务。\n'
            '若有高风险，优先干预文案。\n'
            f"方言归一化后文本 (C): {normalized}\n"
            f"用户情绪(内部参考，不要直接说出): {emo}\n"
            f"回复风格与情感支持: {style}\n"
            f"当前意图: {state.get('intent', 'chat')}\n"
            f"已提取槽位: {json.dumps(state.get('slots', {}), ensure_ascii=False)}\n"
            f"UniTS传感器风险上下文(I，仅供内部决策，不要逐字段复述): {sensor_risk_str or '无'}\n"
            f"记忆检索 (E): {memory_str or '无'}\n"
            f"工具路由决策: {tool_router_str}\n"
            f"MCP/检索参考 (N): {mcp_str}\n"
            f"Action result (L): {state.get('action_result', '无')}\n"
            f"用户原始输入: {user_text}\n"
            f"系统补全任务: {effective_user_text}\n"
            f"{length_instruction}\n"
            '记忆使用规则：只能使用记忆检索中明确存在的信息；记忆为空时自然说明目前还没记住这方面信息；'
            '若记忆标记冲突，需请用户确认，不要输出互相矛盾的结论；健康状态记忆只用于关怀提醒，不能作医疗诊断。\n'
            '检索使用规则：如果 MCP/检索参考里有事实信息，优先依据检索结果回答；'
            '如果工具路由判断本轮需要联网，但检索结果为空、报错或不可靠，必须诚实说明这次没有查到可靠结果，不要编造。\n'
            '健康问题即使参考了检索内容，也不要给确定诊断；要说明常见可能性、风险提示，并建议症状持续、加重或出现胸痛/呼吸困难等情况时及时就医。\n'
            '请直接回复用户；体现关心；如果高风险，在回复中包含干预说明。不要输出标签。'
        )

    def _answer_from_memory_if_possible(self, session_id: str, user_text: str) -> str:
        t = (user_text or '').strip()
        if not t:
            return ''
        identity_ask = any(
            k in t
            for k in [
                '你知道我是谁',
                '我是谁',
                '我叫什么',
                '你记得我叫什么',
                '你还记得我叫什么',
                '你记得我的名字',
            ]
        )
        if identity_ask:
            if hasattr(self._mem0, 'search_memory'):
                memories = self._normalize_memory_hits(self._mem0.search_memory('姓名 名字 我是谁', limit=8, user_id=session_id))
            else:
                memories = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, '姓名 名字 我是谁', top_k=8))
            for item in memories:
                line = str(item.get('content') or '').strip()
                if any(mark in line for mark in ('什么', '吗', '呢', '?', '？')):
                    continue
                match = re.search(r'用户(?:姓名是|叫)([A-Za-z\u4e00-\u9fff]{1,12})', line)
                if match:
                    return f"我记得，你是{match.group(1)}。"
            return '我现在还没有记住你的名字，你可以再告诉我一次，我会记下来。'
        ask_like = any(
            k in t
            for k in [
                '我喜欢什么',
                '我最喜欢什么',
                '我的喜好',
                '我喜欢吃什么',
                '我喜欢什么类型的音乐',
                '我喜欢什么音乐',
                '我平时喜欢什么',
                '我比较喜欢什么',
                '你知道我喜欢什么',
                '你还记得我的爱好',
                '你记得我的爱好',
                '我之前说过我喜欢什么',
                '你知道我平时喜欢干嘛',
            ]
        )
        if not ask_like:
            return ''

        if hasattr(self._mem0, 'search_memory'):
            memories = self._normalize_memory_hits(self._mem0.search_memory('喜欢 讨厌 不喜欢 音乐 偏好', limit=12, user_id=session_id))
        else:
            memories = self._normalize_memory_hits(self._mem0.retrieve_memory(session_id, '喜欢 讨厌 不喜欢 音乐 偏好', top_k=12))
        write_memory_retrieval_log(
            session_id,
            'preference_shortcut',
            '喜欢 讨厌 不喜欢 音乐 偏好',
            [item.get('content', '') for item in memories],
        )
        likes: List[str] = []
        dislikes: List[str] = []

        def _clean_preference_value(value: str) -> str:
            cleaned = str(value or '').replace('的水果是', '').replace('是', '').strip()
            cleaned = re.sub(r'^(?:吃|喝)(?=[A-Za-z\u4e00-\u9fff0-9])', '', cleaned)
            cleaned = cleaned.strip(' ，。；,.!?！？\n')
            if cleaned in {'', '什么', '啥', '哪些', '什么东西'}:
                return ''
            return cleaned

        def _preference_object(value: str) -> str:
            raw = str(value or '').strip()
            raw = re.sub(r'^(?:听|吃|喝|看|用|玩)', '', raw)
            return raw.strip() or str(value or '').strip()

        for item in memories:
            memory_type = str(item.get('memory_type') or '').strip()
            if memory_type and memory_type != 'preference':
                continue
            line = str(item.get('content') or '')
            txt = line.replace('长期记忆:', '').replace('对话记忆:', '').strip()
            if any(mark in txt for mark in ('什么', '吗', '呢', '?', '？')):
                continue
            m_like = re.search(r'^(?:用户|我)(?:最|平时|比较|很|挺|蛮|特别)?喜欢([^，。；,.!?！？\n]{1,30})$', txt)
            if m_like:
                v = _clean_preference_value(m_like.group(1))
                if v and v not in likes:
                    likes.append(v)
            m_dislike = re.search(r'^(?:用户|我)(?:不太|不|很不|特别不)喜欢([^，。；,.!?！？\n]{1,30})$', txt)
            if not m_dislike:
                m_dislike = re.search(r'^(?:用户|我)(?:讨厌|很讨厌|特别讨厌)(?:吃|听|看|用|玩|喝)?([^，。；,.!?！？\n]{1,30})$', txt)
            if m_dislike:
                v = _clean_preference_value(m_dislike.group(1))
                if v and v not in dislikes:
                    dislikes.append(v)

        conflicts = sorted({_preference_object(v) for v in likes} & {_preference_object(v) for v in dislikes})
        if conflicts:
            subject = conflicts[0]
            return f"我这里的记录有点冲突，我记得你提到过{subject}，但不确定是否准确，你可以再告诉我一次。"
        if not likes and not dislikes:
            return '我现在还没有记住你的具体爱好，你可以告诉我，我会记下来。'

        if likes:
            if len(likes) == 1:
                return f"我记得你喜欢{likes[0]}。"
            if len(likes) == 2:
                return f"我记得你喜欢{likes[0]}，也喜欢{likes[1]}。"
            return f"我记得你平时喜欢{'、'.join(likes[:-1])}，也喜欢{likes[-1]}。"
        if len(dislikes) == 1:
            return f"我记得你不喜欢{dislikes[0]}。"
        return f"我记得你不喜欢{'、'.join(dislikes)}。"

    def _action_node(self, state: ChatState) -> ChatState:
        """动作执行节点：普通动作 / 高风险干预。"""
        plan = self._action_executor.execute(state)
        state['action_plan'] = plan
        state['action_result'] = plan.get('result', '')
        if plan.get('action_type') == 'mcp_reminder':
            structured = dict(plan)
            structured.setdefault('tool_type', 'mcp_reminder')
            structured.setdefault('tool_name', 'MCP Reminder Tool')
            structured.setdefault('summary', structured.get('message_hint') or structured.get('result') or '')
            state['tool_results'] = structured
            state['mcp_result'] = structured
            state['mcp_context'] = str(structured.get('message_hint') or '')

        if plan.get('action_type') == 'high_risk_intervention':
            state['high_risk_intervention'] = True
            notification_result = self._send_high_risk_notification(state, plan.get('result', ''))
            plan['notification_result'] = notification_result
            state['action_plan'] = plan
            state['action_result'] = {
                'text': plan.get('result', ''),
                'notification_result': notification_result,
            }
            state['response'] = (
                f"{state.get('response', '')}\n\n"
                f"【系统干预】{plan.get('result', '')}"
            ).strip()
        logger.info(
            'action done session=%s action_type=%s severity=%s risk_level=%s',
            state.get('session_id'),
            plan.get('action_type'),
            plan.get('severity'),
            state.get('risk_level'),
        )
        return state

    def _init_run_state(self, session_id: str, user_text: str, units: Optional[Dict[str, Any]]) -> ChatState:
        reminder_precheck = self._run_reminder_prechecks(session_id)
        return {
            'session_id': session_id,
            'user_text': user_text,
            'raw_user_input': user_text,
            'asr_text': user_text,
            'raw_text': user_text,
            'normalized_text': user_text,
            'flow_version': 'final_react',
            'final_react_enabled': True,
            'graph_source': 'cognitive_module.main.ChatGraph',
            'emotion_preset': '',
            'emotion': 'neutral',
            'intent': 'chat',
            'slots': {},
            'missing_slots': [],
            'weather_city_source': '',
            'need_clarification': False,
            'clarification_question': '',
            'pending_clarification': {},
            'clarification_debug': {},
            'clarification_resolved': False,
            'clarification_cancelled': False,
            'clarification_switched_intent': False,
            'terminal_response': '',
            'utterance_type': 'unknown',
            'should_write_memory': False,
            'should_execute_action': False,
            'intent_strength': 'soft',
            'is_action_request': False,
            'memory_candidate': False,
            'memory_written': False,
            'requires_clarification': False,
            'memory_candidates': [],
            'pending_before': {},
            'llm_prompt_summary': '',
            'llm_raw_output': '',
            'intent_result_before_validation': {},
            'intent_result_after_validation': {},
            'schema_validation': {},
            'route': [],
            'turn_id': 0,
            'next_node': 'memory_retriever',
            'units': units or {},
            'units_result': {},
            'units_alerts': [],
            'units_model': {},
            'sensor_risk_context': {},
            'risk_level': 'low',
            'risk_reason': '',
            'action_plan': {},
            'action_result': '',
            'notification_result': {},
            'high_risk_notification': {},
            'memory_retrieved': {},
            'memory_results': {},
            'need_memory': False,
            'memory_query': '',
            'memory_rounds': 0,
            'memory_context': [],
            'memory_conflicts': [],
            'memory_cleanup': {},
            'tool_router_decision': {},
            'need_external_search': False,
            'need_tool': False,
            'tool_type': 'none',
            'tool_name': '',
            'tool_query': '',
            'tool_results': {},
            'tool_rounds': 0,
            'research_trace': [],
            'evidence_items': [],
            'resolved_facts': {},
            'missing_facts': [],
            'answerability': {},
            'tool_needed': 'none',
            'external_search_failed': False,
            'mcp_context': '',
            'mcp_request': {},
            'mcp_result': {},
            'reminder_precheck': reminder_precheck,
            'mcp_search_query': '',
            'mcp_tool_name': '',
            'high_risk_intervention': False,
            'response_draft': '',
            'final_response': '',
            'memory': [],
            'search_context': '',
            'response': '',
            'response_plan': '',
            'react_trace': [],
            'errors': [],
            'digital_human': {},
            'digital_human_video_url': '',
            'tts_text': '',
            'tts_mode': 'preset',
            'tts_voice_clone': {},
            'tts_segments': [],
            'tts_audio_url': '',
            'tts_audio_urls': [],
            'tts_stream_metrics': {},
            'stream_metrics': {},
            'voice_output': '',
            'node_timings': [],
        }

    def _stream_response_payload(
        self, session_id: str, user_text: str, state: ChatState, pipeline_wall_ms: float
    ) -> dict:
        """与 run() 返回字段对齐（供流式 done 事件）；node_timings 由 _stream_emit_done 覆盖。"""
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': _to_simplified_chinese(state.get('response', '')),
            'final_response': _to_simplified_chinese(state.get('final_response') or state.get('response', '')),
            'flow_version': state.get('flow_version', 'final_react'),
            'graph_version': state.get('flow_version', 'final_react'),
            'final_react_enabled': bool(state.get('final_react_enabled', True)),
            'graph_source': state.get('graph_source', 'cognitive_module.main.ChatGraph'),
            'decision_result': state.get('decision_result', {}),
            'tts_audio_url': state.get('tts_audio_url', ''),
            'tts_audio_urls': state.get('tts_audio_urls', []),
            'tts_text': state.get('tts_text', ''),
            'tts_mode': state.get('tts_mode', 'preset'),
            'tts_segments': state.get('tts_segments', []),
            'tts_stream_metrics': state.get('tts_stream_metrics', {}),
            'stream_metrics': state.get('stream_metrics', {}),
            'voice_output': state.get('voice_output', ''),
            'digital_human': state.get('digital_human', {}),
            'digital_human_video_url': state.get('digital_human_video_url', ''),
            'risk_level': state.get('risk_level', 'low'),
            'emotion': state.get('emotion', 'neutral'),
            'intent': state.get('intent', 'chat'),
            'slots': state.get('slots', {}),
            'missing_slots': state.get('missing_slots', []),
            'weather_city_source': state.get('weather_city_source', ''),
            'units_result': state.get('units_result', {}),
            'units_alerts': state.get('units_alerts', []),
            'units_model': state.get('units_model', {}),
            'sensor_risk_context': state.get('sensor_risk_context', {}),
            'action_result': state.get('action_result', ''),
            'action_plan': state.get('action_plan', {}),
            'notification_result': state.get('notification_result', {}),
            'high_risk_notification': state.get('high_risk_notification', {}),
            'mcp_context': state.get('mcp_context', ''),
            'tool_router_decision': state.get('tool_router_decision', {}),
            'need_external_search': state.get('need_external_search', False),
            'need_tool': state.get('need_tool', False),
            'tool_type': state.get('tool_type', 'none'),
            'tool_name': state.get('tool_name', ''),
            'tool_query': state.get('tool_query', ''),
            'tool_used': bool(int(state.get('tool_rounds') or 0) > 0 or state.get('mcp_result') or state.get('tool_results')),
            'tool_rounds': int(state.get('tool_rounds') or 0),
            'tool_result_summary': str((state.get('mcp_result') or {}).get('preview_text') or (state.get('mcp_result') or {}).get('answer') or ''),
            'research_trace': state.get('research_trace', []),
            'evidence_items': state.get('evidence_items', []),
            'resolved_facts': state.get('resolved_facts', {}),
            'missing_facts': state.get('missing_facts', []),
            'answerability': state.get('answerability', {}),
            'search_used': state.get('tool_type') == 'tavily_search' or state.get('tool_needed') == 'tavily_search',
            'tool_needed': state.get('tool_needed', 'none'),
            'external_search_failed': state.get('external_search_failed', False),
            'mcp_request': state.get('mcp_request', {}),
            'mcp_result': state.get('mcp_result', {}),
            'reminder_precheck': state.get('reminder_precheck', {}),
            'reminders': (state.get('tool_results') or {}).get('reminders', []) if isinstance(state.get('tool_results'), dict) else [],
            'mcp_search_query': state.get('mcp_search_query', ''),
            'mcp_tool_name': state.get('mcp_tool_name', ''),
            'search_preview_text': str(((state.get('decision_result') or {}).get('search_preview_text') or '')),
            'memory_retrieved': state.get('memory_retrieved', {}),
            'memory_used': bool(int(state.get('memory_rounds') or 0) > 0 and not bool((state.get('memory_retrieved') or {}).get('skipped'))),
            'memory_rounds': int(state.get('memory_rounds') or 0),
            'memory_query': state.get('memory_query', ''),
            'memory_result_summary': str((state.get('memory_retrieved') or {}).get('summary') or ''),
            'react_trace': state.get('react_trace', []),
            'high_risk_triggered': bool(state.get('high_risk_intervention') or state.get('risk_level') == 'high'),
            'errors': state.get('errors', []),
            'memory_context': state.get('memory_context', []),
            'memory_conflicts': state.get('memory_conflicts', []),
            'memory_cleanup': state.get('memory_cleanup', {}),
            'memory_cleanup_status': state.get('memory_cleanup', {}),
            'pending_clarification': state.get('pending_clarification', {}),
            'utterance_type': state.get('utterance_type', 'unknown'),
            'should_write_memory': state.get('should_write_memory', False),
            'should_execute_action': state.get('should_execute_action', False),
            'intent_strength': state.get('intent_strength', 'soft'),
            'is_action_request': state.get('is_action_request', False),
            'memory_candidate': state.get('memory_candidate', False),
            'requires_clarification': state.get('requires_clarification', False),
            'memory_candidates': state.get('memory_candidates', []),
            'raw_text': state.get('raw_text', user_text),
            'pending_before': state.get('pending_before', {}),
            'llm_prompt_summary': state.get('llm_prompt_summary', ''),
            'llm_raw_output': state.get('llm_raw_output', ''),
            'intent_result_before_validation': state.get('intent_result_before_validation', {}),
            'intent_result_after_validation': state.get('intent_result_after_validation', {}),
            'schema_validation': state.get('schema_validation', {}),
            'route': [item.get('step') for item in state.get('react_trace', []) if isinstance(item, dict)] or state.get('route', []),
            'clarification_debug': state.get('clarification_debug', {}),
            'clarification_resolved': state.get('clarification_resolved', False),
            'clarification_cancelled': state.get('clarification_cancelled', False),
            'clarification_switched_intent': state.get('clarification_switched_intent', False),
            'terminal_response': state.get('terminal_response', ''),
            'turn_id': state.get('turn_id', 0),
            'next_node': state.get('next_node', ''),
            'node_timings': list(state.get('node_timings') or []),
            'latency_breakdown': {str(t.get('node')): t.get('elapsed_ms') for t in list(state.get('node_timings') or []) if isinstance(t, dict)},
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }

    def _stream_emit_done(
        self,
        session_id: str,
        user_text: str,
        state: ChatState,
        pipeline_wall_ms: float,
        trace_source: str,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]],
    ) -> dict:
        merged = list(extra_node_timings_prefix or []) + list(state.get('node_timings') or [])
        first_audio_output_ms = self._first_audio_output_ms(state)
        if first_audio_output_ms is not None and not any(str(t.get('node') or '') == 'user.first_audio_output' for t in merged):
            merged.append({'node': 'user.first_audio_output', 'elapsed_ms': first_audio_output_ms})
        timing_md = build_timing_markdown(merged, pipeline_wall_ms)
        write_node_timing_trace(trace_source, session_id, user_text, pipeline_wall_ms, timing_md)
        body = self._stream_response_payload(session_id, user_text, state, pipeline_wall_ms)
        body['node_timings'] = merged
        if first_audio_output_ms is not None:
            stream_metrics = dict(body.get('stream_metrics') or {})
            stream_metrics['first_audio_output_ms'] = first_audio_output_ms
            stream_metrics['user_perceived_first_audio_ms'] = first_audio_output_ms
            body['stream_metrics'] = stream_metrics
        return {'type': 'done', **body}

    @staticmethod
    def _first_audio_output_ms(state: Mapping[str, Any]) -> Optional[float]:
        for source_key in ('_first_audio_output_ms',):
            value = state.get(source_key)
            if value is not None:
                return round(float(value), 2)
        stream_metrics = state.get('stream_metrics') or {}
        if isinstance(stream_metrics, Mapping):
            for key in ('first_audio_output_ms', 'user_perceived_first_audio_ms'):
                value = stream_metrics.get(key)
                if value is not None:
                    return round(float(value), 2)
        return None

    @staticmethod
    def _record_first_audio_output(state: Dict[str, Any], evt: Mapping[str, Any], t_wall: float) -> None:
        if evt.get('type') != 'audio_chunk' or state.get('_first_audio_output_ms') is not None:
            return
        state['_first_audio_output_ms'] = round((time.perf_counter() - t_wall) * 1000, 2)

    def _iter_tts_events_with_first_audio(
        self,
        state: Dict[str, Any],
        events: Iterator[Dict[str, Any]],
        t_wall: float,
        *,
        tts_streamer: Optional[TTSAudioEventStreamer] = None,
        digital_human_streamer: Optional[DigitalHumanSegmentEventStreamer] = None,
    ) -> Iterator[Dict[str, Any]]:
        for evt in events:
            self._record_first_audio_output(state, evt, t_wall)
            evt_state = state_for_stream_event(evt)
            if evt.get('type') in {'tts_segment_start', 'tts_error'}:
                yield frontend_state_event(
                    evt_state,
                    phase=str(evt.get('type') or 'tts'),
                    session_id=str(state.get('session_id') or ''),
                    turn_id=int(state.get('turn_id') or 0),
                    message=str(evt.get('error') or evt.get('text') or ''),
                    error_code='TTS_FAILED' if evt_state == 'error' else '',
                )
            if digital_human_streamer is not None and tts_streamer is not None:
                digital_human_streamer.enqueue_from_tts_event(evt, tts_streamer.segment_meta)
            yield evt
            if digital_human_streamer is not None and tts_streamer is not None:
                for dh_evt in digital_human_streamer.drain_events():
                    yield frontend_state_event(
                        state_for_stream_event(dh_evt),
                        phase=str(dh_evt.get('type') or 'digital_human'),
                        session_id=str(state.get('session_id') or ''),
                        turn_id=int(state.get('turn_id') or 0),
                        message='数字人片段状态更新',
                    )
                    yield dh_evt
        if digital_human_streamer is not None:
            for dh_evt in digital_human_streamer.drain_events():
                yield frontend_state_event(
                    state_for_stream_event(dh_evt),
                    phase=str(dh_evt.get('type') or 'digital_human'),
                    session_id=str(state.get('session_id') or ''),
                    turn_id=int(state.get('turn_id') or 0),
                    message='数字人片段状态更新',
                )
                yield dh_evt

    def _maybe_create_digital_human_segment_streamer(self, state: ChatState) -> Optional[DigitalHumanSegmentEventStreamer]:
        if not (
            DIGITAL_HUMAN_CLIENT_ENABLED
            and DIGITAL_HUMAN_2D_ENABLED
            and DIGITAL_HUMAN_2D_SEGMENT_MODE
            and (_is_flashhead_2d_mode(DIGITAL_HUMAN_MODE) or _is_realtime_2d_mode(DIGITAL_HUMAN_MODE))
        ):
            return None
        session_id = str(state.get('session_id') or 'default')
        return DigitalHumanSegmentEventStreamer(
            session_id=session_id,
            turn_id=int(state.get('turn_id') or 0),
            emotion=str(state.get('emotion') or 'neutral'),
            mode=DIGITAL_HUMAN_MODE,
            face_profile=get_active_digital_human_face(session_id) or {},
        )

    def _segment_stream_start_event(self, state: ChatState, streamer: DigitalHumanSegmentEventStreamer) -> Dict[str, Any]:
        return {
            'type': 'digital_human_start',
            'mode': DIGITAL_HUMAN_MODE,
            'session_id': str(state.get('session_id') or 'default'),
            'flashhead_session_id': streamer.flashhead_session_id if _is_flashhead_2d_mode(DIGITAL_HUMAN_MODE) else '',
            'turn_id': int(state.get('turn_id') or 0),
            'segment_mode': True,
            'stream_url': f'/ws/avatar/{str(state.get("session_id") or "default")}' if _is_realtime_2d_mode(DIGITAL_HUMAN_MODE) else '',
            'stream_mode': 'websocket' if _is_realtime_2d_mode(DIGITAL_HUMAN_MODE) else '',
            'message': '2D 数字人已切换为 LiveTalking + MuseTalk 1.5 实时流模式。' if _is_realtime_2d_mode(DIGITAL_HUMAN_MODE) else '2D 数字人已切换为音频片段驱动的视频片段队列模式。',
        }

    def _run_full_digital_human_stream(self, state: ChatState, *, fallback_full_video: bool = False) -> Iterator[Dict[str, Any]]:
        t_dh = time.perf_counter()
        start_evt = {
            'type': 'digital_human_start',
            'mode': DIGITAL_HUMAN_MODE,
            'session_id': str(state.get('session_id') or 'default'),
            'turn_id': int(state.get('turn_id') or 0),
        }
        if fallback_full_video:
            start_evt['fallback_full_video'] = True
            start_evt['message'] = '片段模式未成功生成视频，回退到整段 2D 数字人视频生成。'
        yield start_evt
        state['digital_human'] = _generate_digital_human(state)
        state['digital_human_video_url'] = str((state.get('digital_human') or {}).get('video_url') or '')
        state['node_timings'] = list(state.get('node_timings') or []) + timing_chunk('digital_human_http', t_dh)
        payload = dict(state.get('digital_human') or {})
        payload.setdefault('turn_id', int(state.get('turn_id') or 0))
        payload.setdefault('session_id', str(state.get('session_id') or 'default'))
        if fallback_full_video:
            payload['fallback_full_video'] = True
        yield {'type': 'digital_human_done', **payload}

    def _drain_segment_streamer_after_done(
        self,
        state: ChatState,
        streamer: Optional[DigitalHumanSegmentEventStreamer],
    ) -> Iterator[Dict[str, Any]]:
        if streamer is None or not streamer.enabled:
            return
        streamer.finish()
        for evt in streamer.iter_until_done():
            yield evt
        if streamer.should_fallback_full_video():
            yield from self._run_full_digital_human_stream(state, fallback_full_video=True)

    def _tts_policy_for_state(self, state: ChatState) -> Dict[str, Any]:
        slots = state.get('slots') or {}
        content_type = ''
        if isinstance(slots, dict):
            content_type = str(slots.get('content_type') or slots.get('service_type') or '')
        return get_tts_speak_policy(
            str(state.get('intent') or 'chat'),
            str(state.get('risk_level') or 'low'),
            content_type,
        )

    def iter_stream_events(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        extra_node_timings_prefix: Optional[List[Dict[str, Any]]] = None,
        trace_source: str = 'text_stream',
        emotion_preset: Optional[str] = None,
    ) -> Iterator[dict]:
        """NDJSON 流：先 optional token，最后一条 type=done 与 /api/chat/text 对齐。"""
        t_wall = time.perf_counter()
        s = self._init_run_state(session_id, user_text, units)
        voice_profile = get_active_voice_profile(session_id)
        digital_human_segment_streamer = self._maybe_create_digital_human_segment_streamer(s)
        if voice_profile:
            s['tts_mode'] = 'voice_clone'
            s['tts_voice_clone'] = dict(voice_profile)
        if emotion_preset:
            s['emotion_preset'] = emotion_preset
        yield frontend_state_event('thinking', phase='chat.accepted', session_id=session_id, message='请求已进入 LangGraph 主流程')
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            yield self._segment_stream_start_event(s, digital_human_segment_streamer)

        # final ReACT runtime path for streaming endpoints: use the same compiled
        # graph as /api/chat/text instead of the legacy hand-written fixed chain.
        s = self._app.invoke(s)
        tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
        tts_streamer.push_final_text(s.get('response', ''))
        for evt in self._iter_tts_events_with_first_audio(
            s,
            tts_streamer.iter_until_done(),
            t_wall,
            tts_streamer=tts_streamer,
            digital_human_streamer=digital_human_segment_streamer,
        ):
            yield evt
        _attach_tts_state(s, tts_streamer)
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            s['digital_human'] = digital_human_segment_streamer.snapshot()
            s['digital_human_video_url'] = ''
        else:
            yield from self._run_full_digital_human_stream(s)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'final_react stream done session=%s graph=%s flow=%s wall_ms=%.2f trace=%s',
            session_id,
            s.get('graph_source', 'cognitive_module.main.ChatGraph'),
            s.get('flow_version', 'final_react'),
            pipeline_wall_ms,
            json.dumps(s.get('react_trace', []), ensure_ascii=False),
        )
        yield self._stream_emit_done(
            session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
        )
        yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
        return

        s = merge_chat_state_timings(s, self._node_timed('dialect_normalizer', self._dialect_normalizer_node, s))
        s = merge_chat_state_timings(s, self._node_timed('emotion', self._emotion_node, s))
        s = merge_chat_state_timings(s, self._node_timed('intent_slot', self._intent_slot_node, s))
        if s.get('terminal_response'):
            tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
            tts_streamer.push_final_text(s.get('response') or s.get('terminal_response') or '')
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream terminal response session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return
        if s.get('need_clarification'):
            s = merge_chat_state_timings(s, self._node_timed('clarify', self._clarify_node, s))
            tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream clarify session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        if s.get('next_node') == 'memory_writer' or s.get('intent') == 'memory_update':
            s = merge_chat_state_timings(s, self._node_timed('memory_writer', self._memory_writer_node, s))
            s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
            tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            logger.info('stream memory_write session=%s wall_ms=%.2f', session_id, pipeline_wall_ms)
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        s = merge_chat_state_timings(s, self._node_timed('memory_retriever', self._memory_retriever_node, s))
        s = merge_chat_state_timings(s, self._node_timed('tool_router', self._tool_router_node, s))
        if s.get('need_external_search'):
            yield frontend_state_event(
                'tool_calling',
                phase='mcp.route',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='准备调用内容服务',
                detail=s.get('tool_router_decision') or {},
            )
        s = merge_chat_state_timings(s, self._node_timed('units', self._units_node, s))
        s = merge_chat_state_timings(s, self._node_timed('action', self._action_node, s))
        if s.get('high_risk_intervention'):
            yield frontend_state_event(
                'alerting',
                phase='notification.high_risk',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='已进入高风险通知闭环',
                detail=s.get('notification_result') or s.get('action_plan') or {},
            )
        s = merge_chat_state_timings(s, self._node_timed('mcp_content', self._mcp_content_node, s))
        if s.get('external_search_failed'):
            yield frontend_state_event(
                'error',
                phase='mcp.result',
                session_id=session_id,
                turn_id=int(s.get('turn_id') or 0),
                message='内容服务调用失败',
                error_code='MCP_FAILED',
                detail=s.get('mcp_result') or {},
            )

        prep = self._respond_prepare_before_llm(s)
        if prep[0] == 'memory':
            s = merge_chat_state_timings(s, {'node_timings': prep[1]})
            s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
            tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
            tts_streamer.push_final_text(s.get('response', ''))
            for evt in self._iter_tts_events_with_first_audio(
                s,
                tts_streamer.iter_until_done(),
                t_wall,
                tts_streamer=tts_streamer,
                digital_human_streamer=digital_human_segment_streamer,
            ):
                yield evt
            _attach_tts_state(s, tts_streamer)
            if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
                s['digital_human'] = digital_human_segment_streamer.snapshot()
                s['digital_human_video_url'] = ''
            else:
                yield from self._run_full_digital_human_stream(s)
            pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
            yield self._stream_emit_done(
                session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
            )
            yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)
            return

        info = prep[1]
        t_llm = time.perf_counter()
        llm_first_token_ms: Optional[float] = None
        pieces: List[str] = []
        llm_delta_count = 0
        llm_meta = 'ok stream'
        tts_streamer = TTSAudioEventStreamer(session_id, s.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(s))
        tts_streamer.push_quick_ack(choose_quick_ack_text(s))
        try:
            llm_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()

            def _produce_llm_stream() -> None:
                try:
                    for token_piece in iter_llm_stream_token_text(info['prompt']):
                        llm_queue.put(('token', token_piece))
                    llm_queue.put(('done', None))
                except Exception as exc:
                    llm_queue.put(('error', exc))

            llm_thread = threading.Thread(
                target=_produce_llm_stream,
                name=f'llm-stream-{session_id}',
                daemon=True,
            )
            llm_thread.start()
            llm_done = False
            while not llm_done:
                for evt in self._iter_tts_events_with_first_audio(
                    s,
                    tts_streamer.drain_events(),
                    t_wall,
                    tts_streamer=tts_streamer,
                    digital_human_streamer=digital_human_segment_streamer,
                ):
                    yield evt
                try:
                    kind, value = llm_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == 'done':
                    llm_done = True
                    continue
                if kind == 'error':
                    raise value
                piece = _to_simplified_chinese(str(value or ''))
                if piece:
                    if llm_first_token_ms is None:
                        llm_first_token_ms = round((time.perf_counter() - t_llm) * 1000, 2)
                    llm_delta_count += 1
                    pieces.append(piece)
                    yield {'type': 'token', 'text': piece}
                    tts_streamer.push_delta(piece)
                    for evt in self._iter_tts_events_with_first_audio(
                        s,
                        tts_streamer.drain_events(),
                        t_wall,
                        tts_streamer=tts_streamer,
                        digital_human_streamer=digital_human_segment_streamer,
                    ):
                        yield evt
            llm_thread.join(timeout=0.1)
            answer = _to_simplified_chinese(''.join(pieces).strip() or '我在认真听，请再说一次。')
        except Exception as e:
            logger.warning('llm stream failed session=%s err=%s', session_id, e)
            answer = _to_simplified_chinese(f'LLM流式异常：{e}')
            llm_meta = f'stream_fail {e}'
            if not pieces:
                tts_streamer.push_final_text(answer)
        llm_total_ms = round((time.perf_counter() - t_llm) * 1000, 2)
        llm_chunk = timing_chunk_elapsed('respond.llm', llm_total_ms)
        if llm_first_token_ms is not None:
            s['node_timings'] = list(s.get('node_timings') or []) + [ {'node': 'respond.llm_first_token', 'elapsed_ms': llm_first_token_ms} ]
        tts_streamer.mark_original_text(answer)
        tts_streamer.finish_text()
        for evt in self._iter_tts_events_with_first_audio(
            s,
            tts_streamer.iter_until_done(),
            t_wall,
            tts_streamer=tts_streamer,
            digital_human_streamer=digital_human_segment_streamer,
        ):
            yield evt
        fin = self._respond_finalize_after_llm(s, info, answer, llm_meta, llm_chunk)
        s = merge_chat_state_timings(s, fin)
        s = merge_chat_state_timings(s, self._node_timed('memory_writer', self._memory_writer_node, s))
        s = merge_chat_state_timings(s, self._node_timed('memory_cleanup', self._memory_cleanup_node, s))
        _attach_tts_state(s, tts_streamer)
        tts_metrics = dict(s.get('tts_stream_metrics') or {})
        first_audio_output_ms = self._first_audio_output_ms(s)
        s['stream_metrics'] = {
            'llm_request_start_ms': 0.0,
            'llm_first_token_ms': llm_first_token_ms,
            'llm_text_done_ms': llm_total_ms,
            'llm_total_ms': llm_total_ms,
            'llm_output_chars': len(answer),
            'llm_delta_count': llm_delta_count,
            **tts_metrics,
        }
        if first_audio_output_ms is not None:
            s['stream_metrics']['first_audio_output_ms'] = first_audio_output_ms
            s['stream_metrics']['user_perceived_first_audio_ms'] = first_audio_output_ms
        extra_timing = []
        if tts_metrics.get('first_sentence_emit_ms') is not None:
            extra_timing.append({'node': 'text_queue.first_sentence_emit', 'elapsed_ms': float(tts_metrics['first_sentence_emit_ms'])})
        if tts_metrics.get('text_queue_done_ms') is not None:
            extra_timing.append({'node': 'text_queue.done', 'elapsed_ms': float(tts_metrics['text_queue_done_ms'])})
        if tts_metrics.get('tts_first_audio_ms') is not None:
            extra_timing.append({'node': 'tts.first_audio', 'elapsed_ms': float(tts_metrics['tts_first_audio_ms'])})
        extra_timing.append({'node': 'tts_synthesize', 'elapsed_ms': float(tts_metrics.get('tts_total_ms') or 0.0)})
        extra_timing.append({'node': 'audio_push', 'elapsed_ms': float(tts_metrics.get('audio_push_done_ms') or 0.0)})
        s['node_timings'] = list(s.get('node_timings') or []) + extra_timing
        if digital_human_segment_streamer is not None and digital_human_segment_streamer.enabled:
            s['digital_human'] = digital_human_segment_streamer.snapshot()
            s['digital_human_video_url'] = ''
        else:
            yield from self._run_full_digital_human_stream(s)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        logger.info(
            'stream chat done session=%s wall_ms=%.2f',
            session_id,
            pipeline_wall_ms,
        )
        yield self._stream_emit_done(
            session_id, user_text, s, pipeline_wall_ms, trace_source, extra_node_timings_prefix
        )
        yield from self._drain_segment_streamer_after_done(s, digital_human_segment_streamer)

    def run(
        self,
        session_id: str,
        user_text: str,
        units: Optional[Dict[str, Any]] = None,
        emotion_preset: Optional[str] = None,
    ) -> dict:
        """对外入口：执行整图，返回 session_id、user_text、response（不含 emotion）。"""
        init_state = self._init_run_state(session_id, user_text, units)
        if emotion_preset:
            init_state['emotion_preset'] = emotion_preset
        t_wall = time.perf_counter()
        result = self._app.invoke(init_state)
        voice_profile = get_active_voice_profile(session_id)
        result['response'] = _to_simplified_chinese(result.get('response', ''))
        result['final_response'] = _to_simplified_chinese(result.get('final_response') or result.get('response', ''))
        if TTS_STREAM_ENABLED and result.get('response'):
            t_tts = time.perf_counter()
            tts_streamer = TTSAudioEventStreamer(session_id, result.get('emotion', 'neutral'), voice_profile, self._tts_policy_for_state(result))
            tts_streamer.push_final_text(result.get('response', ''))
            for _ in tts_streamer.iter_until_done():
                pass
            _attach_tts_state(result, tts_streamer)
            result['node_timings'] = list(result.get('node_timings') or []) + timing_chunk('tts_synthesize', t_tts)
            tts_metrics = dict(result.get('tts_stream_metrics') or {})
            if tts_metrics.get('audio_push_first_chunk_ms') is not None:
                first_audio_output_ms = round((t_tts - t_wall) * 1000 + float(tts_metrics.get('audio_push_first_chunk_ms') or 0.0), 2)
                result['_first_audio_output_ms'] = first_audio_output_ms
                result['stream_metrics'] = {
                    **dict(result.get('stream_metrics') or {}),
                    'first_audio_output_ms': first_audio_output_ms,
                    'user_perceived_first_audio_ms': first_audio_output_ms,
                }
                result['node_timings'] = list(result.get('node_timings') or []) + [
                    {'node': 'user.first_audio_output', 'elapsed_ms': first_audio_output_ms}
                ]
        t_dh = time.perf_counter()
        result['digital_human'] = _generate_digital_human(result)
        result['digital_human_video_url'] = str((result.get('digital_human') or {}).get('video_url') or '')
        result['node_timings'] = list(result.get('node_timings') or []) + timing_chunk('digital_human_http', t_dh)
        pipeline_wall_ms = (time.perf_counter() - t_wall) * 1000
        timings = list(result.get('node_timings') or [])
        timing_md = build_timing_markdown(timings, pipeline_wall_ms)
        write_node_timing_trace('text', session_id, user_text, pipeline_wall_ms, timing_md)
        logger.info(
            'pipeline_wall_ms=%.2f node_timings=%s',
            pipeline_wall_ms,
            json.dumps(timings, ensure_ascii=False),
        )
        result['response'] = _to_simplified_chinese(result.get('response', ''))
        result['final_response'] = _to_simplified_chinese(result.get('final_response') or result.get('response', ''))
        return {
            'session_id': session_id,
            'user_text': user_text,
            'response': result['response'],
            'final_response': result.get('final_response', result['response']),
            'flow_version': result.get('flow_version', 'final_react'),
            'graph_version': result.get('flow_version', 'final_react'),
            'final_react_enabled': bool(result.get('final_react_enabled', True)),
            'graph_source': result.get('graph_source', 'cognitive_module.main.ChatGraph'),
            'decision_result': result.get('decision_result', {}),
            'tts_audio_url': result.get('tts_audio_url', ''),
            'tts_audio_urls': result.get('tts_audio_urls', []),
            'tts_text': result.get('tts_text', ''),
            'tts_mode': result.get('tts_mode', 'preset'),
            'tts_segments': result.get('tts_segments', []),
            'tts_stream_metrics': result.get('tts_stream_metrics', {}),
            'stream_metrics': result.get('stream_metrics', {}),
            'voice_output': result.get('voice_output', ''),
            'digital_human': result.get('digital_human', {}),
            'digital_human_video_url': result.get('digital_human_video_url', ''),
            'risk_level': result.get('risk_level', 'low'),
            'emotion': result.get('emotion', 'neutral'),
            'intent': result.get('intent', 'chat'),
            'slots': result.get('slots', {}),
            'missing_slots': result.get('missing_slots', []),
            'weather_city_source': result.get('weather_city_source', ''),
            'units_result': result.get('units_result', {}),
            'units_alerts': result.get('units_alerts', []),
            'units_model': result.get('units_model', {}),
            'sensor_risk_context': result.get('sensor_risk_context', {}),
            'action_result': result.get('action_result', ''),
            'action_plan': result.get('action_plan', {}),
            'notification_result': result.get('notification_result', {}),
            'high_risk_notification': result.get('high_risk_notification', {}),
            'mcp_context': result.get('mcp_context', ''),
            'mcp_request': result.get('mcp_request', {}),
            'mcp_result': result.get('mcp_result', {}),
            'reminder_precheck': result.get('reminder_precheck', {}),
            'reminders': (result.get('tool_results') or {}).get('reminders', []) if isinstance(result.get('tool_results'), dict) else [],
            'mcp_search_query': result.get('mcp_search_query', ''),
            'mcp_tool_name': result.get('mcp_tool_name', ''),
            'tool_router_decision': result.get('tool_router_decision', {}),
            'need_external_search': result.get('need_external_search', False),
            'need_tool': result.get('need_tool', False),
            'tool_type': result.get('tool_type', 'none'),
            'tool_name': result.get('tool_name', ''),
            'tool_query': result.get('tool_query', ''),
            'tool_used': bool(int(result.get('tool_rounds') or 0) > 0 or result.get('mcp_result') or result.get('tool_results')),
            'tool_rounds': int(result.get('tool_rounds') or 0),
            'tool_result_summary': str((result.get('mcp_result') or {}).get('preview_text') or (result.get('mcp_result') or {}).get('answer') or ''),
            'research_trace': result.get('research_trace', []),
            'evidence_items': result.get('evidence_items', []),
            'resolved_facts': result.get('resolved_facts', {}),
            'missing_facts': result.get('missing_facts', []),
            'answerability': result.get('answerability', {}),
            'search_used': result.get('tool_type') == 'tavily_search' or result.get('tool_needed') == 'tavily_search',
            'tool_needed': result.get('tool_needed', 'none'),
            'external_search_failed': result.get('external_search_failed', False),
            'memory_retrieved': result.get('memory_retrieved', {}),
            'memory_used': bool(int(result.get('memory_rounds') or 0) > 0 and not bool((result.get('memory_retrieved') or {}).get('skipped'))),
            'memory_rounds': int(result.get('memory_rounds') or 0),
            'memory_query': result.get('memory_query', ''),
            'memory_result_summary': str((result.get('memory_retrieved') or {}).get('summary') or ''),
            'react_trace': result.get('react_trace', []),
            'high_risk_triggered': bool(result.get('high_risk_intervention') or result.get('risk_level') == 'high'),
            'errors': result.get('errors', []),
            'memory_cleanup': result.get('memory_cleanup', {}),
            'memory_cleanup_status': result.get('memory_cleanup', {}),
            'pending_clarification': result.get('pending_clarification', {}),
            'utterance_type': result.get('utterance_type', 'unknown'),
            'should_write_memory': result.get('should_write_memory', False),
            'should_execute_action': result.get('should_execute_action', False),
            'requires_clarification': result.get('requires_clarification', False),
            'memory_candidates': result.get('memory_candidates', []),
            'raw_text': result.get('raw_text', user_text),
            'pending_before': result.get('pending_before', {}),
            'llm_prompt_summary': result.get('llm_prompt_summary', ''),
            'llm_raw_output': result.get('llm_raw_output', ''),
            'intent_result_before_validation': result.get('intent_result_before_validation', {}),
            'intent_result_after_validation': result.get('intent_result_after_validation', {}),
            'schema_validation': result.get('schema_validation', {}),
            'route': [item.get('step') for item in result.get('react_trace', []) if isinstance(item, dict)] or result.get('route', []),
            'clarification_debug': result.get('clarification_debug', {}),
            'clarification_resolved': result.get('clarification_resolved', False),
            'clarification_cancelled': result.get('clarification_cancelled', False),
            'clarification_switched_intent': result.get('clarification_switched_intent', False),
            'terminal_response': result.get('terminal_response', ''),
            'turn_id': result.get('turn_id', 0),
            'next_node': result.get('next_node', ''),
            'node_timings': timings,
            'latency_breakdown': {str(t.get('node')): t.get('elapsed_ms') for t in timings if isinstance(t, dict)},
            'pipeline_wall_ms': round(pipeline_wall_ms, 2),
        }


app = FastAPI(title='LangGraph ChatRobot')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])
_load_voice_profiles()
_load_digital_human_faces()
chat_graph = ChatGraph()
_frontend_candidates = [
    Path(__file__).resolve().parent / 'frontend',
    Path(__file__).resolve().parents[1] / 'frontend',
]
frontend_dir = next((it for it in _frontend_candidates if it.exists()), _frontend_candidates[0])
app.mount('/static', StaticFiles(directory=str(frontend_dir)), name='static')


@app.get('/')
def index() -> FileResponse:
    """返回 Web 前端入口页。"""
    return FileResponse(frontend_dir / 'index.html')


@app.get('/health')
def health() -> dict:
    """聚合本服务与 LLM/ASR 探活、检索配置、时钟与日志路径，并刷新 status 文件。"""
    memory_health = chat_graph.memory_health()
    data = {
        'chat_api': {'ok': True},
        'llm': check_service(LLM_URL, 'llm'),
        'asr': check_service(ASR_URL, 'asr'),
        'sensevoice_emotion': check_service(SENSEVOICE_EMOTION_URL, 'sensevoice_emotion'),
        'memory': memory_health,
        'search': {'provider': 'tavily', 'configured': bool(TAVILY_API_KEY)},
        'mcp_content': {
            'provider': 'tavily',
            'enabled': MCP_CONTENT_SEARCH_ENABLED,
            'configured': bool(TAVILY_API_KEY),
            'search_depth': TAVILY_SEARCH_DEPTH,
            'max_results': TAVILY_MAX_RESULTS,
        },
        'weather_cache': chat_graph.weather_cache_status(),
        'clock': {'tz': TZ_NAME, 'now': format_clock_context()},
        'log_files': {
            'chat': str(LOG_PATH),
            'search_pipeline': str(SEARCH_LOG_PATH),
            'memory_retrieval': str(MEMORY_RETRIEVAL_LOG_PATH),
            'node_timing': str(NODE_TIMING_LOG_PATH),
            'llm': '/app/logs/llm_service.log',
            'asr': '/app/logs/asr_service.log',
            'sensevoice_emotion': '/app/logs/sensevoice_emotion.log',
            'status': str(STATUS_PATH),
        },
    }
    write_status(data)
    return data


@app.get('/api/frontend/contract')
def frontend_contract() -> dict:
    """Stable contract consumed by real frontend devices before opening streams."""
    return {
        'ok': True,
        'transport': {
            'chat_stream': 'POST /api/chat/text/stream application/x-ndjson',
            'audio_stream': 'POST /api/chat/audio/stream multipart/form-data',
            'audio_chunk': 'POST /api/chat/audio/chunk multipart/form-data',
            'sensor_ingest': 'POST /api/sensors/units/ingest application/json',
        },
        'frontend_states': list(FRONTEND_STATES),
        'stream_event_types': [
            'state',
            'transcript',
            'token',
            'tts_segment_start',
            'audio_meta',
            'audio_chunk',
            'tts_segment_end',
            'tts_error',
            'digital_human_start',
            'digital_human_stream',
            'digital_human_segment_queued',
            'digital_human_segment',
            'digital_human_segment_error',
            'digital_human_segment_done',
            'digital_human_done',
            'done',
        ],
        'error_codes': ERROR_CODES,
        'privacy': {
            'redacted_fields': ['api_key', 'token', 'phone', 'address', 'reference_audio_path', 'reference_image_path'],
            'frontend_receives_secrets': False,
            'audio_and_face_files_are_runtime_artifacts': True,
        },
    }


@app.get('/api/memory/health')
def api_memory_health() -> dict:
    health = chat_graph.memory_health()
    ok = bool(health.get('ok'))
    return {
        'ok': ok,
        'mode': health.get('mode', 'fallback_in_memory'),
        'degraded': bool(health.get('degraded', not ok)),
        'reason': health.get('reason', ''),
        'last_error': health.get('last_error', health.get('reason', '')),
        'single_user_mode': bool(health.get('single_user_mode', SINGLE_USER_MODE)),
        'primary_user_id': str(health.get('primary_user_id', PRIMARY_USER_ID) or PRIMARY_USER_ID),
        'user_id_strategy': health.get('user_id_strategy', 'session_based'),
        'write_enabled': bool(health.get('write_enabled', False)),
        'retrieve_enabled': bool(health.get('retrieve_enabled', False)),
        'redis': health.get('redis', {}),
        'embedding': health.get('embedding', {}),
    }


@app.get('/api/memory/list')
def api_memory_list(user_id: str = '', limit: int = 50) -> dict:
    requested_user_id = requested_or_primary_user_id(user_id)
    if not requested_user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = resolve_session_id(requested_user_id)
    items = chat_graph.list_long_term_memories(resolved_user_id, limit=limit)
    return {'ok': True, 'user_id': requested_user_id, 'resolved_user_id': resolved_user_id, 'count': len(items), 'items': items}


@app.get('/api/reminders/list')
def api_reminders_list(session_id: str = '', user_id: str = '') -> dict:
    requested_user_id = requested_or_primary_user_id(user_id or session_id)
    if not requested_user_id:
        return {'ok': False, 'error': 'session_id or user_id is required'}
    resolved_user_id = resolve_session_id(requested_user_id)
    return chat_graph.list_reminders(resolved_user_id)


@app.get('/api/reminders/poll')
def api_reminders_poll(session_id: str = '', user_id: str = '') -> dict:
    requested_user_id = requested_or_primary_user_id(user_id or session_id)
    if not requested_user_id:
        return {'ok': False, 'should_speak': False, 'error': 'session_id or user_id is required'}
    resolved_user_id = resolve_session_id(requested_user_id)
    return chat_graph.poll_due_reminders(resolved_user_id)


@app.post('/api/memory/search')
def api_memory_search(payload: dict) -> dict:
    user_id = requested_or_primary_user_id((payload or {}).get('user_id'))
    query = str((payload or {}).get('query') or '').strip()
    top_k = int((payload or {}).get('top_k') or 5)
    if not user_id or not query:
        return {'ok': False, 'error': 'user_id and query are required'}
    resolved_user_id = resolve_session_id(user_id)
    items = chat_graph.search_long_term_memories(resolved_user_id, query, top_k=top_k)
    return {'ok': True, 'user_id': user_id, 'resolved_user_id': resolved_user_id, 'query': query, 'count': len(items), 'items': items}


@app.post('/api/memory/clear')
def api_memory_clear(payload: dict) -> dict:
    user_id = requested_or_primary_user_id((payload or {}).get('user_id'))
    if not user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = resolve_session_id(user_id)
    result = chat_graph.clear_long_term_memories(resolved_user_id)
    return {'ok': bool(result.get('ok', False)), 'user_id': user_id, 'resolved_user_id': resolved_user_id, **result}


@app.post('/api/memory/cleanup')
def api_memory_cleanup(payload: dict) -> dict:
    user_id = requested_or_primary_user_id((payload or {}).get('user_id'))
    if not user_id:
        return {'ok': False, 'error': 'user_id is required'}
    dry_run = bool((payload or {}).get('dry_run', False))
    limit_raw = (payload or {}).get('limit')
    try:
        limit = int(limit_raw) if limit_raw is not None else None
    except (TypeError, ValueError):
        limit = None
    resolved_user_id = resolve_session_id(user_id)
    result = chat_graph.cleanup_long_term_memories(resolved_user_id, dry_run=dry_run, limit=limit)
    return {'ok': bool(result.get('ok', False)), 'user_id': user_id, 'resolved_user_id': resolved_user_id, **result}


@app.delete('/api/memory/{memory_id}')
def api_memory_delete(memory_id: str, user_id: str = '') -> dict:
    requested_user_id = requested_or_primary_user_id(user_id)
    if not requested_user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = resolve_session_id(requested_user_id)
    result = chat_graph.delete_long_term_memory(resolved_user_id, memory_id)
    return {'ok': bool(result.get('ok', False)), 'user_id': requested_user_id, 'resolved_user_id': resolved_user_id, **result}


@app.post('/api/memory/write_test')
def api_memory_write_test(payload: dict) -> dict:
    user_id = requested_or_primary_user_id((payload or {}).get('user_id'))
    user_text = str((payload or {}).get('user_text') or '').strip()
    assistant_text = str((payload or {}).get('assistant_text') or '').strip()
    context = (payload or {}).get('context') or {}
    if not user_id or not user_text or not assistant_text:
        return {'ok': False, 'error': 'user_id, user_text and assistant_text are required'}
    try:
        resolved_user_id = resolve_session_id(user_id)
        result = chat_graph._mem0.write_memory(resolved_user_id, user_text, assistant_text, context=context if isinstance(context, dict) else None)
        return {
            'ok': bool(result.get('ok', True)),
            'user_id': user_id,
            'resolved_user_id': resolved_user_id,
            'backend': result.get('backend', chat_graph._memory_backend_mode),
            'extracted_memories': result.get('extracted_memories', []),
            'written_memories': result.get('written_memories', []),
            'errors': result.get('errors', []),
            **result,
        }
    except Exception as exc:
        logger.exception('memory write test failed: %s', exc)
        return {'ok': False, 'user_id': user_id, 'error': str(exc)}


@app.get('/ops/search-log')
def ops_search_log(lines: int = 80) -> dict:
    """返回 search_pipeline.log 尾部若干行，便于运维抽查。"""
    if not SEARCH_LOG_PATH.exists():
        return {'ok': False, 'error': 'search log not found'}
    raw = SEARCH_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 500)) :]
    return {'ok': True, 'path': str(SEARCH_LOG_PATH), 'tail': tail}


@app.get('/ops/memory-retrieval-log')
def ops_memory_retrieval_log(lines: int = 120) -> dict:
    """返回 memory_retrieval.log 尾部若干行（记忆检索 query + 命中条）。"""
    if not MEMORY_RETRIEVAL_LOG_PATH.exists():
        return {'ok': False, 'error': 'memory retrieval log not found'}
    raw = MEMORY_RETRIEVAL_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 800)) :]
    return {'ok': True, 'path': str(MEMORY_RETRIEVAL_LOG_PATH), 'tail': tail}


@app.get('/ops/status')
def ops_status() -> dict:
    """读取 health 最近一次写入的 JSON 快照。"""
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text(encoding='utf-8'))
    return {'error': 'status_not_ready'}


def _node_payload_to_state(payload: Dict[str, Any]) -> ChatState:
    """将节点调试请求转成 ChatState，允许调用方传入已有 state 做单节点替换测试。"""
    payload = payload or {}
    state_in = payload.get('state')
    text = str(payload.get('text') or payload.get('user_text') or '')
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    state = chat_graph._init_run_state(session_id, text or '你好', _coerce_units(payload))
    if isinstance(state_in, dict):
        state.update(state_in)
        state['session_id'] = resolve_session_id(state.get('session_id') or session_id)
        if text:
            state['user_text'] = text
    if payload.get('emotion_preset'):
        state['emotion_preset'] = str(payload.get('emotion_preset'))
    return state


def _node_response(node: str, state: ChatState, update: ChatState) -> dict:
    merged = merge_chat_state_timings(state, update)
    return {
        'ok': True,
        'node': node,
        'state': {k: v for k, v in merged.items() if k != 'node_timings'},
        'node_timings': merged.get('node_timings', []),
    }


@app.get('/api/graph/nodes')
def graph_nodes() -> dict:
    """返回流程图节点、当前实现状态和已暴露接口，供后续逐节点补全。"""
    nodes = []
    for item in FLOW_NODE_SERVICES:
        node = dict(item)
        if node['id'] == 'mcp_content':
            node['configured'] = bool(TAVILY_API_KEY)
            node['provider'] = 'tavily'
            node['enabled'] = MCP_CONTENT_SEARCH_ENABLED
        if node['id'] in {'asr_transcribe', 'emotion', 'tts_synthesis'}:
            node['service_url'] = ASR_URL
        if node['id'] == 'digital_human_http':
            node['service_url'] = os.getenv('VISION_SERVICE_URL', 'http://vision_service:8003')
            node['enabled'] = os.getenv('DIGITAL_HUMAN_ENABLED', '0').strip().lower() in ('1', 'true', 'yes')
        nodes.append(node)
    return {
        'ok': True,
        'flowchart': str(Path(__file__).resolve().parents[1] / 'final_ReACT.png'),
        'flow_version': 'final_react',
        'final_react_enabled': True,
        'graph_source': 'cognitive_module.main.ChatGraph',
        'runtime_entrypoint': 'cognitive_module.main:app -> chat_graph = ChatGraph()',
        'runtime_nodes': [
            'asr',
            'dialect_normalizer',
            'emotion',
            'units',
            'llm_decision_center',
            'completeness_judge',
            'clarification',
            'memory_need_judge',
            'memory_retriever',
            'memory_result_injection',
            'external_tool_need_judge',
            'tool_router',
            'tool_type_judge',
            'mcp_content',
            'tavily_search',
            'action',
            'tool_result_injection',
            'high_risk_judge',
            'high_risk_intervention',
            'response_generator',
            'memory_writer',
            'memory_cleanup',
        ],
        'nodes': nodes,
        'missing_or_placeholder': [
            n for n in nodes
            if (not n.get('implemented')) or str(n.get('status', '')).startswith(('stub', 'disabled', 'exposed_placeholder'))
        ],
    }


@app.post('/api/graph/diagnose')
def graph_diagnose(payload: dict) -> dict:
    """运行一次文本链路并返回流程图节点耗时，方便定位卡在哪个节点。"""
    units = _coerce_units(payload)
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    text = str(payload.get('text') or payload.get('user_text') or '你好').strip() or '你好'
    pending_before = chat_graph._pending_clarifications.get(session_id)
    out = chat_graph.run(session_id, text, units=units)
    pending_after = chat_graph._pending_clarifications.get(session_id)
    return {
        'ok': True,
        'raw_text': text,
        'pending_before': pending_before or {},
        'llm_prompt_summary': out.get('llm_prompt_summary', ''),
        'llm_raw_output': out.get('llm_raw_output', ''),
        'intent_result_before_validation': out.get('intent_result_before_validation', {}),
        'intent_result_after_validation': out.get('intent_result_after_validation', {}),
        'schema_validation': {
            'intent_allowed': bool((out.get('schema_validation') or {}).get('intent_allowed', True)),
            'missing_slots_recomputed': bool((out.get('schema_validation') or {}).get('missing_slots_recomputed', True)),
        },
        'route': out.get('route', []),
        'final_response': out.get('response', ''),
        'pending_after': pending_after or {},
        'utterance_type': out.get('utterance_type', 'unknown'),
        'intent': out.get('intent', 'chat'),
        'should_write_memory': out.get('should_write_memory', False),
        'should_execute_action': out.get('should_execute_action', False),
        'intent_strength': out.get('intent_strength', 'soft'),
        'is_action_request': out.get('is_action_request', False),
        'memory_candidate': out.get('memory_candidate', False),
        'requires_clarification': out.get('requires_clarification', False),
        'memory_candidates': out.get('memory_candidates', []),
        'memory_retrieved': out.get('memory_retrieved', {}),
        'final_slots': out.get('slots', {}),
        'next_node': out.get('next_node', ''),
        'pending_clarification': out.get('pending_clarification', {}),
        **out,
        'flowchart_timings': aggregate_timings_for_flowchart(out.get('node_timings', [])),
        'pending_clarification_after': pending_after or {},
    }


@app.post('/api/session/clear')
def clear_session(payload: dict) -> dict:
    """清理指定会话的澄清状态、短期记忆和音频分片缓存，用于调试前端对话污染。"""
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    chat_graph._pending_clarifications.pop(session_id, None)
    chat_graph._session_memory.pop(session_id, None)
    chat_graph._session_turns.pop(session_id, None)
    clear_audio_session(session_id)
    return {'ok': True, 'session_id': session_id}


@app.post('/api/nodes/{node_name}')
def run_graph_node(node_name: str, payload: dict) -> dict:
    """单节点调试接口。传入 text/session_id/units/state，返回该节点更新后的 ChatState。"""
    aliases = {
        'normalizer': 'dialect_normalizer',
        'intent': 'intent_slot',
        'slot': 'intent_slot',
        'clarification': 'clarify',
        'action': 'action_executor',
        'action_result': 'action_executor',
        'mcp': 'mcp_content',
        'search': 'mcp_content',
        'llm': 'llm_decision_hub',
        'high_risk': 'high_risk_intervention',
        'memory': 'memory_retriever',
        'write_memory': 'memory_writer',
        'cleanup_memory': 'memory_cleanup',
        'memory_cleaner': 'memory_cleanup',
    }
    node = aliases.get(node_name, node_name)
    state = _node_payload_to_state(payload or {})
    if node == 'dialect_normalizer':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._dialect_normalizer_node, state))
    if node == 'emotion':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._emotion_node, state))
    if node == 'intent_slot':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._intent_slot_node, state))
    if node == 'clarify':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._clarify_node, state))
    if node == 'memory_retriever':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._memory_retriever_node, state))
    if node == 'units':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._units_node, state))
    if node == 'action_executor':
        return _node_response(node, state, chat_graph._node_timed('action', chat_graph._action_node, state))
    if node == 'mcp_content':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._mcp_content_node, state))
    if node == 'llm_decision_hub':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._llm_decision_hub_node, state))
    if node == 'response_generator':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._response_generator_node, state))
    if node == 'high_risk_intervention':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._high_risk_node, state))
    if node == 'memory_writer':
        user_text = state.get('user_text', '')
        assistant_text = str((payload or {}).get('assistant_text') or state.get('response') or '')
        if assistant_text:
            state['response'] = assistant_text
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._memory_writer_node, state))
    if node == 'memory_cleanup':
        return _node_response(node, state, chat_graph._node_timed(node, chat_graph._memory_cleanup_node, state))
    if node == 'tts_synthesis':
        return {
            'ok': True,
            'node': node,
            'implemented': True,
            'expected_request': {'text': '要合成的回复文本', 'speaker': 'default', 'emotion': 'neutral', 'voice_id': 'optional'},
            'expected_stream_events': ['tts_segment_queued', 'tts_segment_start', 'audio_meta', 'audio_chunk', 'tts_segment_end'],
            'service_url': SPEECH_SERVICE_URL,
            'note': '聊天流中已接入文本分句 + Qwen3-TTS PCM 分片推送；speech_service 同时保留 /tts/synthesize 和 /tts/synthesize_pcm。',
        }
    if node == 'digital_human_http':
        payload_state = dict(state)
        if not payload_state.get('response'):
            payload_state['response'] = str((payload or {}).get('text') or payload_state.get('user_text') or '')
        if (payload or {}).get('audio_url'):
            payload_state['tts_audio_url'] = str((payload or {}).get('audio_url') or '')
            payload_state['tts_audio_urls'] = [payload_state['tts_audio_url']]
        result = _generate_digital_human(payload_state)
        return {
            'ok': bool(result.get('ok')),
            'node': node,
            'implemented': True,
            'state': {**payload_state, 'digital_human': result, 'digital_human_video_url': result.get('video_url', '')},
            'result': result,
            'expected_request': {'text': '回复文本', 'emotion': 'neutral', 'audio_url': '/audio/example.wav'},
            'expected_response': {'ok': True, 'video_url': '/outputs/example.mp4'},
            'service_url': VISION_SERVICE_URL,
            'note': '已接入 vision_service；上传真人照片后会随请求传入 FlashHead 生成说话视频。',
        }
    return {
        'ok': False,
        'error': f'unknown node: {node_name}',
        'available_nodes': [n['id'] for n in FLOW_NODE_SERVICES],
    }


@app.post('/api/sensors/units/ingest')
def ingest_units_sensor_data(payload: dict) -> dict:
    """External edge-sensor ingress for UniTS risk context without triggering chat/actions."""
    payload = payload or {}
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    units_payload = payload.get('units') if isinstance(payload.get('units'), dict) else {
        key: value
        for key, value in payload.items()
        if key not in {'session_id', 'user_id', 'metadata'}
    }
    t0 = time.perf_counter()
    try:
        detected = chat_graph._units_detector.detect(units_payload, session_id=session_id)
    except TypeError:
        detected = chat_graph._units_detector.detect(units_payload)
    return {
        'ok': True,
        'session_id': session_id,
        'node': 'units',
        'sensor_risk_context': detected.get('sensor_risk_context', {}),
        'units_result': detected.get('units_result') or detected,
        'units_model': detected.get('model', {}),
        'units_alerts': detected.get('alerts', []),
        'risk_level': detected.get('risk_level', 'normal'),
        'metadata': payload.get('metadata') if isinstance(payload.get('metadata'), dict) else {},
        'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2),
    }


@app.post('/api/notifications/test')
def api_notifications_test(payload: dict) -> dict:
    """Exercise notification loop without exposing raw contact or health data."""
    payload = payload or {}
    message = redact_text(payload.get('message') or '上线前通知链路测试', max_chars=200)
    target = str(payload.get('target') or os.getenv('NOTIFICATION_DEFAULT_TARGET', 'family_and_care_center'))
    channel = str(payload.get('channel') or os.getenv('NOTIFICATION_DEFAULT_CHANNEL', 'send_message'))
    result = send_message(
        channel=channel,
        target=target,
        message=message,
        metadata=redact_payload({
            'source': 'api_notifications_test',
            'session_id': payload.get('session_id', 'ops'),
            'risk_level': payload.get('risk_level', 'test'),
            'contact': payload.get('contact', ''),
        }),
    ).to_dict()
    return {
        'ok': bool(result.get('ok')),
        'frontend_state': 'idle' if result.get('ok') else 'alerting',
        'result': result,
    }


@app.post('/api/tts/voice/upload')
async def upload_tts_voice_reference(
    file: UploadFile = File(...),
    session_id: str = Form('default'),
    ref_text: str = Form(''),
) -> dict:
    """保存当前会话的 TTS 音色克隆参考音频。"""
    try:
        audio_bytes = await file.read()
        profile = save_voice_profile(
            session_id,
            audio_bytes,
            file.filename or 'reference.wav',
            file.content_type or '',
            ref_text=ref_text,
        )
        logger.info(
            'voice clone upload ok session=%s voice_id=%s file=%s bytes=%s duration=%s',
            profile.get('session_id'),
            profile.get('voice_id'),
            profile.get('filename'),
            profile.get('size_bytes'),
            profile.get('duration_sec'),
        )
        return {'ok': True, **profile}
    except ValueError as exc:
        logger.warning('voice clone upload rejected session=%s file=%s err=%s', session_id, file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception('voice clone upload failed session=%s file=%s: %s', session_id, file.filename, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post('/api/tts/voice/reset')
def reset_tts_voice(payload: dict | None = None) -> dict:
    """当前会话切回默认音色，不删除历史参考音频。"""
    payload = payload or {}
    return reset_voice_profile(str(payload.get('session_id') or 'default'))


@app.get('/api/tts/voice/status')
def tts_voice_status(session_id: str = 'default') -> dict:
    """查询当前会话是否启用了音色克隆。"""
    return get_voice_status(session_id)


@app.post('/api/digital-human/face/upload')
async def upload_digital_human_face(
    file: UploadFile = File(...),
    session_id: str = Form('default'),
) -> dict:
    """保存当前会话的 FlashHead 真人参考照片。"""
    try:
        image_bytes = await file.read()
        profile = save_digital_human_face_profile(
            session_id,
            image_bytes,
            file.filename or 'face.jpg',
            file.content_type or '',
        )
        logger.info(
            'digital human face upload ok session=%s face_id=%s file=%s bytes=%s',
            profile.get('session_id'),
            profile.get('face_id'),
            profile.get('filename'),
            profile.get('size_bytes'),
        )
        return {'ok': True, **profile}
    except ValueError as exc:
        logger.warning('digital human face upload rejected session=%s file=%s err=%s', session_id, file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception('digital human face upload failed session=%s file=%s: %s', session_id, file.filename, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post('/api/digital-human/face/reset')
def reset_digital_human_face(payload: dict | None = None) -> dict:
    """当前会话切回默认 FlashHead 参考图，不删除历史照片。"""
    payload = payload or {}
    return reset_digital_human_face_profile(str(payload.get('session_id') or 'default'))


@app.get('/api/digital-human/face/status')
def digital_human_face_status(session_id: str = 'default') -> dict:
    """查询当前会话是否启用了真人参考照片。"""
    return get_digital_human_face_status(session_id)


@app.get('/api/digital-human/face/file/{face_id}')
def digital_human_face_file(face_id: str) -> FileResponse:
    """返回当前保存的真人参考照片预览。"""
    with DIGITAL_HUMAN_FACE_LOCK:
        profile = dict(DIGITAL_HUMAN_FACE_PROFILES.get(face_id, {}))
    path = Path(str(profile.get('reference_image_path') or ''))
    if not profile or not path.exists():
        raise HTTPException(status_code=404, detail='face_image_not_found')
    return FileResponse(path, media_type=str(profile.get('content_type') or 'image/jpeg'))


@app.post('/api/chat/text')
def chat_text(payload: dict):
    """文本对话：body 含 session_id、text。"""
    units = _coerce_units(payload)
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    return chat_graph.run(session_id, payload.get('text', '').strip() or '你好', units=units)


@app.post('/api/chat/text/stream')
def chat_text_stream(payload: dict):
    """文本对话流式：NDJSON。含 type=token 的增量与最后一条 type=done（字段同 chat_text）。"""
    units = _coerce_units(payload)
    session_id = resolve_session_id(payload.get('session_id', 'default'))
    text = payload.get('text', '').strip() or '你好'

    def gen() -> Iterator[str]:
        for evt in chat_graph.iter_stream_events(session_id, text, units=units):
            yield json.dumps(evt, ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


@app.post('/api/chat/audio')
async def chat_audio(file: UploadFile = File(...), session_id: str = Form('default')):
    """上传音频 → ASR 与 SenseVoice 情绪（默认可并行）→ 与文本链路相同的图推理。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes,
        CHAT_AUDIO_ASR_EMOTION_PARALLEL,
        filename=file.filename,
        content_type=file.content_type,
        session_id=resolve_session_id(session_id),
        is_final=True,
        vad_verify=True,
    )
    pre_asr.extend(asr_emo_chunks)

    if ok_asr:
        t_norm = time.perf_counter()
        text = normalize_asr_text(raw_text)
        pre_asr.extend(timing_chunk('asr.normalize', t_norm))
        if not text.strip():
            text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
    else:
        text = '未检测到有效语音，请重试' if err_detail == 'vad_no_speech' else (f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown')

    out = chat_graph.run(resolve_session_id(session_id), text, emotion_preset=emotion_preset)
    pipeline_wall_ms = (time.perf_counter() - t_pipeline) * 1000
    merged = pre_asr + list(out.get('node_timings') or [])
    out['node_timings'] = merged
    timing_md = build_timing_markdown(merged, pipeline_wall_ms)
    write_node_timing_trace('audio', resolve_session_id(session_id), out.get('user_text', ''), pipeline_wall_ms, timing_md)
    out['pipeline_wall_ms'] = round(pipeline_wall_ms, 2)
    return out


@app.post('/api/chat/audio/stream')
async def chat_audio_stream(file: UploadFile = File(...), session_id: str = Form('default')):
    """上传音频 → ASR 与 SenseVoice（默认可并行）→ NDJSON 流；首行可为 transcript。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes,
        CHAT_AUDIO_ASR_EMOTION_PARALLEL,
        filename=file.filename,
        content_type=file.content_type,
        session_id=resolve_session_id(session_id),
        is_final=True,
        vad_verify=True,
    )
    pre_asr.extend(asr_emo_chunks)

    if ok_asr:
        t_norm = time.perf_counter()
        text = normalize_asr_text(raw_text)
        pre_asr.extend(timing_chunk('asr.normalize', t_norm))
        if not text.strip():
            text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
    else:
        text = '未检测到有效语音，请重试' if err_detail == 'vad_no_speech' else (f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown')

    sid = resolve_session_id(session_id)

    def gen() -> Iterator[str]:
        yield json.dumps(frontend_state_event('transcribing', phase='asr.final', session_id=sid, message='ASR final 文本已生成'), ensure_ascii=False) + '\n'
        yield json.dumps({'type': 'transcript', 'user_text': text, 'is_final': True}, ensure_ascii=False) + '\n'
        for evt in chat_graph.iter_stream_events(
            sid,
            text,
            extra_node_timings_prefix=pre_asr,
            trace_source='audio_stream',
            emotion_preset=emotion_preset,
        ):
            if evt.get('type') == 'done':
                wall = (time.perf_counter() - t_pipeline) * 1000
                evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
            yield json.dumps(evt, ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


@app.post('/api/chat/audio/chunk')
async def chat_audio_chunk(
    file: UploadFile = File(...),
    session_id: str = Form('default'),
    chunk_id: int = Form(0),
    is_final: bool = Form(False)
):
    """VAD流式支持：接收前端VAD分片的音频chunk，进行ASR并累积transcript。
    - chunk_id: 分片序号，用于调试
    - is_final: 是否为最后一个chunk（句子结束），触发完整对话流
    返回 NDJSON，支持实时transcript更新。目标单次ASR <800ms。
    """
    t_start = time.perf_counter()
    sid = resolve_session_id(session_id)
    pre_asr: List[Dict[str, Any]] = []
    logger.info('audio_chunk session=%s chunk=%s final=%s', sid, chunk_id, is_final)

    try:
        t_upload = time.perf_counter()
        audio_bytes = await file.read()
        pre_asr.extend(timing_chunk('asr.upload_read', t_upload))

        if not is_final:
            # 非 final VAD 片段只用于前端录音状态反馈；Qwen3-ASR 只跑 final，
            # 避免 partial 反复识别造成高延迟和重复转写污染。
            return {
                'type': 'partial_transcript',
                'user_text': '',
                'chunk_id': chunk_id,
                'is_final': False,
                'no_speech': False,
                'asr_skipped': True,
                'asr_ms': round((time.perf_counter() - t_start) * 1000, 2),
                'node_timings': pre_asr + [{'node': 'asr.partial_skipped', 'elapsed_ms': 0.0}],
            }

        # final chunk 才调用 Qwen3-ASR，并触发完整对话链路。
        ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
            audio_bytes,
            CHAT_AUDIO_ASR_EMOTION_PARALLEL,
            filename=file.filename,
            content_type=file.content_type,
            session_id=sid,
            chunk_id=chunk_id,
            is_final=is_final,
            vad_verify=True,
        )
        pre_asr.extend(asr_emo_chunks)

        no_speech = (not ok_asr and err_detail == 'vad_no_speech')
        if ok_asr:
            t_norm = time.perf_counter()
            raw_text = normalize_asr_text(raw_text)
            pre_asr.extend(timing_chunk('asr.normalize', t_norm))
            if not raw_text.strip():
                raw_text = f"ASR接口异常：{err_detail or 'empty_transcript'}"
        elif no_speech:
            raw_text = ''
        else:
            raw_text = f"ASR接口异常：{err_detail}" if err_detail else 'ASR接口异常：unknown'

        # 合并到session累积文本
        full_text = merge_incremental_transcript(sid, raw_text, is_final=is_final)

        if is_final:
            clear_audio_session(sid)  # 清理会话状态
            if no_speech and not full_text.strip():
                def gen_no_speech() -> Iterator[str]:
                    yield json.dumps(frontend_state_event('error', phase='asr.final', session_id=sid, message='未检测到有效语音', error_code='ASR_NO_SPEECH'), ensure_ascii=False) + '\n'
                    yield json.dumps({
                        'type': 'transcript',
                        'user_text': '未检测到有效语音，请重试',
                        'is_final': True,
                        'chunk_id': chunk_id,
                        'no_speech': True,
                    }, ensure_ascii=False) + '\n'

                return StreamingResponse(gen_no_speech(), media_type='application/x-ndjson; charset=utf-8')

            def gen() -> Iterator[str]:
                yield json.dumps(frontend_state_event('transcribing', phase='asr.final', session_id=sid, message='ASR final 文本已生成'), ensure_ascii=False) + '\n'
                yield json.dumps({
                    'type': 'transcript',
                    'user_text': full_text,
                    'is_final': True,
                    'chunk_id': chunk_id
                }, ensure_ascii=False) + '\n'

                for evt in chat_graph.iter_stream_events(
                    sid,
                    full_text,
                    extra_node_timings_prefix=pre_asr,
                    trace_source='audio_chunk_final',
                    emotion_preset=emotion_preset,
                ):
                    if evt.get('type') == 'done':
                        wall = (time.perf_counter() - t_start) * 1000
                        evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
                    yield json.dumps(evt, ensure_ascii=False) + '\n'
            return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')

    except Exception as e:
        logger.exception('audio_chunk failed session=%s chunk=%s: %s', sid, chunk_id, e)
        clear_audio_session(sid)
        return {
            'type': 'error',
            'error': str(e),
            'user_text': '语音识别异常，请重试'
        }
