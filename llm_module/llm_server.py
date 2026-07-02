"""LLM 文本生成微服务。

职责：
- 后端一：本地 Qwen2.5 GPTQ Int4（LLM_BACKEND=qwen25_text）。
- 后端二：智谱开放平台 GLM（LLM_BACKEND=zhipu_glm），无本地权重加载。
- 后端三：阿里云 DashScope OpenAI 兼容接口（LLM_BACKEND=dashscope，需 DASHSCOPE_API_KEY）。
- 后端四：DeepSeek 官方 OpenAI 兼容接口（LLM_BACKEND=deepseek，需 DEEPSEEK_API_KEY）。
- 提供健康检查、/v1/chat/completions（JSON 一次返回）与 /v1/chat/completions/stream（NDJSON 流式）。
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import requests
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

try:
    from llm_module.provider_config import (
        OpenAICompatibleProviderConfig,
        get_chat_provider_config,
        selected_chat_backend,
    )
except Exception:  # pragma: no cover - script-style import when cwd is llm_module
    from provider_config import (  # type: ignore
        OpenAICompatibleProviderConfig,
        get_chat_provider_config,
        selected_chat_backend,
    )

LOG_PATH = Path('/app/chatrobot_system/logs/llm_service.log')
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path(
    os.getenv(
        'LLM_MODEL_DIR',
        '/app/chatrobot_system/models/Qwen2.5-32B-Int4/Qwen/Qwen2___5-32B-Instruct-GPTQ-Int4',
    )
)
MODEL_ID = os.getenv('LLM_MODEL_ID', 'Qwen/Qwen2.5-32B-Instruct')
MAX_NEW_TOKENS = int(os.getenv('LLM_MAX_NEW_TOKENS', '96'))
LLM_TEMPERATURE = float(os.getenv('LLM_TEMPERATURE', '0.7'))
LLM_BACKEND = selected_chat_backend()
LLM_RESPONSE_MAX_CHARS = max(40, int(os.getenv('LLM_RESPONSE_MAX_CHARS', '120')))
LLM_RESPONSE_MAX_SENTENCES = max(1, min(8, int(os.getenv('LLM_RESPONSE_MAX_SENTENCES', '3'))))

DASHSCOPE_API_KEY = os.getenv('DASHSCOPE_API_KEY', '').strip()
DASHSCOPE_BASE_URL = os.getenv(
    'DASHSCOPE_BASE_URL',
    'https://dashscope.aliyuncs.com/compatible-mode/v1',
).strip().rstrip('/')
DASHSCOPE_HTTP_TIMEOUT = int(os.getenv('DASHSCOPE_HTTP_TIMEOUT', '120'))
# 决策中枢在 DashScope 上使用的模型名（默认同 LLM_MODEL_ID；可与 INTENT_LLM_MODEL 独立）
DASHSCOPE_LLM_MODEL = (os.getenv('DASHSCOPE_LLM_MODEL') or MODEL_ID).strip()
OPENAI_COMPAT_CHAT_PROVIDER = get_chat_provider_config()

ZHIPU_API_URL = os.getenv(
    'ZHIPU_API_URL', 'https://open.bigmodel.cn/api/paas/v4/chat/completions'
).strip()
ZHIPU_API_KEY = os.getenv('ZHIPU_API_KEY', '').strip()
ZHIPU_MODEL = os.getenv('ZHIPU_MODEL', 'glm-5-turbo').strip()
ZHIPU_STREAM = os.getenv('ZHIPU_STREAM', '').strip().lower() in ('1', 'true', 'yes')
ZHIPU_THINKING_ENABLED = os.getenv('ZHIPU_THINKING_ENABLED', '').strip().lower() in (
    '1',
    'true',
    'yes',
)  # 默认开启，支持 llm决策中枢 的复杂推理 (对齐 Mermaid 目标图)
ZHIPU_HTTP_TIMEOUT = int(os.getenv('ZHIPU_HTTP_TIMEOUT', '90'))
# 智谱侧 completion 上限（默认跟随 LLM_MAX_NEW_TOKENS，避免云端后端生成过长）
ZHIPU_MAX_TOKENS = int(os.getenv('ZHIPU_MAX_TOKENS', str(MAX_NEW_TOKENS)))
# 流式 NDJSON：合并小 delta，减少字间协议开销（0 表示仅按字符阈值刷）
STREAM_BATCH_MS = int(os.getenv('STREAM_BATCH_MS', '30'))
STREAM_BATCH_CHARS = max(1, int(os.getenv('STREAM_BATCH_CHARS', '16')))
LLM_DO_SAMPLE = os.getenv('LLM_DO_SAMPLE', '1').strip().lower() in ('1', 'true', 'yes', 'on')

ACTIVE_BACKEND_NAME_QWEN = 'qwen25_text'
ACTIVE_BACKEND_NAME_ZHIPU = 'zhipu_glm'
ACTIVE_BACKEND_NAME_DASHSCOPE = 'dashscope'
ACTIVE_BACKEND_NAME_DEEPSEEK = 'deepseek'
OPENAI_COMPATIBLE_BACKENDS = {ACTIVE_BACKEND_NAME_DASHSCOPE, ACTIVE_BACKEND_NAME_DEEPSEEK}


class LastNFileHandler(logging.FileHandler):
    """仅保留文件末尾最近 N 条日志记录。"""

    def __init__(self, filename: Path, n: int = 3, **kwargs):
        self._keep_n = max(1, n)
        super().__init__(filename, **kwargs)

    def emit(self, record: logging.LogRecord) -> None:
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


def _build_logger() -> logging.Logger:
    """初始化并返回服务日志器。"""
    service_logger = logging.getLogger('llm_service')
    service_logger.setLevel(logging.INFO)
    if service_logger.handlers:
        return service_logger

    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    file_handler = LastNFileHandler(LOG_PATH, n=3, mode='w', encoding='utf-8')
    file_handler.setFormatter(formatter)
    service_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    service_logger.addHandler(stream_handler)
    return service_logger


logger = _build_logger()

app = FastAPI(title='LLM Service')


class ChatReq(BaseModel):
    """LLM 请求体：单轮 prompt 字符串。"""

    prompt: str


TOKENIZER: Any = None
MODEL: Any = None
LOAD_ERROR: Optional[str] = None
ACTIVE_BACKEND: Optional[str] = None
ACTIVE_TARGET: Optional[str] = None


def _resolve_model_target() -> str:
    """优先加载本地目录，目录不可用时回退模型 ID。"""
    if MODEL_DIR.exists() and any(MODEL_DIR.iterdir()):
        return str(MODEL_DIR)
    return MODEL_ID


def _load_qwen25_text_model() -> tuple[Any, Any, str]:
    """加载 Qwen2.5 GPTQ Int4 模型与 tokenizer。"""
    import torch
    from transformers import AutoTokenizer

    try:
        from auto_gptq import AutoGPTQForCausalLM  # type: ignore
    except Exception:
        AutoGPTQForCausalLM = None  # type: ignore

    target = _resolve_model_target()
    logger.info('loading qwen2.5 text model from %s', target)
    if AutoGPTQForCausalLM is None:
        raise RuntimeError('auto-gptq is not installed')

    tokenizer = AutoTokenizer.from_pretrained(target, trust_remote_code=True)
    model = AutoGPTQForCausalLM.from_quantized(
        target,
        trust_remote_code=True,
        device_map='auto',
        use_safetensors=True,
    )
    model.eval()
    return tokenizer, model, target


def _build_messages(prompt: str) -> list[dict[str, str]]:
    """构造单轮聊天消息（与本地 Qwen chat 模板语义对齐）。"""
    return [
        {
            'role': 'system',
            'content': (
                '你是一个耐心、简洁的中文助手。'
                f'默认回答控制在 {LLM_RESPONSE_MAX_SENTENCES} 句以内、约 {LLM_RESPONSE_MAX_CHARS} 个中文字符以内；'
                '除非用户明确要求详细说明、故事或清单，否则不要长篇展开。'
            ),
        },
        {'role': 'user', 'content': prompt},
    ]


def _generate_answer_qwen(prompt: str) -> str:
    """本地 Qwen：执行一次生成并返回 assistant 文本。"""
    import torch

    messages = _build_messages(prompt)
    text = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = TOKENIZER([text], return_tensors='pt')
    inputs = {k: v.to(MODEL.device) for k, v in inputs.items()}

    with torch.no_grad():
        gen_kw: dict[str, Any] = {
            **inputs,
            'max_new_tokens': MAX_NEW_TOKENS,
            'do_sample': LLM_DO_SAMPLE,
        }
        if LLM_DO_SAMPLE:
            gen_kw['temperature'] = LLM_TEMPERATURE
        generated_ids = MODEL.generate(**gen_kw)
    answer_ids = generated_ids[0][inputs['input_ids'].shape[1]:]
    return TOKENIZER.decode(answer_ids, skip_special_tokens=True).strip()


def _extract_chat_completion_message_content(data: dict[str, Any]) -> str:
    """从 OpenAI/兼容 chat/completions 非流式 JSON 中取 assistant 文本。"""
    choices = data.get('choices') or []
    if not choices:
        return ''
    msg = (choices[0] or {}).get('message') or {}
    content = msg.get('content')
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        # 多段 content（如图文）；拼文本段
        parts: list[str] = []
        for it in content:
            if isinstance(it, dict) and it.get('type') == 'text':
                parts.append(str(it.get('text', '')))
            elif isinstance(it, str):
                parts.append(it)
        return ''.join(parts).strip()
    return ''


def _zhipu_request_payload(prompt: str, stream: bool) -> dict[str, Any]:
    body: dict[str, Any] = {
        'model': ZHIPU_MODEL,
        'messages': _build_messages(prompt),
        'temperature': LLM_TEMPERATURE,
        'max_tokens': max(1, min(ZHIPU_MAX_TOKENS, 65536)),
        'stream': stream,
    }
    if ZHIPU_THINKING_ENABLED:
        body['thinking'] = {'type': 'enabled'}
    return body


def _zhipu_parse_stream_line(line: str, buf: list[str]) -> None:
    """解析 SSE 单行，将 delta 文本追加到 buf。"""
    for piece in _openai_compatible_stream_line_text_deltas(line):
        buf.append(piece)


def _openai_compatible_stream_line_text_deltas(line: str) -> list[str]:
    """从 OpenAI 兼容 SSE 单行解析出 assistant 文本增量（智谱/DashScope 等）。"""
    line = line.strip()
    if not line.startswith('data:'):
        return []
    payload = line[5:].strip()
    if payload == '[DONE]':
        return []
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return []
    out: list[str] = []
    for choice in obj.get('choices') or []:
        delta = choice.get('delta') or {}
        piece = delta.get('content')
        if isinstance(piece, str) and piece:
            out.append(piece)
    return out


def _ndjson(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False) + '\n'


def _iter_ndjson_batched_text(piece_iter: Iterator[str]) -> Iterator[str]:
    """将上游细粒度文本合并后再输出 NDJSON token 行，降低字间事件频率。"""
    buf: list[str] = []
    t_batch = time.monotonic()
    batch_ms = STREAM_BATCH_MS / 1000.0 if STREAM_BATCH_MS > 0 else None

    def flush() -> Iterator[str]:
        nonlocal buf, t_batch
        if not buf:
            return
        yield _ndjson({'type': 'token', 'text': ''.join(buf)})
        buf = []
        t_batch = time.monotonic()

    for piece in piece_iter:
        if not piece:
            continue
        buf.append(piece)
        joined_len = sum(len(x) for x in buf)
        overdue = batch_ms is not None and (time.monotonic() - t_batch) >= batch_ms
        if joined_len >= STREAM_BATCH_CHARS or overdue:
            yield from flush()
    yield from flush()


def _zhipu_generate(prompt: str) -> tuple[str, Optional[str]]:
    """
    调用智谱 chat/completions。
    返回 (text, error)；error 为 None 表示成功。
    """
    if not ZHIPU_API_KEY:
        return '', 'ZHIPU_API_KEY missing'

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {ZHIPU_API_KEY}',
    }
    stream = ZHIPU_STREAM
    body = _zhipu_request_payload(prompt, stream=stream)

    try:
        r = requests.post(
            ZHIPU_API_URL,
            headers=headers,
            json=body,
            timeout=ZHIPU_HTTP_TIMEOUT,
            stream=stream,
        )
    except requests.RequestException as e:
        return '', f'zhipu_request_failed: {e}'

    if r.status_code != 200:
        return '', f'zhipu_http_{r.status_code}: {r.text[:800]}'

    if not stream:
        try:
            data = r.json()
        except json.JSONDecodeError as e:
            return '', f'zhipu_invalid_json: {e}'
        text = _extract_chat_completion_message_content(data)
        if not text:
            return '', f'zhipu_empty_content: {str(data)[:500]}'
        return text, None

    buf: list[str] = []
    for raw in r.iter_lines(decode_unicode=True):
        if raw is None:
            continue
        _zhipu_parse_stream_line(raw, buf)
    text = ''.join(buf).strip()
    if not text:
        return '', 'zhipu_stream_empty_content'
    return text, None


def _dashscope_chat_url() -> str:
    return f'{DASHSCOPE_BASE_URL}/chat/completions'


def _dashscope_request_payload(prompt: str, stream: bool) -> dict[str, Any]:
    return {
        'model': DASHSCOPE_LLM_MODEL,
        'messages': _build_messages(prompt),
        'temperature': LLM_TEMPERATURE,
        'max_tokens': max(1, min(MAX_NEW_TOKENS, 8192)),
        'stream': stream,
        'enable_thinking': False,
    }


def _compatible_request_payload(
    provider: OpenAICompatibleProviderConfig,
    prompt: str,
    stream: bool,
) -> dict[str, Any]:
    return provider.build_payload(
        messages=_build_messages(prompt),
        stream=stream,
        temperature=LLM_TEMPERATURE,
        max_tokens=max(1, min(MAX_NEW_TOKENS, 8192)),
    )


def _compatible_generate(provider: OpenAICompatibleProviderConfig, prompt: str) -> tuple[str, Optional[str]]:
    """调用 OpenAI 兼容 chat/completions provider。"""
    if not provider.api_key:
        return '', provider.missing_key_error()

    body = _compatible_request_payload(provider, prompt, stream=False)

    try:
        r = requests.post(
            provider.chat_url,
            headers=provider.headers(),
            json=body,
            timeout=provider.timeout,
        )
    except requests.RequestException as e:
        return '', f'{provider.backend}_request_failed: {e}'

    if r.status_code != 200:
        return '', f'{provider.backend}_http_{r.status_code}: {r.text[:800]}'

    try:
        data = r.json()
    except json.JSONDecodeError as e:
        return '', f'{provider.backend}_invalid_json: {e}'
    text = _extract_chat_completion_message_content(data)
    if not text:
        return '', f'{provider.backend}_empty_content: {str(data)[:500]}'
    return text, None


def _iter_compatible_stream_ndjson(provider: OpenAICompatibleProviderConfig, prompt: str) -> Iterator[str]:
    """OpenAI 兼容 SSE 流式：边收边输出 NDJSON token 行。"""
    if not provider.api_key:
        yield _ndjson({'type': 'error', 'message': LOAD_ERROR or provider.missing_key_error()})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    body = _compatible_request_payload(provider, prompt, stream=True)
    try:
        r = requests.post(
            provider.chat_url,
            headers=provider.headers(),
            json=body,
            timeout=provider.timeout,
            stream=True,
        )
    except requests.RequestException as e:
        yield _ndjson({'type': 'error', 'message': f'{provider.backend}_request_failed: {e}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    if r.status_code != 200:
        yield _ndjson({'type': 'error', 'message': f'{provider.backend}_http_{r.status_code}: {r.text[:800]}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return

    def _pieces() -> Iterator[str]:
        for raw in r.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            for piece in _openai_compatible_stream_line_text_deltas(raw):
                if piece:
                    yield piece

    try:
        yield from _iter_ndjson_batched_text(_pieces())
    except Exception as e:
        logger.exception('%s stream read failed: %s', provider.backend, e)
        yield _ndjson({'type': 'error', 'message': str(e)})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    yield _ndjson({'type': 'end', 'ok': True})


def _dashscope_generate(prompt: str) -> tuple[str, Optional[str]]:
    """调用 DashScope OpenAI 兼容 chat/completions。"""
    if not DASHSCOPE_API_KEY:
        return '', 'DASHSCOPE_API_KEY missing'

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
    }
    body = _dashscope_request_payload(prompt, stream=False)

    try:
        r = requests.post(
            _dashscope_chat_url(),
            headers=headers,
            json=body,
            timeout=DASHSCOPE_HTTP_TIMEOUT,
        )
    except requests.RequestException as e:
        return '', f'dashscope_request_failed: {e}'

    if r.status_code != 200:
        return '', f'dashscope_http_{r.status_code}: {r.text[:800]}'

    try:
        data = r.json()
    except json.JSONDecodeError as e:
        return '', f'dashscope_invalid_json: {e}'
    text = _extract_chat_completion_message_content(data)
    if not text:
        return '', f'dashscope_empty_content: {str(data)[:500]}'
    return text, None


def _iter_dashscope_stream_ndjson(prompt: str) -> Iterator[str]:
    """DashScope 流式：OpenAI 兼容 SSE 边收边输出 NDJSON token 行。"""
    if not DASHSCOPE_API_KEY:
        yield _ndjson({'type': 'error', 'message': LOAD_ERROR or 'DASHSCOPE_API_KEY missing'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {DASHSCOPE_API_KEY}',
    }
    body = _dashscope_request_payload(prompt, stream=True)
    try:
        r = requests.post(
            _dashscope_chat_url(),
            headers=headers,
            json=body,
            timeout=DASHSCOPE_HTTP_TIMEOUT,
            stream=True,
        )
    except requests.RequestException as e:
        yield _ndjson({'type': 'error', 'message': f'dashscope_request_failed: {e}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    if r.status_code != 200:
        yield _ndjson({'type': 'error', 'message': f'dashscope_http_{r.status_code}: {r.text[:800]}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return

    def _pieces() -> Iterator[str]:
        for raw in r.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            for piece in _openai_compatible_stream_line_text_deltas(raw):
                if piece:
                    yield piece

    try:
        yield from _iter_ndjson_batched_text(_pieces())
    except Exception as e:
        logger.exception('dashscope stream read failed: %s', e)
        yield _ndjson({'type': 'error', 'message': str(e)})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    yield _ndjson({'type': 'end', 'ok': True})


@app.on_event('startup')
def startup_event() -> None:
    """按 LLM_BACKEND 加载本地模型或仅校验智谱配置。"""
    global TOKENIZER, MODEL, LOAD_ERROR, ACTIVE_BACKEND, ACTIVE_TARGET

    if LLM_BACKEND in OPENAI_COMPATIBLE_BACKENDS:
        provider = OPENAI_COMPAT_CHAT_PROVIDER
        TOKENIZER = None
        MODEL = None
        ACTIVE_BACKEND = provider.backend
        ACTIVE_TARGET = provider.model
        if not provider.api_key:
            LOAD_ERROR = provider.missing_key_error()
            logger.error('%s backend selected but %s is empty', provider.backend, provider.api_key_name)
        else:
            LOAD_ERROR = None
            logger.info(
                'llm backend active=%s model=%s base=%s',
                ACTIVE_BACKEND,
                ACTIVE_TARGET,
                provider.base_url,
            )
        return

    if LLM_BACKEND == ACTIVE_BACKEND_NAME_ZHIPU:
        TOKENIZER = None
        MODEL = None
        ACTIVE_BACKEND = ACTIVE_BACKEND_NAME_ZHIPU
        ACTIVE_TARGET = ZHIPU_MODEL
        if not ZHIPU_API_KEY:
            LOAD_ERROR = 'ZHIPU_API_KEY missing'
            logger.error('zhipu backend selected but ZHIPU_API_KEY is empty')
        else:
            LOAD_ERROR = None
            logger.info(
                'llm backend active=%s model=%s stream=%s thinking=%s',
                ACTIVE_BACKEND,
                ACTIVE_TARGET,
                ZHIPU_STREAM,
                ZHIPU_THINKING_ENABLED,
            )
        return

    try:
        TOKENIZER, MODEL, ACTIVE_TARGET = _load_qwen25_text_model()
        ACTIVE_BACKEND = ACTIVE_BACKEND_NAME_QWEN
        LOAD_ERROR = None
        logger.info('llm backend active=%s target=%s', ACTIVE_BACKEND, ACTIVE_TARGET)
    except Exception as e:
        TOKENIZER = None
        MODEL = None
        LOAD_ERROR = str(e)
        ACTIVE_BACKEND = None
        ACTIVE_TARGET = None
        logger.exception('llm model load failed: %s', e)


@app.get('/health')
def health() -> dict[str, Any]:
    """模型或智谱配置是否可用。"""
    if ACTIVE_BACKEND in OPENAI_COMPATIBLE_BACKENDS:
        provider = OPENAI_COMPAT_CHAT_PROVIDER
        ok = bool(provider.api_key) and LOAD_ERROR is None
        return {
            'ok': ok,
            'device_map': None,
            'backend': ACTIVE_BACKEND,
            'model_target': ACTIVE_TARGET,
            'base_url': provider.base_url,
            'thinking': 'disabled' if provider.backend == ACTIVE_BACKEND_NAME_DEEPSEEK else False,
            'error': LOAD_ERROR or (None if ok else 'misconfigured'),
        }
    if ACTIVE_BACKEND == ACTIVE_BACKEND_NAME_ZHIPU:
        ok = bool(ZHIPU_API_KEY) and LOAD_ERROR is None
        return {
            'ok': ok,
            'device_map': None,
            'backend': ACTIVE_BACKEND,
            'model_target': ACTIVE_TARGET,
            'error': LOAD_ERROR or (None if ok else 'misconfigured'),
        }
    return {
        'ok': MODEL is not None,
        'device_map': str(getattr(MODEL, 'hf_device_map', 'unknown')) if MODEL is not None else None,
        'backend': ACTIVE_BACKEND,
        'model_target': ACTIVE_TARGET,
        'error': LOAD_ERROR,
    }


@app.post('/v1/chat/completions')
def chat(req: ChatReq) -> dict[str, Any]:
    """统一入口：本地生成或智谱 API。"""
    if ACTIVE_BACKEND in OPENAI_COMPATIBLE_BACKENDS:
        provider = OPENAI_COMPAT_CHAT_PROVIDER
        if not provider.api_key:
            return {'ok': False, 'text': '', 'error': LOAD_ERROR or provider.missing_key_error()}
        text, err = _compatible_generate(provider, req.prompt)
        if err:
            logger.warning('%s chat failed: %s', provider.backend, err)
            return {'ok': False, 'text': '', 'error': err}
        logger.info('chat request ok (%s), answer_len=%s', provider.backend, len(text))
        return {'ok': True, 'text': text}

    if ACTIVE_BACKEND == ACTIVE_BACKEND_NAME_ZHIPU:
        if not ZHIPU_API_KEY:
            return {'ok': False, 'text': '', 'error': LOAD_ERROR or 'ZHIPU_API_KEY missing'}
        text, err = _zhipu_generate(req.prompt)
        if err:
            logger.warning('zhipu chat failed: %s', err)
            return {'ok': False, 'text': '', 'error': err}
        logger.info('chat request ok (zhipu), answer_len=%s', len(text))
        return {'ok': True, 'text': text}

    if MODEL is None or TOKENIZER is None:
        return {'ok': False, 'text': '', 'error': LOAD_ERROR or 'model_not_loaded'}

    try:
        answer = _generate_answer_qwen(req.prompt)
        logger.info('chat request ok, answer_len=%s', len(answer))
        return {'ok': True, 'text': answer}
    except Exception as e:
        logger.exception('chat generation failed: %s', e)
        return {'ok': False, 'text': '', 'error': str(e)}


def _iter_zhipu_stream_ndjson(prompt: str) -> Iterator[str]:
    """智谱流式：边收 SSE 边输出 NDJSON token 行。"""
    if not ZHIPU_API_KEY:
        yield _ndjson({'type': 'error', 'message': LOAD_ERROR or 'ZHIPU_API_KEY missing'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {ZHIPU_API_KEY}',
    }
    body = _zhipu_request_payload(prompt, stream=True)
    try:
        r = requests.post(
            ZHIPU_API_URL,
            headers=headers,
            json=body,
            timeout=ZHIPU_HTTP_TIMEOUT,
            stream=True,
        )
    except requests.RequestException as e:
        yield _ndjson({'type': 'error', 'message': f'zhipu_request_failed: {e}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    if r.status_code != 200:
        yield _ndjson({'type': 'error', 'message': f'zhipu_http_{r.status_code}: {r.text[:800]}'})
        yield _ndjson({'type': 'end', 'ok': False})
        return

    def _pieces() -> Iterator[str]:
        for raw in r.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            for piece in _openai_compatible_stream_line_text_deltas(raw):
                if piece:
                    yield piece

    try:
        yield from _iter_ndjson_batched_text(_pieces())
    except Exception as e:
        logger.exception('zhipu stream read failed: %s', e)
        yield _ndjson({'type': 'error', 'message': str(e)})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    yield _ndjson({'type': 'end', 'ok': True})


def _iter_qwen_stream_ndjson(prompt: str) -> Iterator[str]:
    """本地 Qwen：TextIteratorStreamer 边生成边输出 NDJSON。"""
    if MODEL is None or TOKENIZER is None:
        yield _ndjson({'type': 'error', 'message': LOAD_ERROR or 'model_not_loaded'})
        yield _ndjson({'type': 'end', 'ok': False})
        return
    import torch
    from threading import Thread

    try:
        from transformers import TextIteratorStreamer  # type: ignore
    except Exception as e:
        logger.warning('TextIteratorStreamer unavailable, fallback to non-stream: %s', e)
        try:
            text = _generate_answer_qwen(prompt)
            yield _ndjson({'type': 'token', 'text': text})
            yield _ndjson({'type': 'end', 'ok': True})
        except Exception as e2:
            yield _ndjson({'type': 'error', 'message': str(e2)})
            yield _ndjson({'type': 'end', 'ok': False})
        return

    messages = _build_messages(prompt)
    tpl = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = TOKENIZER([tpl], return_tensors='pt')
    inputs = {k: v.to(MODEL.device) for k, v in inputs.items()}
    streamer = TextIteratorStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs: dict[str, Any] = {
        **inputs,
        'streamer': streamer,
        'max_new_tokens': MAX_NEW_TOKENS,
        'do_sample': LLM_DO_SAMPLE,
    }
    if LLM_DO_SAMPLE:
        gen_kwargs['temperature'] = LLM_TEMPERATURE

    def _run_generate() -> None:
        with torch.no_grad():
            MODEL.generate(**gen_kwargs)

    thread = Thread(target=_run_generate, daemon=True)
    thread.start()

    def _qwen_piece_iter() -> Iterator[str]:
        for text in streamer:
            if text:
                yield text

    try:
        yield from _iter_ndjson_batched_text(_qwen_piece_iter())
    except Exception as e:
        logger.exception('qwen stream failed: %s', e)
        yield _ndjson({'type': 'error', 'message': str(e)})
        yield _ndjson({'type': 'end', 'ok': False})
        thread.join(timeout=5.0)
        return
    thread.join(timeout=120.0)
    yield _ndjson({'type': 'end', 'ok': True})


@app.post('/v1/chat/completions/stream')
def chat_stream(req: ChatReq) -> StreamingResponse:
    """流式生成：NDJSON 行。每行 JSON：`type=token|error|end`，token 含 `text` 字段。"""

    def body() -> Iterator[str]:
        if ACTIVE_BACKEND in OPENAI_COMPATIBLE_BACKENDS:
            yield from _iter_compatible_stream_ndjson(OPENAI_COMPAT_CHAT_PROVIDER, req.prompt)
            return
        if ACTIVE_BACKEND == ACTIVE_BACKEND_NAME_ZHIPU:
            yield from _iter_zhipu_stream_ndjson(req.prompt)
            return
        if ACTIVE_BACKEND == ACTIVE_BACKEND_NAME_QWEN:
            yield from _iter_qwen_stream_ndjson(req.prompt)
            return
        yield _ndjson({'type': 'error', 'message': LOAD_ERROR or 'backend_unavailable'})
        yield _ndjson({'type': 'end', 'ok': False})

    return StreamingResponse(body(), media_type='application/x-ndjson; charset=utf-8')
