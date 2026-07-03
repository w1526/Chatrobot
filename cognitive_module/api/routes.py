"""FastAPI route registration for the cognitive service.

The route bodies live in this module while ``install_routes`` receives the
initialized runtime module. This keeps public paths and response payloads
stable while moving HTTP concerns out of ``main.py``.
"""
from __future__ import annotations

import hmac
import io
import os
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
try:
    from cognitive_module.auth import AuthError
    from cognitive_module.auth.service import validate_service_person_id
except Exception:
    from auth import AuthError
    from auth.service import validate_service_person_id

router = APIRouter()

CHAT_AUDIO_SPEAKER_GATE_ENABLED = os.getenv("CHAT_AUDIO_SPEAKER_GATE_ENABLED", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
_CHAT_AUDIO_VOICE_GATES: dict[str, Any] = {}
_CHAT_AUDIO_SPEAKER_VERIFIER: Any | None = None
_CHAT_AUDIO_TARGET_STATES: dict[str, dict[str, Any]] = {}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


CHAT_AUDIO_TARGET_SPEAKER_WINDOW_MS = _int_env("CHAT_AUDIO_TARGET_SPEAKER_WINDOW_MS", 600)
CHAT_AUDIO_TARGET_SPEAKER_END_TIMEOUT_MS = _int_env("CHAT_AUDIO_TARGET_SPEAKER_END_TIMEOUT_MS", 900)
CHAT_AUDIO_TARGET_SPEAKER_TRAILING_PAD_MS = _int_env("CHAT_AUDIO_TARGET_SPEAKER_TRAILING_PAD_MS", 200)


def _bearer_token(request: Request | None) -> str:
    if request is None:
        return ''
    raw = str(request.headers.get('authorization') or '').strip()
    if not raw:
        return ''
    scheme, _, value = raw.partition(' ')
    if scheme.lower() != 'bearer' or not value.strip():
        return ''
    return value.strip()


def _current_user(request: Request | None) -> dict | None:
    if 'auth_service' not in globals():
        return None
    return auth_service.user_from_token(_bearer_token(request))


def _require_current_user(request: Request | None) -> dict:
    user = _current_user(request)
    if user:
        return user
    raise HTTPException(status_code=401, detail='authentication_required')


def _authorize_owner_scope(owner_user_id: str, request: Request | None, scope: str, *, permission: str = 'read') -> str:
    if SINGLE_USER_MODE:
        return resolve_session_id(owner_user_id or PRIMARY_USER_ID or 'default')
    owner_id = str(owner_user_id or '').strip()
    current_user = _require_current_user(request)
    viewer_id = str(current_user.get('id') or '').strip()
    if not owner_id:
        raise HTTPException(status_code=400, detail='owner_user_id_required')
    if viewer_id == owner_id:
        return owner_id
    try:
        auth_service.assert_resource_access(owner_id, viewer_id, scope, permission)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)
    return owner_id


def _request_secret_key(request: Request | None = None, explicit_secret: str = '') -> str:
    if explicit_secret:
        return str(explicit_secret or '').strip()
    if request is None:
        return ''
    return str(
        request.headers.get('secretKey')
        or request.query_params.get('secretKey')
        or ''
    ).strip()


def _device_secret_user_id(raw_user_id: str = '', request: Request | None = None, secret_key: str = '') -> str:
    if request is None or 'auth_service' not in globals():
        return ''
    configured = str(os.getenv('DEVICE_SECRET_KEY') or '').strip()
    supplied = _request_secret_key(request, secret_key)
    if not configured or not supplied or not hmac.compare_digest(configured, supplied):
        return ''
    raw_owner_id = str(raw_user_id or '').strip()
    if not raw_owner_id:
        raise HTTPException(status_code=400, detail='person_id_required')
    return resolve_session_id(raw_owner_id)


def _device_secret_matches(request: Request | None = None, secret_key: str = '') -> bool:
    configured = str(os.getenv('DEVICE_SECRET_KEY') or '').strip()
    supplied = _request_secret_key(request, secret_key)
    return bool(configured and supplied and hmac.compare_digest(configured, supplied))


def _require_service_token(request: Request | None) -> None:
    configured = str(os.getenv('CHATROBOT_SERVICE_TOKEN') or '').strip()
    supplied = str((request.headers.get('x-chatrobot-service-token') if request else '') or '').strip()
    if not configured or not supplied or not hmac.compare_digest(configured, supplied):
        raise HTTPException(status_code=401, detail='chatrobot_service_token_invalid')


def effective_user_id(raw_user_id: str = '', request: Request | None = None, *, require_auth: bool = False, secret_key: str = '') -> str:
    """Resolve the business data owner for chat, memory, reminder, voice and avatar data."""
    if SINGLE_USER_MODE:
        return resolve_session_id(raw_user_id or 'default')
    device_user_id = _device_secret_user_id(raw_user_id, request, secret_key)
    if device_user_id:
        return device_user_id
    user = _current_user(request)
    if user:
        return str(user.get('id') or '')
    if not getattr(auth_service, 'enabled', False) or getattr(auth_service, 'allow_anonymous', False):
        return resolve_session_id(raw_user_id or 'default')
    raise HTTPException(status_code=401, detail='authentication_required')


def _required_person_id(raw_person_id: Any) -> str:
    person_id = str(raw_person_id or '').strip()
    if not person_id:
        raise HTTPException(status_code=400, detail='person_id_required')
    return person_id


def _payload_secret(payload: dict | None) -> str:
    data = payload or {}
    return str(data.get('secretKey') or '').strip()


def _request_device_sn(request: Request | None = None, payload: dict | None = None) -> str:
    data = payload or {}
    if data.get('deviceSn') or data.get('device_sn'):
        return str(data.get('deviceSn') or data.get('device_sn') or '').strip()
    if request is None:
        return ''
    return str(
        request.headers.get('X-Device-Sn')
        or request.headers.get('X-Device-SN')
        or request.query_params.get('deviceSn')
        or request.query_params.get('device_sn')
        or ''
    ).strip()


def _device_transport_for_request(request: Request | None = None, payload: dict | None = None) -> str:
    data = payload or {}
    explicit_transport = str(data.get('digital_human_transport') or data.get('transport') or '').strip().lower()
    if not explicit_transport and request is not None:
        explicit_transport = str(
            request.headers.get('X-Digital-Human-Transport')
            or request.query_params.get('digital_human_transport')
            or request.query_params.get('transport')
            or ''
        ).strip().lower()
    if explicit_transport in {'legacy', 'ws_av_clocked'}:
        return explicit_transport
    device_sn = _request_device_sn(request, payload)
    if not device_sn:
        return 'legacy'
    if 'auth_service' not in globals():
        return 'legacy'
    try:
        return str(auth_service.device_transport(device_sn) or 'legacy')
    except Exception:
        return 'legacy'


def _device_role_id_for_request(person_id: str, request: Request | None = None, payload: dict | None = None, secret_key: str = '') -> str:
    if not _device_secret_matches(request, secret_key):
        return ''
    device_sn = _request_device_sn(request, payload)
    if not device_sn or 'auth_service' not in globals():
        return ''
    try:
        return str(auth_service.device_role_id(device_sn, person_id) or '').strip()
    except Exception:
        return ''


def _chat_role_selection_for_request(
    person_id: str,
    request: Request | None = None,
    payload: dict | None = None,
    secret_key: str = '',
) -> tuple[str, str]:
    explicit_role_id = _chat_role_id_from_payload(payload)
    if explicit_role_id:
        return explicit_role_id, ''
    device_role_id = _device_role_id_for_request(person_id, request, payload, secret_key=secret_key)
    if device_role_id:
        return device_role_id, 'device_default'
    return '', ''


def _effective_person_id(raw_person_id: Any, request: Request | None = None, secret_key: str = '') -> str:
    return effective_user_id(_required_person_id(raw_person_id), request, secret_key=secret_key)


def _resolve_device_audio_ws_person_id(raw_person_id: str = '', secret_key: str = '') -> str:
    configured = str(os.getenv('DEVICE_SECRET_KEY') or '').strip()
    supplied = str(secret_key or '').strip()
    owner_id = str(raw_person_id or PRIMARY_USER_ID or 'default').strip()
    if configured and supplied and hmac.compare_digest(configured, supplied):
        return resolve_session_id(owner_id)
    if SINGLE_USER_MODE or not getattr(auth_service, 'enabled', False) or getattr(auth_service, 'allow_anonymous', False):
        return resolve_session_id(owner_id)
    raise HTTPException(status_code=401, detail='authentication_required')


def _resolve_device_audio_ws_persona(person_id: str, persona_id: str = '', device_sn: str = '', secret_key: str = '') -> dict:
    try:
        payload = {'role_id': persona_id, 'deviceSn': device_sn, 'device_sn': device_sn}
        selected_role_id, role_source = _chat_role_selection_for_request(str(person_id or 'default'), None, payload, secret_key=secret_key)
        persona = persona_service.resolve_chat_persona(
            str(person_id or 'default'),
            persona_id=str(selected_role_id or '').strip(),
            session_id=str(person_id or 'default'),
        )
        if role_source and str(persona.get('id') or '').strip() == str(selected_role_id or '').strip():
            persona = dict(persona)
            persona['persona_source'] = role_source
        return persona
    except Exception:
        return {}


def _resolve_device_audio_role_switch(
    person_id: str,
    text: str,
    current_persona: dict | None = None,
    device_sn: str = '',
    secret_key: str = '',
) -> dict:
    payload = {'deviceSn': device_sn, 'device_sn': device_sn}
    return _resolve_spoken_role_switch(
        str(person_id or 'default'),
        str(text or ''),
        current_persona or {},
        request=None,
        payload=payload,
        secret_key=secret_key,
    )


def _external_person_payload(payload: dict | None) -> dict:
    data = dict(payload or {})
    if 'session_id' in data:
        data['person_id'] = str(data.pop('session_id') or '')
    return data


def _coerce_optional_int(value: Any) -> int | None:
    if value is None or value == '':
        return None
    try:
        return int(value)
    except Exception:
        return None


def _begin_turn_context(
    session_id: str,
    *,
    client_turn_id: Any = None,
    input_stream_id: Any = '',
    device_sn: Any = '',
    digital_human_transport: Any = '',
) -> dict:
    client_turn = _coerce_optional_int(client_turn_id)
    input_stream = str(input_stream_id or '').strip()
    if hasattr(chat_graph, 'begin_turn_context'):
        return dict(chat_graph.begin_turn_context(
            session_id,
            client_turn_id=client_turn,
            input_stream_id=input_stream,
            device_sn=str(device_sn or '').strip(),
            digital_human_transport=str(digital_human_transport or '').strip(),
        ))
    return {
        'session_id': str(session_id or 'default'),
        'turn_id': client_turn or 0,
        'stream_id': f'stream_{uuid4().hex}',
        'client_turn_id': client_turn,
        'input_stream_id': input_stream,
        'device_sn': str(device_sn or '').strip(),
        'digital_human_transport': str(digital_human_transport or '').strip(),
    }


def _stamp_stream_event(turn_context: dict | None, event: dict | None) -> dict:
    data = dict(event or {})
    ctx = dict(turn_context or {})
    session_id = str(ctx.get('session_id') or data.get('session_id') or '')
    if session_id:
        data['session_id'] = session_id
    turn_id = _coerce_optional_int(ctx.get('turn_id'))
    if turn_id is not None:
        data['turn_id'] = turn_id
    stream_id = str(ctx.get('stream_id') or '').strip()
    if stream_id:
        data['stream_id'] = stream_id
    client_turn_id = _coerce_optional_int(ctx.get('client_turn_id'))
    if client_turn_id is not None:
        data['client_turn_id'] = client_turn_id
    input_stream_id = str(ctx.get('input_stream_id') or '').strip()
    if input_stream_id:
        data['input_stream_id'] = input_stream_id
    device_sn = str(ctx.get('device_sn') or '').strip()
    if device_sn:
        data['device_sn'] = device_sn
    transport = str(ctx.get('digital_human_transport') or '').strip()
    if transport:
        data['digital_human_transport'] = transport
    return data


def _external_stream_event(turn_context: dict | None, event: dict | None) -> dict:
    return _external_person_payload(_stamp_stream_event(turn_context, event))


def _effective_user_id_for_legacy_direct_call(raw_user_id: str = '', request: Request | None = None) -> str:
    if request is None:
        return resolve_session_id(raw_user_id or 'default')
    return effective_user_id(raw_user_id, request)


def effective_memory_user_id(raw_user_id: str = '', request: Request | None = None) -> str:
    """Resolve the memory viewer target.

    Chat/runtime data stays bound to the authenticated user, but the memory
    inspector is an operator view and can explicitly select another registered
    user's memory bucket.
    """
    if SINGLE_USER_MODE:
        return resolve_session_id(raw_user_id or 'default')
    if not getattr(auth_service, 'enabled', False) or getattr(auth_service, 'allow_anonymous', False):
        return resolve_session_id(raw_user_id or 'default')
    requested = str(raw_user_id or '').strip()
    user = _require_current_user(request)
    owner_id = requested or str(user.get('id') or '')
    return _authorize_owner_scope(owner_id, request, 'memory')


def effective_resource_user_id(raw_user_id: str = '', request: Request | None = None, *, scope: str = 'resource') -> str:
    if SINGLE_USER_MODE:
        return resolve_session_id(raw_user_id or 'default')
    requested = str(raw_user_id or '').strip()
    user = _require_current_user(request)
    owner_id = requested or str(user.get('id') or '')
    return _authorize_owner_scope(owner_id, request, scope)


def _authorize_resource_owner_scope(owner_user_id: str, request: Request | None, scope: str) -> str:
    owner_id = str(owner_user_id or '').strip()
    if not owner_id:
        raise HTTPException(status_code=400, detail='owner_user_id_required')
    if _device_secret_matches(request):
        return owner_id
    return _authorize_owner_scope(owner_id, request, scope)


def _auth_response(result: dict) -> dict:
    return result


def _persona_http_exception(code: str) -> HTTPException:
    if code == 'consent_required':
        return HTTPException(
            status_code=400,
            detail='必须确认已获得亲属授权后才能上传用于形象或音色克隆的素材。',
        )
    status_map = {
        'persona_not_found': 404,
        'user_not_found': 404,
        'persona_inactive': 400,
        'persona_name_required': 400,
        'relation_type_required': 400,
        'prompt_style_too_long': 400,
        'inactive_persona_cannot_be_default': 400,
        'user_id_required': 400,
        'persona_id_required': 400,
        'voice_id_required': 400,
        'voice_config_invalid_json': 400,
        'voice_config_must_be_object': 400,
        'voice_config_not_serializable': 400,
        'avatar_id_required': 400,
        'avatar_config_invalid_json': 400,
        'avatar_config_must_be_object': 400,
        'avatar_config_not_serializable': 400,
        'asset_id_required': 400,
        'empty_reference_audio': 400,
        'empty_face_image': 400,
        'unsupported_face_image_format': 400,
        'unsupported_face_image_content_type': 400,
        'source_audio_missing': 400,
        'source_image_missing': 400,
    }
    if code.endswith('_too_long'):
        return HTTPException(status_code=400, detail=code)
    return HTTPException(status_code=status_map.get(code, 400), detail=code)


def _resolve_chat_persona(
    person_id: str,
    request: Request | None,
    persona_id: str = '',
    secret_key: str = '',
    persona_source: str = '',
) -> dict:
    resolved_user_id = effective_user_id(person_id, request, secret_key=secret_key)
    try:
        persona = persona_service.resolve_chat_persona(
            resolved_user_id,
            persona_id=str(persona_id or '').strip(),
            session_id=resolved_user_id,
        )
        if persona_source and str(persona.get('id') or '').strip() == str(persona_id or '').strip():
            persona = dict(persona)
            persona['persona_source'] = str(persona_source or '').strip()
        return persona
    except ValueError as exc:
        raise _persona_http_exception(str(exc))


def _resolve_spoken_role_switch(
    person_id: str,
    text: str,
    current_persona: dict | None,
    *,
    request: Request | None = None,
    payload: dict | None = None,
    secret_key: str = '',
) -> dict:
    try:
        from cognitive_module.services.role_switch_service import resolve_spoken_role_switch
    except Exception:
        from services.role_switch_service import resolve_spoken_role_switch  # type: ignore

    try:
        result = resolve_spoken_role_switch(
            persona_service,
            str(person_id or ''),
            str(text or ''),
            current_persona=current_persona or {},
            session_id=str(person_id or ''),
        )
    except Exception as exc:
        if 'logger' in globals():
            logger.warning('spoken role switch resolution failed person=%s err=%s', person_id, exc)
        return {'matched': False, 'error': str(exc)}
    if result.get('matched'):
        _persist_spoken_role_switch(person_id, result, request=request, payload=payload, secret_key=secret_key)
    return result


def _persist_spoken_role_switch(
    person_id: str,
    switch_result: dict,
    *,
    request: Request | None = None,
    payload: dict | None = None,
    secret_key: str = '',
) -> None:
    if not _device_secret_matches(request, secret_key):
        return
    persona = switch_result.get('persona') if isinstance(switch_result.get('persona'), dict) else {}
    role_id = str(persona.get('id') or persona.get('persona_id') or '').strip()
    device_sn = _request_device_sn(request, payload)
    if not role_id or not device_sn or 'auth_service' not in globals():
        return
    try:
        auth_service.set_device_role_id(device_sn, str(person_id or '').strip(), role_id)
    except Exception as exc:
        if 'logger' in globals():
            logger.warning('spoken role switch device persist failed person=%s device=%s role=%s err=%s', person_id, device_sn, role_id, exc)


def _with_role_switch_payload(out: dict, switch_result: dict) -> dict:
    if not switch_result.get('matched'):
        return out
    event = switch_result.get('event') if isinstance(switch_result.get('event'), dict) else {}
    persona = switch_result.get('persona') if isinstance(switch_result.get('persona'), dict) else {}
    merged = dict(out or {})
    merged['role_switch'] = event
    if persona and (not isinstance(merged.get('persona'), dict) or not merged.get('persona')):
        merged['persona'] = persona
    return merged


def _chat_role_id_from_payload(payload: dict | None) -> str:
    data = payload or {}
    return str(data.get('role_id') or data.get('persona_id') or '').strip()


def _chat_role_id(role_id: str = '', persona_id: str = '') -> str:
    return str(role_id or persona_id or '').strip()


def _consent_confirmed(value: Any) -> bool:
    return str(value or '').strip().lower() in {'1', 'true', 'yes', 'on'}


def _legacy_compat_persona(user_id: str) -> dict:
    try:
        persona = persona_service.resolve_chat_persona(user_id, session_id=user_id)
    except Exception:
        return {}
    if not persona or persona.get('is_builtin') or not str(persona.get('id') or '').strip():
        return {}
    return dict(persona)


def _effective_person_id_for_direct_call(raw_person_id: Any = '', request: Request | None = None, secret_key: str = '') -> str:
    person_id = _required_person_id(raw_person_id)
    if request is None:
        return resolve_session_id(person_id)
    return effective_user_id(person_id, request, secret_key=secret_key)


def _avatar_clone_query_user_id(request: Request, person_id: str = '', secret_key: str = '') -> str:
    if str(person_id or '').strip() or _device_secret_matches(request, secret_key):
        return _effective_person_id_for_direct_call(person_id, request, secret_key=secret_key)
    current_user = _require_current_user(request)
    return str(current_user.get('id') or '')


def _voice_profile_from_persona(persona: dict) -> dict:
    config = persona.get('voice_config') if isinstance(persona.get('voice_config'), dict) else {}
    source_path = str((config or {}).get('source_audio_path') or '').strip()
    if not str(persona.get('voice_id') or '').strip() or not source_path or not Path(source_path).exists():
        return {}
    ref_path = Path(source_path)
    return {
        'voice_id': str(persona.get('voice_id') or ''),
        'session_id': str(persona.get('user_id') or ''),
        'reference_audio_path': str(ref_path),
        'filename': str((config or {}).get('source_filename') or ref_path.name),
        'content_type': str((config or {}).get('source_content_type') or ''),
        'size_bytes': ref_path.stat().st_size,
        'duration_sec': None,
        'ref_text': str((config or {}).get('ref_text') or ''),
        'source_format': ref_path.suffix.lower(),
        'stored_format': ref_path.suffix.lower(),
        'transcoded': False,
        'uploaded_at': str((config or {}).get('generated_at') or ''),
        'enabled': True,
        'legacy_compat': True,
    }


def _face_profile_from_persona(persona: dict) -> dict:
    config = persona.get('avatar_config') if isinstance(persona.get('avatar_config'), dict) else {}
    source_path = str((config or {}).get('source_image_path') or '').strip()
    if not str(persona.get('avatar_id') or '').strip() or not source_path or not Path(source_path).exists():
        return {}
    ref_path = Path(source_path)
    return {
        'face_id': str(persona.get('avatar_id') or ''),
        'session_id': str(persona.get('user_id') or ''),
        'reference_image_path': str(ref_path),
        'filename': str((config or {}).get('source_filename') or ref_path.name),
        'content_type': str((config or {}).get('source_content_type') or ''),
        'size_bytes': ref_path.stat().st_size,
        'uploaded_at': str((config or {}).get('generated_at') or ''),
        'enabled': True,
        'image_url': str(persona.get('avatar_preview_url') or ''),
        'legacy_compat': True,
    }


def _legacy_voice_asset_response(asset: dict, user_id: str) -> dict:
    config = asset.get('voice_config') if isinstance(asset.get('voice_config'), dict) else {}
    path = Path(str(asset.get('source_audio_path') or (config or {}).get('source_audio_path') or ''))
    profile = {
        'voice_id': str(asset.get('voice_id') or asset.get('id') or ''),
        'session_id': user_id,
        'reference_audio_path': str(path),
        'filename': str((config or {}).get('source_filename') or path.name),
        'content_type': str((config or {}).get('source_content_type') or ''),
        'size_bytes': int(asset.get('size_bytes') or (path.stat().st_size if path.exists() else 0)),
        'duration_sec': None,
        'ref_text': str((config or {}).get('ref_text') or ''),
        'source_format': path.suffix.lower(),
        'stored_format': path.suffix.lower(),
        'transcoded': False,
        'uploaded_at': str((config or {}).get('generated_at') or asset.get('created_at') or ''),
        'enabled': True,
        'legacy_compat': True,
    }
    return {'ok': True, **_sanitize_voice_profile_for_api(profile), 'person_id': user_id, 'session_id': user_id, 'voice_clone_enabled': True, 'legacy_compat': True}


def _legacy_face_asset_response(asset: dict, user_id: str) -> dict:
    config = asset.get('avatar_config') if isinstance(asset.get('avatar_config'), dict) else {}
    path = Path(str(asset.get('source_image_path') or (config or {}).get('source_image_path') or ''))
    profile = {
        'face_id': str(asset.get('avatar_id') or asset.get('id') or ''),
        'session_id': user_id,
        'reference_image_path': str(path),
        'filename': str((config or {}).get('source_filename') or path.name),
        'content_type': str((config or {}).get('source_content_type') or ''),
        'size_bytes': int(asset.get('size_bytes') or (path.stat().st_size if path.exists() else 0)),
        'uploaded_at': str((config or {}).get('generated_at') or asset.get('created_at') or ''),
        'enabled': True,
        'image_url': str(asset.get('avatar_preview_url') or ''),
        'legacy_compat': True,
    }
    data = {'ok': True, **_sanitize_face_profile_for_api(profile), 'custom_face_enabled': True, 'legacy_compat': True}
    if profile.get('image_url'):
        data['image_url'] = str(profile.get('image_url') or '')
    data['person_id'] = user_id
    return data


def _persona_avatar_clone_status_payload(user_id: str, persona: dict, asset: dict | None = None) -> dict:
    role_id = str(persona.get('id') or persona.get('persona_id') or '').strip()
    avatar_id = str(persona.get('avatar_id') or '').strip()
    avatar_provider = str(persona.get('avatar_provider') or 'default').strip() or 'default'
    avatar_name = str(persona.get('avatar_name') or '').strip()
    preview_url = str(persona.get('avatar_preview_url') or '').strip()
    raw_asset = dict(asset or {})
    asset_data = {
        key: raw_asset.get(key)
        for key in (
            'id',
            'avatar_id',
            'persona_id',
            'avatar_name',
            'avatar_provider',
            'avatar_preview_url',
            'status',
            'error_message',
            'bound_to_persona',
            'created_at',
            'updated_at',
        )
        if key in raw_asset
    }
    if asset_data:
        avatar_id = str(asset_data.get('avatar_id') or avatar_id).strip()
        avatar_provider = str(asset_data.get('avatar_provider') or avatar_provider).strip() or avatar_provider
        avatar_name = str(asset_data.get('avatar_name') or avatar_name).strip()
        preview_url = str(asset_data.get('avatar_preview_url') or preview_url).strip()
    status = str(asset_data.get('status') or ('ready' if avatar_id else 'not_configured')).strip()
    clone_available = bool(avatar_id and (not asset_data or status == 'ready'))
    persona_summary = {
        'id': role_id,
        'role_id': role_id,
        'persona_id': role_id,
        'display_name': str(persona.get('display_name') or '').strip(),
        'name': str(persona.get('name') or '').strip(),
        'relation_type': str(persona.get('relation_type') or '').strip(),
        'avatar_id': avatar_id,
        'avatar_name': avatar_name,
        'avatar_provider': avatar_provider,
        'avatar_preview_url': preview_url,
        'is_default': bool(persona.get('is_default')),
        'is_active': bool(persona.get('is_active', True)),
    }
    return {
        'ok': True,
        'person_id': user_id,
        'role_id': role_id,
        'persona_id': role_id,
        'avatar_clone_enabled': bool(avatar_id),
        'clone_available': clone_available,
        'avatar_id': avatar_id,
        'avatar_name': avatar_name,
        'avatar_provider': avatar_provider,
        'status': status,
        'error_message': str(asset_data.get('error_message') or ''),
        'preview_url': preview_url,
        'avatar_preview_url': preview_url,
        'asset': asset_data,
        'persona': persona_summary,
    }


@router.get('/api/auth/config')
def auth_config() -> dict:
    return auth_service.public_config()


@router.post('/api/auth/register')
def auth_register(payload: dict) -> dict:
    payload = payload or {}
    try:
        return _auth_response(auth_service.register(
            username=str(payload.get('username') or ''),
            password=str(payload.get('password') or ''),
            display_name=str(payload.get('display_name') or ''),
        ))
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)


@router.post('/api/auth/login')
def auth_login(payload: dict) -> dict:
    payload = payload or {}
    try:
        return _auth_response(auth_service.login(
            username=str(payload.get('username') or ''),
            password=str(payload.get('password') or ''),
        ))
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)


@router.post('/api/auth/person-login')
def auth_person_login(payload: dict) -> dict:
    if not auth_service.person_id_login_enabled():
        raise HTTPException(status_code=403, detail='person_id_login_disabled')
    payload = payload or {}
    try:
        return _auth_response(auth_service.issue_person_token(
            person_id=str(payload.get('person_id') or ''),
            display_name=str(payload.get('display_name') or ''),
        ))
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)


@router.post('/api/auth/person-token')
def auth_person_token(request: Request, payload: dict) -> dict:
    configured = str(os.getenv('CHATROBOT_SERVICE_TOKEN') or '').strip()
    supplied = str(request.headers.get('x-chatrobot-service-token') or '').strip()
    if not configured or not supplied or not hmac.compare_digest(configured, supplied):
        raise HTTPException(status_code=401, detail='chatrobot_service_token_invalid')
    payload = payload or {}
    ttl_seconds = None
    if payload.get('ttl_seconds') is not None:
        try:
            ttl_seconds = int(payload.get('ttl_seconds') or 0)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail='ttl_seconds_invalid')
    try:
        return _auth_response(auth_service.issue_person_token(
            person_id=str(payload.get('person_id') or ''),
            display_name=str(payload.get('display_name') or ''),
            ttl_seconds=ttl_seconds,
        ))
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)


@router.post('/api/device/session/init')
def device_session_init(request: Request, payload: dict) -> dict:
    payload = payload or {}
    elder_info = payload.get('elderInfo') or payload.get('elder_info') or {}
    if not isinstance(elder_info, dict):
        elder_info = {}
    if payload.get('digital_human_transport') and 'digital_human_transport' not in elder_info:
        elder_info = {**elder_info, 'digital_human_transport': str(payload.get('digital_human_transport') or '')}
    device_sn = str(payload.get('deviceSn') or payload.get('device_sn') or '')
    secret_key = str(payload.get('secretKey') or _request_secret_key(request) or '')
    person_id = str(payload.get('person_id') or '')
    role_id = str(payload.get('role_id') or payload.get('persona_id') or '').strip()
    role_id_for_session = role_id if ('role_id' in payload or 'persona_id' in payload) else None
    if role_id and device_sn.strip() and _device_secret_matches(request, secret_key):
        try:
            clean_person_id = validate_service_person_id(person_id)
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.code)
        try:
            persona_service.resolve_chat_persona(clean_person_id, persona_id=role_id, session_id=clean_person_id)
        except ValueError as exc:
            raise _persona_http_exception(str(exc))
    try:
        return auth_service.init_device_session(
            device_sn=device_sn,
            secret_key=secret_key,
            person_id=person_id,
            elder_info=elder_info,
            role_id=role_id_for_session,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)


@router.post('/api/auth/logout')
def auth_logout(request: Request) -> dict:
    return auth_service.logout(_bearer_token(request))


@router.get('/api/auth/me')
def auth_me(request: Request) -> dict:
    user = _current_user(request)
    return {'ok': bool(user), 'user': user or None}


@router.get('/api/personas')
def list_personas(request: Request, include_inactive: bool = True) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    items = persona_service.list_personas(user_id, include_inactive=include_inactive)
    active_persona = persona_service.resolve_chat_persona(user_id, session_id=user_id)
    default_persona_id = next((str(item.get('id') or '') for item in items if item.get('is_default')), '')
    return {
        'ok': True,
        'items': items,
        'count': len(items),
        'default_role_id': default_persona_id,
        'default_persona_id': default_persona_id,
        'active_persona': active_persona,
        'fallback_persona': active_persona if active_persona.get('is_builtin') else None,
    }


@router.post('/api/personas')
def create_persona(request: Request, payload: dict) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.create_persona(user_id, payload or {})
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    return {'ok': True, 'persona': persona}


@router.get('/api/personas/{persona_id}')
def get_persona(request: Request, persona_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.get_persona(user_id, persona_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona}


@router.put('/api/personas/{persona_id}')
def update_persona(request: Request, persona_id: str, payload: dict) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.update_persona(user_id, persona_id, payload or {})
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona}


@router.delete('/api/personas/{persona_id}')
def delete_persona(request: Request, persona_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.deactivate_persona(user_id, persona_id, session_id=user_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona, 'disabled': True}


@router.post('/api/personas/{persona_id}/activate')
def activate_persona(request: Request, persona_id: str, payload: dict | None = None) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    data = payload or {}
    try:
        persona = persona_service.activate_persona(
            user_id,
            persona_id,
            session_id=user_id,
            session_only=bool(data.get('session_only', False)),
        )
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    return {'ok': True, 'persona': persona}


@router.put('/api/personas/{persona_id}/voice')
def bind_persona_voice(request: Request, persona_id: str, payload: dict) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.bind_persona_voice(user_id, persona_id, payload or {})
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona}


@router.delete('/api/personas/{persona_id}/voice')
def clear_persona_voice(request: Request, persona_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.clear_persona_voice(user_id, persona_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona, 'cleared': True}


@router.put('/api/personas/{persona_id}/avatar')
def bind_persona_avatar(request: Request, persona_id: str, payload: dict) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.bind_persona_avatar(user_id, persona_id, payload or {})
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona}


@router.delete('/api/personas/{persona_id}/avatar')
def clear_persona_avatar(request: Request, persona_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        persona = persona_service.clear_persona_avatar(user_id, persona_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    return {'ok': True, 'persona': persona, 'cleared': True}


@router.post('/api/personas/{persona_id}/voice/upload')
async def upload_persona_voice_asset(
    request: Request,
    persona_id: str,
    file: UploadFile = File(...),
    voice_name: str = Form(''),
    voice_provider: str = Form('qwen3_tts'),
    consent_confirmed: str = Form('false'),
) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    payload = await file.read()
    try:
        asset = persona_asset_service.create_voice_upload(
            user_id,
            persona_id,
            filename=file.filename or 'upload.wav',
            content_type=file.content_type or '',
            file_bytes=payload,
            voice_name=voice_name,
            voice_provider=voice_provider,
            consent_confirmed=_consent_confirmed(consent_confirmed),
        )
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    return {'ok': True, 'voice_id': asset.get('voice_id'), 'status': asset.get('status'), 'asset': asset}


@router.post('/api/personas/{persona_id}/avatar/upload')
async def upload_persona_avatar_asset(
    request: Request,
    persona_id: str,
    file: UploadFile = File(...),
    avatar_name: str = Form(''),
    avatar_provider: str = Form('flashhead'),
    consent_confirmed: str = Form('false'),
) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    payload = await file.read()
    try:
        asset = persona_asset_service.create_avatar_upload(
            user_id,
            persona_id,
            filename=file.filename or 'upload.jpg',
            content_type=file.content_type or '',
            file_bytes=payload,
            avatar_name=avatar_name,
            avatar_provider=avatar_provider,
            consent_confirmed=_consent_confirmed(consent_confirmed),
        )
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    return {'ok': True, 'avatar_id': asset.get('avatar_id'), 'status': asset.get('status'), 'asset': asset}


@router.get('/api/personas/{persona_id}/voice/{voice_id}/status')
def get_persona_voice_asset_status(request: Request, persona_id: str, voice_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        asset = persona_asset_service.get_voice_asset_status(user_id, persona_id, voice_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not asset:
        raise HTTPException(status_code=404, detail='voice_asset_not_found')
    return {'ok': True, 'asset': asset, 'voice_id': asset.get('voice_id'), 'status': asset.get('status')}


@router.get('/api/personas/{persona_id}/avatar/clone/status')
def get_persona_avatar_clone_status(request: Request, persona_id: str, person_id: str = '', secretKey: str = '') -> dict:
    user_id = _avatar_clone_query_user_id(request, person_id, secretKey)
    try:
        persona = persona_service.get_persona(user_id, persona_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not persona:
        raise HTTPException(status_code=404, detail='persona_not_found')
    avatar_id = str(persona.get('avatar_id') or '').strip()
    asset = None
    if avatar_id:
        try:
            asset = persona_asset_service.get_avatar_asset_status(user_id, persona_id, avatar_id)
        except ValueError as exc:
            raise _persona_http_exception(str(exc))
    return _persona_avatar_clone_status_payload(user_id, persona, asset)


@router.get('/api/personas/{persona_id}/avatar/{avatar_id}/status')
def get_persona_avatar_asset_status(request: Request, persona_id: str, avatar_id: str) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        asset = persona_asset_service.get_avatar_asset_status(user_id, persona_id, avatar_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if not asset:
        raise HTTPException(status_code=404, detail='avatar_asset_not_found')
    return {'ok': True, 'asset': asset, 'avatar_id': asset.get('avatar_id'), 'status': asset.get('status')}


@router.get('/api/personas/{persona_id}/assets')
def list_persona_assets(request: Request, persona_id: str, limit: int = 200) -> dict:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        assets = persona_asset_service.list_assets(user_id, persona_id, limit=limit)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    return {'ok': True, **assets}


@router.get('/api/personas/{persona_id}/avatar/{avatar_id}/preview')
def persona_avatar_preview(request: Request, persona_id: str, avatar_id: str) -> FileResponse:
    current_user = _require_current_user(request)
    user_id = str(current_user.get('id') or '')
    try:
        path = persona_asset_service.avatar_preview_path(user_id, persona_id, avatar_id)
    except ValueError as exc:
        raise _persona_http_exception(str(exc))
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail='avatar_preview_not_found')
    return FileResponse(path)


@router.get('/api/access/grants')
def list_access_grants(request: Request, direction: str = 'owner', limit: int = 200) -> dict:
    current_user = _require_current_user(request)
    current_user_id = str(current_user.get('id') or '')
    if str(direction or '').strip().lower() == 'grantee':
        items = auth_service.list_grants_for_grantee(current_user_id, limit=limit)
    else:
        items = auth_service.list_grants_for_owner(current_user_id, limit=limit)
    return {'ok': True, 'direction': direction, 'items': items}


@router.post('/api/access/grants')
def create_access_grant(request: Request, payload: dict) -> dict:
    current_user = _require_current_user(request)
    current_user_id = str(current_user.get('id') or '')
    owner_user_id = str((payload or {}).get('owner_user_id') or current_user_id).strip() or current_user_id
    if owner_user_id != current_user_id:
        raise HTTPException(status_code=403, detail='grant_owner_mismatch')
    try:
        item = auth_service.grant_access(
            owner_user_id=owner_user_id,
            grantee_user_id=str((payload or {}).get('grantee_user_id') or ''),
            resource_scope=str((payload or {}).get('resource_scope') or ''),
            permission=str((payload or {}).get('permission') or 'read'),
            note=str((payload or {}).get('note') or ''),
            expires_at=str((payload or {}).get('expires_at') or ''),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.code)
    return {'ok': True, 'grant': item}


@router.get('/api/memory/users')
def api_memory_users(request: Request, limit: int = 500) -> dict:
    current_user = _current_user(request)
    if SINGLE_USER_MODE:
        primary_user_id = str(PRIMARY_USER_ID or '')
        return {
            'ok': True,
            'single_user_mode': True,
            'current_user_id': primary_user_id,
            'users': [{
                'id': primary_user_id,
                'username': primary_user_id,
                'display_name': primary_user_id,
                'status': 'active',
            }],
        }
    if getattr(auth_service, 'enabled', False) and not current_user:
        raise HTTPException(status_code=401, detail='authentication_required')
    current_user_id = str((current_user or {}).get('id') or '')
    users = auth_service.list_accessible_users(current_user_id, 'memory', limit=limit) if current_user_id else []
    return {
        'ok': True,
        'single_user_mode': False,
        'current_user_id': current_user_id,
        'users': users,
    }

@router.get('/')
def index() -> FileResponse:
    """返回 Web 前端入口页。"""
    return FileResponse(frontend_dir / 'index.html')


@router.get('/health')
def health() -> dict:
    """聚合本服务与 LLM/ASR 探活、检索配置、时钟与日志路径，并刷新 status 文件。"""
    memory_health = chat_graph.memory_health()
    data = {
        'chat_api': {'ok': True, 'voice_upload': voice_reference_audio_runtime_status()},
        'llm': check_service(LLM_URL, 'llm'),
        'asr': check_service(ASR_URL, 'asr'),
        'sensevoice_emotion': check_service(SENSEVOICE_EMOTION_URL, 'sensevoice_emotion'),
        'memory': memory_health,
        'search': {'provider': 'bocha', 'configured': bool(TAVILY_API_KEY), 'fallback': 'none'},
        'mcp_content': {
            'provider': 'bocha',
            'enabled': MCP_CONTENT_SEARCH_ENABLED,
            'configured': bool(TAVILY_API_KEY),
            'fallback': 'none',
            'max_results': TAVILY_MAX_RESULTS,
        },
        'weather_cache': chat_graph.weather_cache_status(),
        'clock': {'tz': TZ_NAME, 'now': format_clock_context()},
        'log_files': {
            'chat': str(LOG_PATH),
            'search_pipeline': str(SEARCH_LOG_PATH),
            'memory_retrieval': str(MEMORY_RETRIEVAL_LOG_PATH),
            'final_response_prompt': str(FINAL_RESPONSE_PROMPT_LOG_PATH),
            'node_timing': str(NODE_TIMING_LOG_PATH),
            'llm': '/app/logs/llm_service.log',
            'asr': '/app/logs/asr_service.log',
            'sensevoice_emotion': '/app/logs/sensevoice_emotion.log',
            'status': str(STATUS_PATH),
        },
    }
    write_status(data)
    return data


@router.get('/api/frontend/contract')
def frontend_contract() -> dict:
    """Stable contract consumed by real frontend devices before opening streams."""
    return {
        'ok': True,
        'transport': {
            'chat_stream': 'POST /api/chat/text/stream application/x-ndjson',
            'audio_stream': 'POST /api/chat/audio/stream multipart/form-data',
            'audio_chunk': 'POST /api/chat/audio/chunk multipart/form-data',
            'tts_synthesize': 'POST /api/tts/synthesize application/json',
            'sensor_ingest': 'POST /api/sensors/units/ingest application/json',
        },
        'device_audio': {
            'websocket': 'WS /ws/device/audio',
            'capabilities': 'GET /api/device/audio/capabilities',
            'reset': 'POST /api/device/audio/reset',
            'sample_rate': 16000,
            'channels': 1,
            'sample_format': 'pcm_s16le',
            'frame_ms': 20,
            'frame_bytes': 640,
            'wake_speaker_lock': True,
        },
        'frontend_states': list(FRONTEND_STATES),
        'stream_event_types': [
            'state',
            'transcript',
            'utterance_pending',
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
        'digital_human': {
            'preferred_stream_mode': str(globals().get('DIGITAL_HUMAN_STREAM_MODE') or 'flashhead_frames').strip().lower() or 'flashhead_frames',
            'entry_stream_url': '/ws/avatar/{person_id}',
            'stream_modes': ['segment_video', 'ws_av_clocked', 'webrtc', 'webrtc_sync', 'flashhead_frames'],
            'av_ws': {
                'transport': 'WebSocket JSON control + binary media',
                'url': '/ws/av/{person_id}',
                'clock_mode': 'audio_master',
                'control_format': 'json',
                'media_format': 'binary',
                'video_codec': 'jpeg',
                'audio_codec': 'pcm_s16le',
            },
            'webrtc_signaling': {
                'transport': 'WebSocket JSON',
                'url': '/ws/avatar/{person_id}',
                'message_types': ['webrtc_offer', 'webrtc_answer', 'webrtc_ice', 'webrtc_ready', 'webrtc_error'],
                'ice_servers': _digital_human_ice_servers() if '_digital_human_ice_servers' in globals() else [],
            },
            'compatibility': {
                'digital_human_start_stream_url_unchanged': True,
                'existing_http_apis_unchanged': True,
                'new_fields_are_optional': True,
            },
        },
        'error_codes': ERROR_CODES,
        'privacy': {
            'redacted_fields': ['api_key', 'token', 'phone', 'address', 'reference_audio_path', 'reference_image_path', 'output_path'],
            'frontend_receives_secrets': False,
            'audio_and_face_files_are_runtime_artifacts': True,
        },
    }


@router.get('/api/memory/health')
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
        'profile': health.get('profile', ''),
        'features': health.get('features', {}),
        'scopemem': health.get('scopemem', {}),
    }


@router.get('/api/memory/list')
def api_memory_list(request: Request, user_id: str = '', limit: int = 50) -> dict:
    requested_user_id = effective_memory_user_id(requested_or_primary_user_id(user_id), request)
    if not requested_user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = requested_user_id
    items = chat_graph.list_long_term_memories(resolved_user_id, limit=limit)
    return {'ok': True, 'user_id': requested_user_id, 'resolved_user_id': resolved_user_id, 'count': len(items), 'items': items}


@router.get('/api/reminders/list')
def api_reminders_list(request: Request, person_id: str = '') -> dict:
    requested_user_id = effective_resource_user_id(requested_or_primary_user_id(_required_person_id(person_id)), request, scope='reminder')
    if not requested_user_id:
        return {'ok': False, 'error': 'person_id is required'}
    resolved_user_id = requested_user_id
    return chat_graph.list_reminders(resolved_user_id)


@router.get('/api/reminders/poll')
def api_reminders_poll(request: Request, person_id: str = '') -> dict:
    requested_user_id = effective_resource_user_id(requested_or_primary_user_id(_required_person_id(person_id)), request, scope='reminder')
    if not requested_user_id:
        return {'ok': False, 'should_speak': False, 'error': 'person_id is required'}
    resolved_user_id = requested_user_id
    return chat_graph.poll_due_reminders(resolved_user_id)


@router.post('/api/memory/search')
def api_memory_search(request: Request, payload: dict) -> dict:
    user_id = effective_memory_user_id(requested_or_primary_user_id((payload or {}).get('user_id')), request)
    query = str((payload or {}).get('query') or '').strip()
    top_k = int((payload or {}).get('top_k') or 5)
    if not user_id or not query:
        return {'ok': False, 'error': 'user_id and query are required'}
    resolved_user_id = user_id
    items = chat_graph.search_long_term_memories(resolved_user_id, query, top_k=top_k)
    return {'ok': True, 'user_id': user_id, 'resolved_user_id': resolved_user_id, 'query': query, 'count': len(items), 'items': items}


@router.post('/api/memory/clear')
def api_memory_clear(request: Request, payload: dict) -> dict:
    user_id = effective_memory_user_id(requested_or_primary_user_id((payload or {}).get('user_id')), request)
    if not user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = user_id
    result = chat_graph.clear_long_term_memories(resolved_user_id)
    return {'ok': bool(result.get('ok', False)), 'user_id': user_id, 'resolved_user_id': resolved_user_id, **result}


@router.post('/api/memory/cleanup')
def api_memory_cleanup(request: Request, payload: dict) -> dict:
    user_id = effective_memory_user_id(requested_or_primary_user_id((payload or {}).get('user_id')), request)
    if not user_id:
        return {'ok': False, 'error': 'user_id is required'}
    dry_run = bool((payload or {}).get('dry_run', False))
    limit_raw = (payload or {}).get('limit')
    try:
        limit = int(limit_raw) if limit_raw is not None else None
    except (TypeError, ValueError):
        limit = None
    resolved_user_id = user_id
    result = chat_graph.cleanup_long_term_memories(resolved_user_id, dry_run=dry_run, limit=limit)
    return {'ok': bool(result.get('ok', False)), 'user_id': user_id, 'resolved_user_id': resolved_user_id, **result}


@router.delete('/api/memory/{memory_id}')
def api_memory_delete(request: Request, memory_id: str, user_id: str = '') -> dict:
    requested_user_id = effective_memory_user_id(requested_or_primary_user_id(user_id), request)
    if not requested_user_id:
        return {'ok': False, 'error': 'user_id is required'}
    resolved_user_id = requested_user_id
    result = chat_graph.delete_long_term_memory(resolved_user_id, memory_id)
    return {'ok': bool(result.get('ok', False)), 'user_id': requested_user_id, 'resolved_user_id': resolved_user_id, **result}


@router.post('/api/memory/write_test')
def api_memory_write_test(request: Request, payload: dict) -> dict:
    user_id = effective_memory_user_id(requested_or_primary_user_id((payload or {}).get('user_id')), request)
    user_text = str((payload or {}).get('user_text') or '').strip()
    assistant_text = str((payload or {}).get('assistant_text') or '').strip()
    context = (payload or {}).get('context') or {}
    if not user_id or not user_text or not assistant_text:
        return {'ok': False, 'error': 'user_id, user_text and assistant_text are required'}
    try:
        resolved_user_id = user_id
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


@router.get('/ops/search-log')
def ops_search_log(lines: int = 80) -> dict:
    """返回 search_pipeline.log 尾部若干行，便于运维抽查。"""
    if not SEARCH_LOG_PATH.exists():
        return {'ok': False, 'error': 'search log not found'}
    raw = SEARCH_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 500)) :]
    return {'ok': True, 'path': str(SEARCH_LOG_PATH), 'tail': tail}


@router.get('/ops/memory-retrieval-log')
def ops_memory_retrieval_log(lines: int = 120) -> dict:
    """返回 memory_retrieval.log 尾部若干行（记忆检索 query + 命中条）。"""
    if not MEMORY_RETRIEVAL_LOG_PATH.exists():
        return {'ok': False, 'error': 'memory retrieval log not found'}
    raw = MEMORY_RETRIEVAL_LOG_PATH.read_text(encoding='utf-8', errors='ignore').splitlines()
    tail = raw[-max(1, min(lines, 800)) :]
    return {'ok': True, 'path': str(MEMORY_RETRIEVAL_LOG_PATH), 'tail': tail}


@router.get('/ops/final-prompt-log')
def ops_final_prompt_log(
    request: Request,
    lines: int = 200,
    session_id: str = '',
    turn_id: int | None = None,
) -> dict:
    """按 session_id / turn_id 过滤 final_response_prompt.log，便于精确抽查。"""
    _require_service_token(request)
    if not FINAL_RESPONSE_PROMPT_LOG_PATH.exists():
        return {'ok': False, 'error': 'final response prompt log not found'}
    raw = FINAL_RESPONSE_PROMPT_LOG_PATH.read_text(encoding='utf-8', errors='ignore')
    blocks = [part.strip() for part in raw.split('\n' + '=' * 72 + '\n') if part.strip()]
    session_filter = str(session_id or '').strip()
    turn_filter = turn_id if turn_id is not None else None
    filtered: list[str] = []
    for block in blocks:
        if session_filter and f"session_id={session_filter}" not in block:
            continue
        if turn_filter is not None and f"turn_id={turn_filter}" not in block:
            continue
        filtered.append(block)
    keep_n = max(1, min(lines, 2000))
    tail = filtered[-keep_n:]
    return {
        'ok': True,
        'path': str(FINAL_RESPONSE_PROMPT_LOG_PATH),
        'session_id': session_filter,
        'turn_id': turn_filter,
        'block_count': len(filtered),
        'blocks': tail,
    }


@router.get('/ops/status')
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
    person_id = resolve_session_id(_required_person_id(payload.get('person_id')))
    state = chat_graph._init_run_state(person_id, text or '你好', _coerce_units(payload))
    if isinstance(state_in, dict):
        state.update(state_in)
        state['session_id'] = person_id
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


@router.get('/api/graph/nodes')
def graph_nodes() -> dict:
    """返回流程图节点、当前实现状态和已暴露接口，供后续逐节点补全。"""
    nodes = []
    for item in FLOW_NODE_SERVICES:
        node = dict(item)
        if node['id'] == 'mcp_content':
            node['configured'] = bool(TAVILY_API_KEY)
            node['provider'] = 'bocha'
            node['fallback'] = 'none'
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


@router.post('/api/graph/diagnose')
def graph_diagnose(request: Request, payload: dict) -> dict:
    """运行一次文本链路并返回流程图节点耗时，方便定位卡在哪个节点。"""
    units = _coerce_units(payload)
    person_id = _effective_person_id((payload or {}).get('person_id'), request)
    text = str(payload.get('text') or payload.get('user_text') or '你好').strip() or '你好'
    pending_before = chat_graph._pending_clarifications.get(person_id)
    working_context_before = chat_graph._working_context_snapshot(person_id) if hasattr(chat_graph, '_working_context_snapshot') else {}
    out = chat_graph.run(person_id, text, units=units)
    pending_after = chat_graph._pending_clarifications.get(person_id)
    working_context_after = chat_graph._working_context_snapshot(person_id) if hasattr(chat_graph, '_working_context_snapshot') else {}
    return _external_person_payload({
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
        'working_context_before': working_context_before,
        'working_context_after': working_context_after,
        'flowchart_timings': aggregate_timings_for_flowchart(out.get('node_timings', [])),
        'pending_clarification_after': pending_after or {},
    })


@router.post('/api/person/clear')
def clear_person(request: Request, payload: dict) -> dict:
    """清理指定人员的澄清状态、短期记忆和音频分片缓存，用于调试前端对话污染。"""
    person_id = _effective_person_id((payload or {}).get('person_id'), request)
    chat_graph._pending_clarifications.pop(person_id, None)
    chat_graph._session_memory.pop(person_id, None)
    chat_graph._session_turns.pop(person_id, None)
    if hasattr(chat_graph, '_session_working_context'):
        chat_graph._session_working_context.pop(person_id, None)
    clear_audio_session(person_id)
    return {'ok': True, 'person_id': person_id}


@router.post('/api/nodes/{node_name}')
def run_graph_node(request: Request, node_name: str, payload: dict) -> dict:
    """单节点调试接口。传入 text/person_id/units/state，返回该节点更新后的 ChatState。"""
    payload = dict(payload or {})
    payload['person_id'] = _effective_person_id(payload.get('person_id'), request)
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


@router.post('/api/sensors/units/ingest')
def ingest_units_sensor_data(request: Request, payload: dict) -> dict:
    """External edge-sensor ingress for UniTS risk context without triggering chat/actions."""
    payload = payload or {}
    person_id = _effective_person_id(payload.get('person_id'), request, secret_key=_payload_secret(payload))
    units_payload = payload.get('units') if isinstance(payload.get('units'), dict) else {
        key: value
        for key, value in payload.items()
        if key not in {'person_id', 'user_id', 'metadata', 'secretKey', 'deviceSn', 'device_sn'}
    }
    t0 = time.perf_counter()
    try:
        detected = chat_graph._units_detector.detect(units_payload, session_id=person_id)
    except TypeError:
        detected = chat_graph._units_detector.detect(units_payload)
    return {
        'ok': True,
        'person_id': person_id,
        'node': 'units',
        'sensor_risk_context': detected.get('sensor_risk_context', {}),
        'units_result': detected.get('units_result') or detected,
        'units_model': detected.get('model', {}),
        'units_alerts': detected.get('alerts', []),
        'risk_level': detected.get('risk_level', 'normal'),
        'metadata': payload.get('metadata') if isinstance(payload.get('metadata'), dict) else {},
        'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2),
    }


@router.post('/api/notifications/test')
def api_notifications_test(request: Request, payload: dict) -> dict:
    """Exercise notification loop without exposing raw contact or health data."""
    payload = payload or {}
    message = redact_text(payload.get('message') or '上线前通知链路测试', max_chars=200)
    target = str(payload.get('target') or os.getenv('NOTIFICATION_DEFAULT_TARGET', 'family_and_care_center'))
    channel = str(payload.get('channel') or os.getenv('NOTIFICATION_DEFAULT_CHANNEL', 'send_message'))
    person_id = _effective_person_id(payload.get('person_id'), request)
    result = send_message(
        channel=channel,
        target=target,
        message=message,
        metadata=redact_payload({
            'source': 'api_notifications_test',
            'person_id': person_id,
            'risk_level': payload.get('risk_level', 'test'),
            'contact': payload.get('contact', ''),
        }),
    ).to_dict()
    resource = register_inline_resource(
        owner_user_id=person_id,
        session_id=person_id,
        resource_type='high_risk_notification_record',
        payload=result,
        metadata={'source': 'api_notifications_test', 'channel': channel, 'target': target},
    )
    task = create_task_record(
        user_id=person_id,
        session_id=person_id,
        task_type='notification',
        status='success' if bool(result.get('ok')) else 'failed',
        error_message=str(result.get('error') or ''),
        output_resource_id=str(resource.get('resource_id') or ''),
        metadata={'notification_result': result},
    )
    return {
        'ok': bool(result.get('ok')),
        'frontend_state': 'idle' if result.get('ok') else 'alerting',
        'task_id': str(task.get('task_id') or ''),
        'result': {
            **result,
            'task_id': str(task.get('task_id') or ''),
            'output_resource_id': str(resource.get('resource_id') or ''),
            'output_url': resource_access_url(str(resource.get('resource_id') or '')),
        },
    }


@router.post('/api/tts/synthesize')
def synthesize_tts_audio(request: Request, payload: dict) -> dict:
    """External text-to-speech entrypoint: synthesize text and return a playable audio URL."""
    payload = payload or {}
    text = str(payload.get('text') or '').strip()
    if not text:
        raise HTTPException(status_code=400, detail='text_required')
    if len(text) > TTS_SPEAK_MAX_CHARS:
        raise HTTPException(status_code=400, detail='text_too_long')

    secret_key = _payload_secret(payload)
    person_id = _effective_person_id(payload.get('person_id'), request, secret_key=secret_key)
    role_id, role_source = _chat_role_selection_for_request(person_id, request, payload, secret_key=secret_key)
    persona = _resolve_chat_persona(person_id, request, role_id, secret_key=secret_key, persona_source=role_source)
    persona_voice = _normalize_persona_voice(persona)
    voice_profile = None if persona_voice else get_active_voice_profile(person_id)
    emotion = str(payload.get('emotion') or 'neutral').strip() or 'neutral'

    t0 = time.perf_counter()
    try:
        tts_payload = _post_tts_segment_pcm(text, emotion, voice_profile, persona_voice)
    except Exception as exc:
        logger.exception('tts synthesize api exception person=%s role=%s text_len=%d: %s', person_id, role_id, len(text), exc)
        raise HTTPException(status_code=502, detail='tts_synthesis_failed')
    audio_url = str((tts_payload or {}).get('audio_url') or '').strip()
    if not (tts_payload or {}).get('ok') or not audio_url:
        logger.warning(
            'tts synthesize api failed person=%s role=%s text_len=%d error=%s',
            person_id,
            role_id,
            len(text),
            str((tts_payload or {}).get('error') or 'missing_audio_url')[:200],
        )
        raise HTTPException(status_code=502, detail='tts_synthesis_failed')

    resource = register_remote_resource(
        owner_user_id=person_id,
        session_id=person_id,
        resource_type='tts_audio_output',
        upstream_url=_internal_service_url(SPEECH_SERVICE_URL, audio_url),
        content_type='audio/wav',
        metadata={
            'source': 'api_tts_synthesize',
            'text_len': len(text),
            'emotion': emotion,
            'raw_audio_url': audio_url,
            'voice_id_requested': str(tts_payload.get('voice_id_requested') or ''),
            'voice_provider_used': str(tts_payload.get('voice_provider_used') or ''),
        },
    )
    resource_id = str(resource.get('resource_id') or '')
    public_audio_url = resource_access_url(resource_id)
    voice_id = str(
        tts_payload.get('voice_id_requested')
        or (persona_voice or {}).get('voice_id')
        or (voice_profile or {}).get('voice_id')
        or ''
    )
    voice_provider = str(
        tts_payload.get('voice_provider_used')
        or (persona_voice or {}).get('voice_provider')
        or ('voice_clone' if voice_profile else 'default')
    )
    return {
        'ok': True,
        'person_id': person_id,
        'audio_url': public_audio_url,
        'tts_audio_url': public_audio_url,
        'audio_resource_id': resource_id,
        'resource_id': resource_id,
        'content_type': 'audio/wav',
        'sample_rate': int(tts_payload.get('sample_rate') or TTS_SAMPLE_RATE),
        'channels': int(tts_payload.get('channels') or 1),
        'format': str(tts_payload.get('format') or 'pcm_s16le'),
        'voice_id': voice_id,
        'voice_provider': voice_provider,
        'voice_fallback': bool(tts_payload.get('voice_fallback')),
        'voice_fallback_reason': str(tts_payload.get('voice_fallback_reason') or ''),
        'cache_hit': bool(tts_payload.get('cache_hit')),
        'elapsed_ms': round((time.perf_counter() - t0) * 1000, 2),
    }


@router.post('/api/tts/voice/upload')
async def upload_tts_voice_reference(
    request: Request = None,
    file: UploadFile = File(...),
    person_id: str = Form(''),
    ref_text: str = Form(''),
    secretKey: str = Form(''),
) -> dict:
    """保存当前人员的 TTS 音色克隆参考音频。"""
    if hasattr(request, 'read') and not hasattr(file, 'read'):
        file = request
        request = None
    try:
        audio_bytes = await file.read()
        resolved_person_id = _effective_person_id_for_direct_call(person_id, request, secret_key=secretKey)
        persona = _legacy_compat_persona(resolved_person_id)
        if persona:
            asset = persona_asset_service.create_ready_voice_asset_from_upload(
                resolved_person_id,
                str(persona.get('id') or ''),
                filename=file.filename or 'reference.wav',
                content_type=file.content_type or '',
                file_bytes=audio_bytes,
                voice_name=str(file.filename or '会话兼容音色'),
                voice_provider=str(persona.get('voice_provider') or 'qwen3_tts'),
                ref_text=ref_text,
                bind_to_persona=True,
            )
            logger.info(
                'legacy voice upload stored as persona asset user_id=%s persona_id=%s voice_id=%s file=%s bytes=%s',
                resolved_person_id,
                str(persona.get('id') or ''),
                str(asset.get('voice_id') or ''),
                file.filename,
                len(audio_bytes),
            )
            return _legacy_voice_asset_response(asset, resolved_person_id)
        profile = save_voice_profile(
            resolved_person_id,
            audio_bytes,
            file.filename or 'reference.wav',
            file.content_type or '',
            ref_text=ref_text,
        )
        if profile.get('reference_audio_path'):
            register_local_resource(
                resolved_person_id,
                resolved_person_id,
                'voice_reference_audio',
                str(profile.get('reference_audio_path') or ''),
                content_type=str(profile.get('content_type') or ''),
                metadata={'voice_id': str(profile.get('voice_id') or ''), 'filename': str(profile.get('filename') or '')},
                resource_id=str(profile.get('voice_id') or ''),
            )
        logger.info(
            'voice clone upload ok person=%s voice_id=%s file=%s bytes=%s duration=%s',
            profile.get('session_id'),
            profile.get('voice_id'),
            profile.get('filename'),
            profile.get('size_bytes'),
            profile.get('duration_sec'),
        )
        data = {'ok': True, **_sanitize_voice_profile_for_api(profile), 'voice_clone_enabled': True}
        data.setdefault('person_id', str(profile.get('session_id') or resolved_person_id))
        return data
    except ValueError as exc:
        logger.warning('voice clone upload rejected person=%s file=%s err=%s', person_id, getattr(file, 'filename', ''), exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception('voice clone upload failed person=%s file=%s: %s', person_id, getattr(file, 'filename', ''), exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post('/api/tts/voice/reset')
def reset_tts_voice(request: Request = None, payload: dict | None = None) -> dict:
    """当前人员切回默认音色，不删除历史参考音频。"""
    if isinstance(request, dict) and payload is None:
        payload = request
        request = None
    payload = payload or {}
    resolved_person_id = _effective_person_id_for_direct_call(payload.get('person_id'), request)
    persona = _legacy_compat_persona(resolved_person_id)
    if persona and str(persona.get('voice_id') or '').strip():
        try:
            persona_service.clear_persona_voice(resolved_person_id, str(persona.get('id') or ''))
        except Exception as exc:
            logger.warning('legacy voice reset persona clear failed user_id=%s persona_id=%s err=%s', resolved_person_id, str(persona.get('id') or ''), exc)
    result = reset_voice_profile(resolved_person_id)
    return {
        'ok': bool(result.get('ok', True)),
        'person_id': str(result.get('session_id') or ''),
        'voice_clone_enabled': False,
        'previous_voice_id': str(result.get('previous_voice_id') or ''),
    }


@router.get('/api/tts/voice/status')
def tts_voice_status(request: Request = None, person_id: str = '') -> dict:
    """查询当前人员是否启用了音色克隆。"""
    resolved_person_id = _effective_person_id_for_direct_call(person_id, request)
    persona_profile = _voice_profile_from_persona(_legacy_compat_persona(resolved_person_id))
    if persona_profile:
        profile = _sanitize_voice_profile_for_api(persona_profile)
        return {
            'ok': True,
            'person_id': resolved_person_id,
            'voice_clone_enabled': True,
            'voice_id': str(persona_profile.get('voice_id') or ''),
            'resource_id': str(persona_profile.get('voice_id') or ''),
            'profile': profile,
            'clone_available': True,
            'legacy_compat': True,
        }
    status = get_voice_status(resolved_person_id)
    profile = _sanitize_voice_profile_for_api((status or {}).get('profile'))
    return {
        'ok': bool((status or {}).get('ok', True)),
        'person_id': str((status or {}).get('session_id') or ''),
        'voice_clone_enabled': bool((status or {}).get('voice_clone_enabled')),
        'voice_id': str((status or {}).get('voice_id') or ''),
        'resource_id': str((status or {}).get('voice_id') or ''),
        'profile': profile,
        'clone_available': bool((status or {}).get('clone_available')),
    }


@router.post('/api/digital-human/face/upload')
async def upload_digital_human_face(
    request: Request,
    file: UploadFile = File(...),
    person_id: str = Form(''),
    secretKey: str = Form(''),
) -> dict:
    """保存当前人员的 FlashHead 真人参考照片。"""
    try:
        image_bytes = await file.read()
        resolved_person_id = _effective_person_id_for_direct_call(person_id, request, secret_key=secretKey)
        persona = _legacy_compat_persona(resolved_person_id)
        if persona:
            asset = persona_asset_service.create_ready_avatar_asset_from_upload(
                resolved_person_id,
                str(persona.get('id') or ''),
                filename=file.filename or 'face.jpg',
                content_type=file.content_type or '',
                file_bytes=image_bytes,
                avatar_name=str(file.filename or '会话兼容形象'),
                avatar_provider=str(persona.get('avatar_provider') or 'flashhead'),
                bind_to_persona=True,
            )
            logger.info(
                'legacy face upload stored as persona asset user_id=%s persona_id=%s avatar_id=%s file=%s bytes=%s',
                resolved_person_id,
                str(persona.get('id') or ''),
                str(asset.get('avatar_id') or ''),
                file.filename,
                len(image_bytes),
            )
            return _legacy_face_asset_response(asset, resolved_person_id)
        profile = save_digital_human_face_profile(
            resolved_person_id,
            image_bytes,
            file.filename or 'face.jpg',
            file.content_type or '',
        )
        if profile.get('reference_image_path'):
            register_local_resource(
                resolved_person_id,
                resolved_person_id,
                'digital_human_face_image',
                str(profile.get('reference_image_path') or ''),
                content_type=str(profile.get('content_type') or ''),
                metadata={'face_id': str(profile.get('face_id') or ''), 'filename': str(profile.get('filename') or '')},
                resource_id=str(profile.get('face_id') or ''),
            )
        logger.info(
            'digital human face upload ok person=%s face_id=%s file=%s bytes=%s',
            profile.get('session_id'),
            profile.get('face_id'),
            profile.get('filename'),
            profile.get('size_bytes'),
        )
        data = {'ok': True, **_sanitize_face_profile_for_api(profile), 'custom_face_enabled': True}
        data.setdefault('person_id', str(profile.get('session_id') or resolved_person_id))
        return data
    except ValueError as exc:
        logger.warning('digital human face upload rejected person=%s file=%s err=%s', person_id, file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception('digital human face upload failed person=%s file=%s: %s', person_id, file.filename, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post('/api/digital-human/face/reset')
def reset_digital_human_face(request: Request, payload: dict | None = None) -> dict:
    """当前人员切回默认 FlashHead 参考图，不删除历史照片。"""
    payload = payload or {}
    resolved_person_id = _effective_person_id_for_direct_call(payload.get('person_id'), request)
    persona = _legacy_compat_persona(resolved_person_id)
    if persona and str(persona.get('avatar_id') or '').strip():
        try:
            persona_service.clear_persona_avatar(resolved_person_id, str(persona.get('id') or ''))
        except Exception as exc:
            logger.warning('legacy face reset persona clear failed user_id=%s persona_id=%s err=%s', resolved_person_id, str(persona.get('id') or ''), exc)
    result = reset_digital_human_face_profile(resolved_person_id)
    return {
        'ok': bool(result.get('ok', True)),
        'person_id': str(result.get('session_id') or ''),
        'custom_face_enabled': False,
        'previous_face_id': str(result.get('previous_face_id') or ''),
    }


@router.get('/api/digital-human/face/status')
def digital_human_face_status(request: Request, person_id: str = '') -> dict:
    """查询当前人员是否启用了真人参考照片。"""
    resolved_person_id = _effective_person_id_for_direct_call(person_id, request)
    persona_profile = _face_profile_from_persona(_legacy_compat_persona(resolved_person_id))
    if persona_profile:
        profile = _sanitize_face_profile_for_api(persona_profile)
        if persona_profile.get('image_url'):
            profile['image_url'] = str(persona_profile.get('image_url') or '')
        return {
            'ok': True,
            'person_id': resolved_person_id,
            'custom_face_enabled': True,
            'face_id': str(persona_profile.get('face_id') or ''),
            'resource_id': str(persona_profile.get('face_id') or ''),
            'profile': profile,
            'legacy_compat': True,
        }
    status = get_digital_human_face_status(resolved_person_id)
    profile = _sanitize_face_profile_for_api((status or {}).get('profile'))
    return {
        'ok': bool((status or {}).get('ok', True)),
        'person_id': str((status or {}).get('session_id') or ''),
        'custom_face_enabled': bool((status or {}).get('custom_face_enabled')),
        'face_id': str((status or {}).get('face_id') or ''),
        'resource_id': str((status or {}).get('face_id') or ''),
        'profile': profile,
    }


@router.get('/api/digital-human/face/file/{face_id}')
def digital_human_face_file(request: Request, face_id: str) -> FileResponse:
    """返回当前保存的真人参考照片预览。"""
    with DIGITAL_HUMAN_FACE_LOCK:
        profile = dict(DIGITAL_HUMAN_FACE_PROFILES.get(face_id, {}))
    owner_user_id = str(profile.get('session_id') or '')
    _authorize_owner_scope(owner_user_id, request, 'face')
    path = Path(str(profile.get('reference_image_path') or ''))
    if not profile or not path.exists():
        raise HTTPException(status_code=404, detail='face_image_not_found')
    return FileResponse(path, media_type=str(profile.get('content_type') or 'image/jpeg'))


def _task_scope(task_type: str) -> str:
    value = str(task_type or '').strip().lower()
    if value == 'digital_human':
        return 'digital_human_output'
    if value == 'tts':
        return 'voice'
    if value == 'notification':
        return 'high_risk_notification'
    return 'task'


def _normalize_upstream_url(url: str) -> str:
    clean = str(url or '').strip()
    if not clean:
        return ''
    if clean.startswith('http://') or clean.startswith('https://'):
        return clean
    if clean.startswith('/'):
        return f'{VISION_SERVICE_URL}{clean}'
    return f'{VISION_SERVICE_URL}/{clean}'


def _refresh_task_from_remote(task: dict) -> dict:
    task = dict(task or {})
    remote_poll_url = str(task.get('remote_poll_url') or '')
    if not remote_poll_url:
        return task
    try:
        resp = requests.get(_normalize_upstream_url(remote_poll_url), timeout=30)
        data = resp.json() if resp.headers.get('content-type', '').startswith('application/json') else {}
    except Exception as exc:
        updated = update_task_record(str(task.get('task_id') or ''), status='failed', error_message=str(exc))
        return dict(updated or task)
    video_url = str(data.get('video_url') or '')
    output_resource_id = str(task.get('output_resource_id') or '')
    if video_url and not output_resource_id:
        resource = register_remote_resource(
            owner_user_id=str(task.get('user_id') or ''),
            session_id=str(task.get('session_id') or task.get('user_id') or ''),
            resource_type='digital_human_video',
            upstream_url=_normalize_upstream_url(video_url),
            content_type='video/mp4',
            metadata={'remote_task_id': str(data.get('task_id') or task.get('remote_task_id') or ''), 'source': 'vision_service'},
        )
        output_resource_id = str(resource.get('resource_id') or '')
    updated = update_task_record(
        str(task.get('task_id') or ''),
        status='success' if str(data.get('status') or '') == 'success' and output_resource_id else str(data.get('status') or task.get('status') or ''),
        error_message='' if str(data.get('status') or '') == 'success' else str(data.get('message') or task.get('error_message') or ''),
        output_resource_id=output_resource_id,
        metadata={'remote_result': data},
    )
    return dict(updated or task)


@router.get('/api/tasks/{task_id}')
def api_task_status(request: Request, task_id: str) -> dict:
    task = get_task_record(task_id)
    if not task:
        raise HTTPException(status_code=404, detail='task_not_found')
    _authorize_owner_scope(str(task.get('user_id') or ''), request, _task_scope(str(task.get('task_type') or 'task')))
    status_value = str(task.get('status') or '')
    if status_value in {'queued', 'running', 'streaming'} and str(task.get('remote_poll_url') or ''):
        task = _refresh_task_from_remote(task)
    payload = _sanitize_task_record_for_api(task)
    payload['poll_url'] = task_status_url(task_id)
    payload['resource_id'] = str((task or {}).get('output_resource_id') or '')
    payload['video_url'] = payload.get('output_url') or ''
    return {'ok': payload.get('status') == 'success', **payload}


@router.get('/api/resources/{resource_id}')
def api_resource_access(request: Request, resource_id: str):
    resource = get_resource_record(resource_id)
    if not resource:
        with DIGITAL_HUMAN_FACE_LOCK:
            face_profile = dict(DIGITAL_HUMAN_FACE_PROFILES.get(resource_id, {}))
        if face_profile:
            owner_user_id = str(face_profile.get('session_id') or '')
            _authorize_resource_owner_scope(owner_user_id, request, 'face')
            path = Path(str(face_profile.get('reference_image_path') or ''))
            if not path.exists():
                raise HTTPException(status_code=404, detail='resource_not_found')
            return FileResponse(path, media_type=str(face_profile.get('content_type') or 'image/jpeg'))
        with VOICE_PROFILE_LOCK:
            voice_profile = dict(VOICE_PROFILES.get(resource_id, {}))
        if voice_profile:
            owner_user_id = str(voice_profile.get('session_id') or '')
            _authorize_resource_owner_scope(owner_user_id, request, 'voice')
            path = Path(str(voice_profile.get('reference_audio_path') or ''))
            if not path.exists():
                raise HTTPException(status_code=404, detail='resource_not_found')
            return FileResponse(path, media_type=str(voice_profile.get('content_type') or 'application/octet-stream'))
        raise HTTPException(status_code=404, detail='resource_not_found')
    resource_type = str(resource.get('resource_type') or '')
    scope = {
        'voice_reference_audio': 'voice',
        'tts_audio_output': 'voice',
        'digital_human_face_image': 'face',
        'digital_human_video': 'digital_human_output',
        'high_risk_notification_record': 'high_risk_notification',
    }.get(resource_type, 'resource')
    _authorize_resource_owner_scope(str(resource.get('owner_user_id') or ''), request, scope)
    storage_kind = str(resource.get('storage_kind') or '')
    if storage_kind == 'local_file':
        path = Path(str(resource.get('storage_value') or ''))
        if not path.exists():
            raise HTTPException(status_code=404, detail='resource_not_found')
        return FileResponse(path, media_type=str(resource.get('content_type') or 'application/octet-stream'))
    if storage_kind == 'inline_json':
        return JSONResponse(resource.get('payload') or {}, media_type=str(resource.get('content_type') or 'application/json'))
    if storage_kind == 'remote_url':
        upstream = str(resource.get('storage_value') or '')
        if not upstream:
            raise HTTPException(status_code=404, detail='resource_not_found')
        upstream_resp = requests.get(upstream, stream=True, timeout=120)
        if upstream_resp.status_code >= 400:
            raise HTTPException(status_code=502, detail='resource_proxy_failed')
        return StreamingResponse(
            upstream_resp.iter_content(chunk_size=8192),
            media_type=str(resource.get('content_type') or upstream_resp.headers.get('content-type') or 'application/octet-stream'),
        )
    raise HTTPException(status_code=500, detail='unsupported_resource_storage')


@router.post('/api/chat/text')
def chat_text(request: Request, payload: dict):
    """文本对话：body 含 person_id、text。"""
    units = _coerce_units(payload)
    secret_key = _payload_secret(payload)
    person_id = _effective_person_id((payload or {}).get('person_id'), request, secret_key=secret_key)
    text = payload.get('text', '').strip() or '你好'
    role_id, role_source = _chat_role_selection_for_request(person_id, request, payload, secret_key=secret_key)
    persona = _resolve_chat_persona(person_id, request, role_id, secret_key=secret_key, persona_source=role_source)
    switch_result = _resolve_spoken_role_switch(person_id, text, persona, request=request, payload=payload, secret_key=secret_key)
    if switch_result.get('matched') and isinstance(switch_result.get('persona'), dict):
        persona = switch_result['persona']
    return _external_person_payload(_with_role_switch_payload(chat_graph.run(
        person_id,
        text,
        units=units,
        persona=persona,
    ), switch_result))


@router.post('/api/chat/text/stream')
def chat_text_stream(request: Request, payload: dict):
    """文本对话流式：NDJSON。含 type=token 的增量与最后一条 type=done（字段同 chat_text）。"""
    units = _coerce_units(payload)
    secret_key = _payload_secret(payload)
    person_id = _effective_person_id((payload or {}).get('person_id'), request, secret_key=secret_key)
    text = payload.get('text', '').strip() or '你好'
    role_id, role_source = _chat_role_selection_for_request(person_id, request, payload, secret_key=secret_key)
    persona = _resolve_chat_persona(person_id, request, role_id, secret_key=secret_key, persona_source=role_source)
    device_sn = _request_device_sn(request, payload)
    digital_human_transport = _device_transport_for_request(request, payload)
    switch_result = _resolve_spoken_role_switch(person_id, text, persona, request=request, payload=payload, secret_key=secret_key)
    if switch_result.get('matched') and isinstance(switch_result.get('persona'), dict):
        persona = switch_result['persona']
    turn_context = _begin_turn_context(
        person_id,
        client_turn_id=(payload or {}).get('client_turn_id'),
        device_sn=device_sn,
        digital_human_transport=digital_human_transport,
    )

    def gen() -> Iterator[str]:
        if switch_result.get('matched') and isinstance(switch_result.get('event'), dict):
            yield json.dumps(_external_stream_event(turn_context, switch_result['event']), ensure_ascii=False) + '\n'
        for evt in chat_graph.iter_stream_events(person_id, text, units=units, persona=persona, turn_context=turn_context):
            yield json.dumps(_external_stream_event(turn_context, evt), ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


@router.post('/api/chat/audio')
async def chat_audio(
    request: Request,
    file: UploadFile = File(...),
    person_id: str = Form(''),
    role_id: str = Form(''),
    persona_id: str = Form(''),
    deviceSn: str = Form(''),
    device_sn: str = Form(''),
    secretKey: str = Form(''),
):
    """上传音频 → ASR 与 SenseVoice 情绪（默认可并行）→ 与文本链路相同的图推理。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    resolved_person_id = _effective_person_id(person_id, request, secret_key=secretKey)
    device_payload = {'role_id': role_id, 'persona_id': persona_id, 'deviceSn': deviceSn, 'device_sn': device_sn}
    selected_role_id, role_source = _chat_role_selection_for_request(resolved_person_id, request, device_payload, secret_key=secretKey)
    persona = _resolve_chat_persona(resolved_person_id, request, selected_role_id, secret_key=secretKey, persona_source=role_source)
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes,
        CHAT_AUDIO_ASR_EMOTION_PARALLEL,
        filename=file.filename,
        content_type=file.content_type,
        session_id=resolved_person_id,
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

    switch_result = _resolve_spoken_role_switch(resolved_person_id, text, persona, request=request, payload=device_payload, secret_key=secretKey)
    if switch_result.get('matched') and isinstance(switch_result.get('persona'), dict):
        persona = switch_result['persona']
    out = chat_graph.run(resolved_person_id, text, emotion_preset=emotion_preset, persona=persona)
    out = _with_role_switch_payload(out, switch_result)
    pipeline_wall_ms = (time.perf_counter() - t_pipeline) * 1000
    merged = pre_asr + list(out.get('node_timings') or [])
    out['node_timings'] = merged
    timing_md = build_timing_markdown(merged, pipeline_wall_ms)
    write_node_timing_trace('audio', resolved_person_id, out.get('user_text', ''), pipeline_wall_ms, timing_md)
    out['pipeline_wall_ms'] = round(pipeline_wall_ms, 2)
    return _external_person_payload(out)


@router.post('/api/chat/audio/stream')
async def chat_audio_stream(
    request: Request,
    file: UploadFile = File(...),
    person_id: str = Form(''),
    role_id: str = Form(''),
    persona_id: str = Form(''),
    deviceSn: str = Form(''),
    device_sn: str = Form(''),
    client_turn_id: str = Form(''),
    digital_human_transport: str = Form(''),
    secretKey: str = Form(''),
):
    """上传音频 → ASR 与 SenseVoice（默认可并行）→ NDJSON 流；首行可为 transcript。"""
    t_pipeline = time.perf_counter()
    pre_asr: List[Dict[str, Any]] = []
    t_upload = time.perf_counter()
    audio_bytes = await file.read()
    resolved_person_id = _effective_person_id(person_id, request, secret_key=secretKey)
    device_payload = {'role_id': role_id, 'persona_id': persona_id, 'deviceSn': deviceSn, 'device_sn': device_sn, 'digital_human_transport': digital_human_transport}
    selected_role_id, role_source = _chat_role_selection_for_request(resolved_person_id, request, device_payload, secret_key=secretKey)
    persona = _resolve_chat_persona(resolved_person_id, request, selected_role_id, secret_key=secretKey, persona_source=role_source)
    pre_asr.extend(timing_chunk('asr.upload_read', t_upload))
    ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
        audio_bytes,
        CHAT_AUDIO_ASR_EMOTION_PARALLEL,
        filename=file.filename,
        content_type=file.content_type,
        session_id=resolved_person_id,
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

    sid = resolved_person_id
    device_payload = {
        'deviceSn': deviceSn or request.headers.get('X-Device-Sn') or '',
        'device_sn': device_sn or deviceSn or request.headers.get('X-Device-Sn') or '',
        'digital_human_transport': digital_human_transport,
    }
    device_sn = _request_device_sn(request, device_payload)
    digital_human_transport = _device_transport_for_request(request, device_payload)
    switch_result = _resolve_spoken_role_switch(sid, text, persona, request=request, payload=device_payload, secret_key=secretKey)
    if switch_result.get('matched') and isinstance(switch_result.get('persona'), dict):
        persona = switch_result['persona']
    turn_context = _begin_turn_context(
        sid,
        client_turn_id=client_turn_id,
        device_sn=device_sn,
        digital_human_transport=digital_human_transport,
    )

    def gen() -> Iterator[str]:
        yield json.dumps(_external_stream_event(turn_context, frontend_state_event('transcribing', phase='asr.final', session_id=sid, message='ASR final 文本已生成')), ensure_ascii=False) + '\n'
        yield json.dumps(_external_stream_event(turn_context, {'type': 'transcript', 'user_text': text, 'is_final': True}), ensure_ascii=False) + '\n'
        if switch_result.get('matched') and isinstance(switch_result.get('event'), dict):
            yield json.dumps(_external_stream_event(turn_context, switch_result['event']), ensure_ascii=False) + '\n'
        for evt in chat_graph.iter_stream_events(
            sid,
            text,
            persona=persona,
            extra_node_timings_prefix=pre_asr,
            trace_source='audio_stream',
            emotion_preset=emotion_preset,
            turn_context=turn_context,
        ):
            if evt.get('type') == 'done':
                wall = (time.perf_counter() - t_pipeline) * 1000
                evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
            yield json.dumps(_external_stream_event(turn_context, evt), ensure_ascii=False) + '\n'

    return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')


def _utterance_aggregation_enabled() -> bool:
    return bool(globals().get('UTTERANCE_AGGREGATION_ENABLED', False) and globals().get('utterance_aggregator') is not None)


def _looks_like_utterance_risk(text: str) -> bool:
    raw = str(text or '')
    return any(word in raw for word in ('胸口很痛', '胸口痛', '胸口疼', '胸口闷', '喘不过气', '喘不上气', '呼吸困难', '救命', '摔倒', '跌倒', '站不起来', '失去意识'))


def _looks_like_utterance_cancel(text: str) -> bool:
    raw = str(text or '').strip(' ，。！？!?')
    return any(word == raw or word in raw for word in ('算了', '不用了', '取消', '先不说了', '不问了'))


def _normalize_utterance_decision(decision: Any, fallback_text: str) -> dict:
    data = dict(decision or {}) if isinstance(decision, dict) else {}
    status = str(data.get('status') or '').strip().lower()
    merged_text = str(data.get('merged_text') or fallback_text or '').strip()
    if status not in {'ready', 'wait', 'clarify'} or not merged_text:
        data = {
            **data,
            'status': 'ready',
            'merged_text': str(fallback_text or '').strip(),
            'confidence': 0.0,
            'reason': str(data.get('reason') or 'fail_open_invalid_decision'),
            'should_reply': True,
        }
    else:
        data['status'] = status
        data['merged_text'] = merged_text
        data['should_reply'] = bool(data.get('should_reply', status in {'ready', 'clarify'}))
    timings = data.get('node_timings')
    if not isinstance(timings, list):
        try:
            elapsed_ms = float(data.get('elapsed_ms') or 0.0)
        except Exception:
            elapsed_ms = 0.0
        data['node_timings'] = [{'node': 'utterance_aggregation.llm', 'elapsed_ms': elapsed_ms}]
    return data


def _chat_audio_speaker_gate_enabled() -> bool:
    value = globals().get('CHAT_AUDIO_SPEAKER_GATE_ENABLED', CHAT_AUDIO_SPEAKER_GATE_ENABLED)
    if isinstance(value, bool):
        return value
    return str(value or '').strip().lower() not in {'0', 'false', 'no', 'off'}


def _chat_audio_wake_word() -> str:
    return str(globals().get('DEVICE_AUDIO_WAKE_WORD') or os.getenv('DEVICE_AUDIO_WAKE_WORD') or '小伴小伴').strip() or '小伴小伴'


def _chat_audio_gate_for_session(session_id: str):
    try:
        from cognitive_module.device_audio.voice_gate import VoiceSessionGate
    except Exception:
        from device_audio.voice_gate import VoiceSessionGate  # type: ignore

    key = str(session_id or 'default')
    gate = _CHAT_AUDIO_VOICE_GATES.get(key)
    if gate is None:
        gate = VoiceSessionGate()
        _CHAT_AUDIO_VOICE_GATES[key] = gate
    return gate


def _chat_audio_speaker_verifier():
    global _CHAT_AUDIO_SPEAKER_VERIFIER
    if _CHAT_AUDIO_SPEAKER_VERIFIER is None:
        try:
            from cognitive_module.device_audio.speaker import SpeakerVerifier
        except Exception:
            from device_audio.speaker import SpeakerVerifier  # type: ignore

        _CHAT_AUDIO_SPEAKER_VERIFIER = SpeakerVerifier()
    return _CHAT_AUDIO_SPEAKER_VERIFIER


def _chat_audio_upload_to_pcm16(audio_bytes: bytes, *, filename: str | None = '', content_type: str | None = '') -> bytes:
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg_not_found')
    suffix = Path(str(filename or '')).suffix.lower()
    if not suffix:
        ctype = str(content_type or '').lower()
        suffix = '.webm' if 'webm' in ctype else ('.wav' if 'wav' in ctype else '.audio')
    with tempfile.TemporaryDirectory(prefix='chat_audio_gate_') as tmp:
        src = Path(tmp) / f'upload{suffix}'
        dst = Path(tmp) / 'converted.wav'
        src.write_bytes(audio_bytes or b'')
        proc = subprocess.run(
            [
                ffmpeg,
                '-y',
                '-hide_banner',
                '-loglevel',
                'error',
                '-i',
                str(src),
                '-ac',
                '1',
                '-ar',
                '16000',
                '-f',
                'wav',
                str(dst),
            ],
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0 or not dst.exists() or dst.stat().st_size <= 0:
            detail = (proc.stderr or b'').decode('utf-8', errors='ignore').strip()
            raise RuntimeError(detail[:300] or f'ffmpeg_returncode_{proc.returncode}')
        with wave.open(str(dst), 'rb') as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                raise RuntimeError('unsupported_converted_wav')
            return wav.readframes(wav.getnframes())


def _chat_audio_voice_features(audio_bytes: bytes, *, filename: str | None = '', content_type: str | None = ''):
    try:
        from cognitive_module.device_audio.features import pcm16_stats
        from cognitive_module.device_audio.voice_gate import VoiceFeatures
    except Exception:
        from device_audio.features import pcm16_stats  # type: ignore
        from device_audio.voice_gate import VoiceFeatures  # type: ignore

    pcm = _chat_audio_upload_to_pcm16(audio_bytes, filename=filename, content_type=content_type)
    stats = pcm16_stats(pcm, sample_rate=16000)
    embedding = _chat_audio_speaker_verifier().extract_embedding(pcm)
    return VoiceFeatures(
        duration_ms=stats.duration_ms,
        rms=stats.rms,
        snr_db=18.0,
        embedding=embedding,
        is_echo=False,
    )


def _chat_audio_target_state(audio_session_id: str) -> dict[str, Any]:
    key = str(audio_session_id or 'default')
    state = _CHAT_AUDIO_TARGET_STATES.get(key)
    if state is None:
        state = {
            'last_duration_ms': 0,
            'target_absent_ms': 0,
            'target_cutoff_ms': None,
            'target_seen': False,
            'speaker_score': None,
            'reason': 'inactive',
        }
        _CHAT_AUDIO_TARGET_STATES[key] = state
    return state


def _chat_audio_clear_target_state(audio_session_id: str) -> None:
    _CHAT_AUDIO_TARGET_STATES.pop(str(audio_session_id or 'default'), None)


def _chat_audio_track_target_speaker_partial(
    audio_session_id: str,
    gate_session_id: str,
    audio_bytes: bytes,
    *,
    filename: str | None = '',
    content_type: str | None = '',
    is_cumulative: bool = True,
) -> dict[str, Any]:
    payload = {
        'force_final': False,
        'target_speaker': {
            'state': 'inactive',
            'reason': 'speaker_gate_inactive',
            'target_absent_ms': 0,
            'target_cutoff_ms': None,
            'speaker_score': None,
        },
    }
    if not _chat_audio_speaker_gate_enabled() or CHAT_AUDIO_TARGET_SPEAKER_END_TIMEOUT_MS <= 0:
        return payload

    gate = _chat_audio_gate_for_session(gate_session_id)
    if getattr(gate, 'active_speaker', None) is None or str(getattr(getattr(gate, 'state', None), 'value', '')) != 'listening':
        return payload

    state = _chat_audio_target_state(audio_session_id)
    try:
        from cognitive_module.device_audio.features import pcm16_stats
        from cognitive_module.device_audio.speaker import cosine_similarity
    except Exception:
        from device_audio.features import pcm16_stats  # type: ignore
        from device_audio.speaker import cosine_similarity  # type: ignore

    try:
        pcm = _chat_audio_upload_to_pcm16(audio_bytes, filename=filename, content_type=content_type)
        stats = pcm16_stats(pcm, sample_rate=16000)
        window_bytes = round(16000 * CHAT_AUDIO_TARGET_SPEAKER_WINDOW_MS / 1000) * 2
        if not pcm or len(pcm) < max(2, window_bytes):
            state['reason'] = 'not_enough_audio'
            return {
                'force_final': False,
                'target_speaker': _chat_audio_target_payload(state, active=True),
            }
        window_pcm = pcm[-window_bytes:]
        embedding = _chat_audio_speaker_verifier().extract_embedding(window_pcm)
        speaker_score = cosine_similarity(gate.active_speaker, embedding)
    except Exception as exc:
        state['reason'] = f'target_speaker_unavailable:{type(exc).__name__}'
        return {
            'force_final': False,
            'target_speaker': _chat_audio_target_payload(state, active=True),
        }

    last_duration_ms = int(state.get('last_duration_ms') or 0)
    duration_ms = stats.duration_ms
    if is_cumulative:
        delta_ms = max(0, duration_ms - last_duration_ms)
    else:
        delta_ms = max(0, duration_ms)
    if delta_ms <= 0:
        delta_ms = min(CHAT_AUDIO_TARGET_SPEAKER_WINDOW_MS, max(duration_ms, 0))
    state['last_duration_ms'] = max(last_duration_ms, duration_ms)
    state['speaker_score'] = speaker_score

    if speaker_score >= gate.config.speaker_threshold:
        state['target_absent_ms'] = 0
        state['target_seen'] = True
        state['target_cutoff_ms'] = duration_ms
        state['reason'] = 'target_present'
        return {
            'force_final': False,
            'target_speaker': _chat_audio_target_payload(state, active=True),
        }

    state['target_absent_ms'] = int(state.get('target_absent_ms') or 0) + delta_ms
    force_final = state['target_absent_ms'] >= CHAT_AUDIO_TARGET_SPEAKER_END_TIMEOUT_MS
    state['reason'] = 'target_speaker_timeout' if force_final else 'target_absent'
    return {
        'force_final': force_final,
        'target_speaker': _chat_audio_target_payload(state, active=True),
    }


def _chat_audio_target_payload(state: dict[str, Any], *, active: bool) -> dict[str, Any]:
    return {
        'state': 'active' if active else 'inactive',
        'reason': str(state.get('reason') or ''),
        'target_absent_ms': int(state.get('target_absent_ms') or 0),
        'target_cutoff_ms': state.get('target_cutoff_ms'),
        'speaker_score': state.get('speaker_score'),
    }


def _chat_audio_apply_target_cutoff(
    audio_session_id: str,
    audio_bytes: bytes,
    *,
    filename: str | None = '',
    content_type: str | None = '',
) -> tuple[bytes, str | None, str | None, dict[str, Any]]:
    state = _CHAT_AUDIO_TARGET_STATES.get(str(audio_session_id or 'default'))
    if not state or not state.get('target_seen') or state.get('target_cutoff_ms') is None:
        return audio_bytes, filename, content_type, {'applied': False}
    try:
        cutoff_ms = int(state.get('target_cutoff_ms') or 0) + CHAT_AUDIO_TARGET_SPEAKER_TRAILING_PAD_MS
        cutoff_bytes = round(16000 * max(0, cutoff_ms) / 1000) * 2
        pcm = _chat_audio_upload_to_pcm16(audio_bytes, filename=filename, content_type=content_type)
        trimmed_pcm = pcm[: min(len(pcm), cutoff_bytes)]
        if not trimmed_pcm:
            return audio_bytes, filename, content_type, {'applied': False, 'reason': 'empty_trimmed_pcm'}
        return (
            _chat_audio_pcm16_to_wav_bytes(trimmed_pcm, sample_rate=16000),
            'target_speaker_cutoff.wav',
            'audio/wav',
            {
                'applied': True,
                'target_cutoff_ms': state.get('target_cutoff_ms'),
                'target_trailing_pad_ms': CHAT_AUDIO_TARGET_SPEAKER_TRAILING_PAD_MS,
            },
        )
    except Exception as exc:
        return audio_bytes, filename, content_type, {'applied': False, 'reason': f'cutoff_failed:{type(exc).__name__}'}


def _chat_audio_pcm16_to_wav_bytes(pcm: bytes, *, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return output.getvalue()


def _chat_audio_decision_event(event_type: str, decision: Any, *, text: str = '') -> dict:
    return {
        'type': event_type,
        'accepted': bool(getattr(decision, 'accepted', event_type == 'speaker_pass')),
        'reason': str(getattr(decision, 'reason', '') or ''),
        'state': str(getattr(getattr(decision, 'state', None), 'value', getattr(decision, 'state', '')) or ''),
        'send_to_asr': bool(getattr(decision, 'send_to_asr', False)),
        'allow_interrupt': bool(getattr(decision, 'allow_interrupt', False)),
        'speaker_score': getattr(decision, 'speaker_score', None),
        'semantic_addressed': bool(getattr(decision, 'semantic_addressed', False)),
        'user_text': text,
    }


def _chat_audio_speaker_gate_decide(
    session_id: str,
    audio_bytes: bytes,
    text: str,
    *,
    filename: str | None = '',
    content_type: str | None = '',
) -> dict:
    if not _chat_audio_speaker_gate_enabled():
        return {'action': 'pass', 'text': text, 'events': []}
    clean_text = str(text or '').strip()
    if not clean_text:
        return {'action': 'pass', 'text': text, 'events': []}

    try:
        from cognitive_module.device_audio.intent import contains_wake_word, is_exit_intent, strip_wake_word
        from cognitive_module.device_audio.voice_gate import VoiceSessionState
    except Exception:
        from device_audio.intent import contains_wake_word, is_exit_intent, strip_wake_word  # type: ignore
        from device_audio.voice_gate import VoiceSessionState  # type: ignore

    wake_word = _chat_audio_wake_word()
    try:
        features = _chat_audio_voice_features(audio_bytes, filename=filename, content_type=content_type)
    except Exception as exc:
        logger.warning('audio_chunk speaker_gate unavailable session=%s reason=%s', session_id, str(exc)[:200])
        if contains_wake_word(clean_text, wake_word) and not strip_wake_word(clean_text, wake_word):
            return {
                'action': 'fixed_reply',
                'text': '',
                'reply_text': '我在',
                'events': [
                    {
                        'type': 'speaker_pass',
                        'accepted': True,
                        'reason': 'speaker_gate_unavailable_wake_word_only',
                        'state': '',
                        'send_to_asr': False,
                        'allow_interrupt': False,
                        'speaker_score': None,
                        'semantic_addressed': True,
                        'user_text': clean_text,
                    }
                ],
                'fail_open_reason': str(exc),
            }
        return {'action': 'pass', 'text': text, 'events': [], 'fail_open_reason': str(exc)}

    gate = _chat_audio_gate_for_session(session_id)
    now_ms = int(time.time() * 1000)
    timeout_decision = gate.check_timeouts(now_ms)
    events: list[dict[str, Any]] = []
    if str(getattr(timeout_decision, 'reason', '')).endswith('timeout'):
        events.append(_chat_audio_decision_event('session_timeout', timeout_decision, text=clean_text))

    if is_exit_intent(clean_text):
        gate.reset()
        return {
            'action': 'reject',
            'text': clean_text,
            'events': [
                *events,
                {
                    'type': 'session_timeout',
                    'accepted': False,
                    'reason': 'user_exit',
                    'state': gate.state.value,
                    'user_text': clean_text,
                },
            ],
        }

    if gate.state == VoiceSessionState.STANDBY or gate.active_speaker is None:
        if not contains_wake_word(clean_text, wake_word):
            return {
                'action': 'reject',
                'text': clean_text,
                'events': [
                    *events,
                    {
                        'type': 'speaker_reject',
                        'accepted': False,
                        'reason': 'wake_not_detected',
                        'state': gate.state.value,
                        'send_to_asr': False,
                        'allow_interrupt': False,
                        'speaker_score': None,
                        'semantic_addressed': False,
                        'user_text': clean_text,
                    },
                ],
            }
        decision = gate.on_wake(features, now_ms=now_ms)
        event_type = 'speaker_pass' if decision.accepted else 'speaker_reject'
        command_text = strip_wake_word(clean_text, wake_word)
        action = 'pass' if command_text else 'fixed_reply'
        return {
            'action': action,
            'text': command_text,
            'reply_text': '我在',
            'events': [
                *events,
                _chat_audio_decision_event(event_type, decision, text=command_text or clean_text),
            ],
        }

    decision = gate.handle_segment(
        features,
        clean_text,
        now_ms=now_ms,
        tts_playing=False,
        speaker_gate_enabled=True,
    )
    event_type = 'speaker_pass' if decision.accepted else 'speaker_reject'
    if not decision.accepted:
        return {
            'action': 'reject',
            'text': clean_text,
            'events': [*events, _chat_audio_decision_event(event_type, decision, text=clean_text)],
        }
    return {
        'action': 'pass',
        'text': clean_text,
        'events': [*events, _chat_audio_decision_event(event_type, decision, text=clean_text)],
    }


def _recent_turns_for_utterance(session_id: str) -> list[dict]:
    try:
        ctx = chat_graph._working_context_snapshot(session_id) if hasattr(chat_graph, '_working_context_snapshot') else {}
    except Exception:
        ctx = {}
    turns = ctx.get('recent_turns') if isinstance(ctx, dict) else []
    if not isinstance(turns, list):
        return []
    return [dict(item) for item in turns if isinstance(item, dict)]


def _utterance_pending_event(session_id: str, text: str, decision: dict, chunk_id: int, pre_asr: list[dict]) -> dict:
    node_timings = list(pre_asr or [])
    return _external_person_payload({
        'type': 'utterance_pending',
        'session_id': session_id,
        'buffer_text': str(decision.get('merged_text') or text or ''),
        'user_text': str(decision.get('merged_text') or text or ''),
        'is_final': False,
        'chunk_id': chunk_id,
        'reason': str(decision.get('reason') or ''),
        'confidence': decision.get('confidence', 0.0),
        'expires_in_ms': int(globals().get('UTTERANCE_AGGREGATION_PENDING_EXPIRES_MS') or 3000),
        'utterance_aggregation': {k: v for k, v in decision.items() if k != 'node_timings'},
        'node_timings': node_timings,
    })


@router.post('/api/chat/audio/chunk')
async def chat_audio_chunk(
    request: Request,
    file: UploadFile = File(...),
    person_id: str = Form(''),
    chunk_id: int = Form(0),
    is_final: bool = Form(False),
    role_id: str = Form(''),
    persona_id: str = Form(''),
    deviceSn: str = Form(''),
    device_sn: str = Form(''),
    client_turn_id: str = Form(''),
    input_stream_id: str = Form(''),
    digital_human_transport: str = Form(''),
    secretKey: str = Form(''),
    is_cumulative: bool = Form(True),
):
    """VAD流式支持：接收前端VAD分片的音频chunk，进行ASR并累积transcript。
    - chunk_id: 分片序号，用于调试
    - is_final: 是否为最后一个chunk（句子结束），触发完整对话流
    返回 NDJSON，支持实时transcript更新。目标单次ASR <800ms。
    """
    t_start = time.perf_counter()
    sid = _effective_person_id(person_id, request, secret_key=secretKey)
    device_payload = {
        'role_id': role_id,
        'persona_id': persona_id,
        'deviceSn': deviceSn or request.headers.get('X-Device-Sn') or '',
        'device_sn': device_sn or deviceSn or request.headers.get('X-Device-Sn') or '',
        'digital_human_transport': digital_human_transport,
    }
    selected_role_id, role_source = _chat_role_selection_for_request(sid, request, device_payload, secret_key=secretKey)
    persona = _resolve_chat_persona(sid, request, selected_role_id, secret_key=secretKey, persona_source=role_source)
    device_sn = _request_device_sn(request, device_payload)
    digital_human_transport = _device_transport_for_request(request, device_payload)
    turn_context = _begin_turn_context(
        sid,
        client_turn_id=client_turn_id,
        input_stream_id=input_stream_id,
        device_sn=device_sn,
        digital_human_transport=digital_human_transport,
    ) if is_final else {
        'session_id': sid,
        'client_turn_id': _coerce_optional_int(client_turn_id),
        'input_stream_id': str(input_stream_id or '').strip(),
        'device_sn': device_sn,
        'digital_human_transport': digital_human_transport,
    }
    audio_session_id = sid if not str(input_stream_id or '').strip() else f'{sid}::{str(input_stream_id or "").strip()}'
    pre_asr: List[Dict[str, Any]] = []
    logger.info('audio_chunk session=%s audio_session=%s chunk=%s final=%s', sid, audio_session_id, chunk_id, is_final)

    try:
        t_upload = time.perf_counter()
        audio_bytes = await file.read()
        pre_asr.extend(timing_chunk('asr.upload_read', t_upload))

        if not is_final:
            target_progress = _chat_audio_track_target_speaker_partial(
                audio_session_id,
                sid,
                audio_bytes,
                filename=file.filename,
                content_type=file.content_type,
                is_cumulative=is_cumulative,
            )
            # 非 final VAD 片段只用于前端录音状态反馈；Qwen3-ASR 只跑 final，
            # 避免 partial 反复识别造成高延迟和重复转写污染。
            return {
                **_external_stream_event(turn_context, {
                    'type': 'partial_transcript',
                    'user_text': '',
                    'chunk_id': chunk_id,
                    'is_final': False,
                    'no_speech': False,
                    'asr_skipped': True,
                    'force_final': bool(target_progress.get('force_final')),
                    'target_speaker': target_progress.get('target_speaker') or {},
                    'asr_ms': round((time.perf_counter() - t_start) * 1000, 2),
                    'node_timings': pre_asr + [{'node': 'asr.partial_skipped', 'elapsed_ms': 0.0}],
                })
            }

        asr_audio_bytes, asr_filename, asr_content_type, target_cutoff = _chat_audio_apply_target_cutoff(
            audio_session_id,
            audio_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )
        # final chunk 才调用 Qwen3-ASR，并触发完整对话链路。
        ok_asr, raw_text, err_detail, emotion_preset, asr_emo_chunks = run_asr_and_emotion_for_audio(
            asr_audio_bytes,
            CHAT_AUDIO_ASR_EMOTION_PARALLEL,
            filename=asr_filename,
            content_type=asr_content_type,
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
        full_text = merge_incremental_transcript(audio_session_id, raw_text, is_final=is_final)

        if is_final:
            clear_audio_session(audio_session_id)  # 清理本次录音流状态
            _chat_audio_clear_target_state(audio_session_id)
            if no_speech and not full_text.strip():
                def gen_no_speech() -> Iterator[str]:
                    yield json.dumps(_external_stream_event(turn_context, frontend_state_event('error', phase='asr.final', session_id=sid, message='未检测到有效语音', error_code='ASR_NO_SPEECH')), ensure_ascii=False) + '\n'
                    yield json.dumps(_external_stream_event(turn_context, {
                        'type': 'transcript',
                        'user_text': '未检测到有效语音，请重试',
                        'is_final': True,
                        'chunk_id': chunk_id,
                        'no_speech': True,
                    }), ensure_ascii=False) + '\n'

                return StreamingResponse(gen_no_speech(), media_type='application/x-ndjson; charset=utf-8')

            speaker_gate = _chat_audio_speaker_gate_decide(
                sid,
                asr_audio_bytes,
                full_text,
                filename=asr_filename,
                content_type=asr_content_type,
            )
            speaker_gate_events = list(speaker_gate.get('events') or [])
            full_text = str(speaker_gate.get('text') if speaker_gate.get('text') is not None else full_text).strip()
            if speaker_gate.get('action') == 'reject':
                def gen_speaker_reject() -> Iterator[str]:
                    for event in speaker_gate_events:
                        yield json.dumps(_external_stream_event(turn_context, event), ensure_ascii=False) + '\n'

                return StreamingResponse(gen_speaker_reject(), media_type='application/x-ndjson; charset=utf-8')

            if speaker_gate.get('action') == 'fixed_reply':
                reply_text = str(speaker_gate.get('reply_text') or '我在')

                def gen_fixed_reply() -> Iterator[str]:
                    for event in speaker_gate_events:
                        yield json.dumps(_external_stream_event(turn_context, event), ensure_ascii=False) + '\n'
                    yield json.dumps(_external_stream_event(turn_context, {
                        'type': 'wake_ack',
                        'text': reply_text,
                        'reason': 'wake_word_only',
                    }), ensure_ascii=False) + '\n'
                    if hasattr(chat_graph, 'iter_fixed_reply_events'):
                        for evt in chat_graph.iter_fixed_reply_events(
                            sid,
                            reply_text,
                            persona=persona,
                            trace_source='audio_chunk_wake_ack',
                            turn_context=turn_context,
                        ):
                            yield json.dumps(_external_stream_event(turn_context, evt), ensure_ascii=False) + '\n'
                    else:
                        yield json.dumps(_external_stream_event(turn_context, {'type': 'token', 'text': reply_text}), ensure_ascii=False) + '\n'
                        yield json.dumps(_external_stream_event(turn_context, {'type': 'done', 'person_id': sid, 'user_text': '', 'response': reply_text}), ensure_ascii=False) + '\n'

                return StreamingResponse(gen_fixed_reply(), media_type='application/x-ndjson; charset=utf-8')

            utterance_decision: dict = {}
            if _utterance_aggregation_enabled() and full_text.strip():
                if _looks_like_utterance_cancel(full_text):
                    utterance_aggregator.clear(sid)
                elif _looks_like_utterance_risk(full_text):
                    pass
                else:
                    try:
                        utterance_decision = _normalize_utterance_decision(
                            utterance_aggregator.decide(
                                sid,
                                full_text,
                                working_context=chat_graph._working_context_snapshot(sid) if hasattr(chat_graph, '_working_context_snapshot') else {},
                                recent_turns=_recent_turns_for_utterance(sid),
                            ),
                            full_text,
                        )
                    except Exception as exc:
                        logger.warning('utterance aggregation failed session=%s err=%s', sid, exc)
                        utterance_decision = _normalize_utterance_decision(
                            {
                                'status': 'ready',
                                'merged_text': full_text,
                                'reason': f'fail_open_exception:{exc}',
                                'should_reply': True,
                                'source': 'fail_open',
                                'node_timings': [
                                    {
                                        'node': 'utterance_aggregation.llm',
                                        'elapsed_ms': 0.0,
                                        'status': 'fail_open',
                                        'reason': f'exception:{type(exc).__name__}',
                                    }
                                ],
                            },
                            full_text,
                        )
                    pre_asr.extend(list(utterance_decision.get('node_timings') or []))
                    if utterance_decision.get('status') == 'wait' and not utterance_decision.get('should_reply'):
                        def gen_pending() -> Iterator[str]:
                            for event in speaker_gate_events:
                                yield json.dumps(_external_stream_event(turn_context, event), ensure_ascii=False) + '\n'
                            yield json.dumps(_external_stream_event(turn_context, _utterance_pending_event(sid, full_text, utterance_decision, chunk_id, pre_asr)), ensure_ascii=False) + '\n'

                        return StreamingResponse(gen_pending(), media_type='application/x-ndjson; charset=utf-8')
                    full_text = str(utterance_decision.get('merged_text') or full_text).strip() or full_text

            switch_result = _resolve_spoken_role_switch(sid, full_text, persona, request=request, payload=device_payload, secret_key=secretKey)
            if switch_result.get('matched') and isinstance(switch_result.get('persona'), dict):
                persona = switch_result['persona']

            def gen() -> Iterator[str]:
                for event in speaker_gate_events:
                    yield json.dumps(_external_stream_event(turn_context, event), ensure_ascii=False) + '\n'
                yield json.dumps(_external_stream_event(turn_context, frontend_state_event('transcribing', phase='asr.final', session_id=sid, message='ASR final 文本已生成')), ensure_ascii=False) + '\n'
                yield json.dumps(_external_stream_event(turn_context, {
                    'type': 'transcript',
                    'user_text': full_text,
                    'is_final': True,
                    'chunk_id': chunk_id,
                    'target_speaker_cutoff': target_cutoff,
                }), ensure_ascii=False) + '\n'
                if switch_result.get('matched') and isinstance(switch_result.get('event'), dict):
                    yield json.dumps(_external_stream_event(turn_context, switch_result['event']), ensure_ascii=False) + '\n'

                for evt in chat_graph.iter_stream_events(
                    sid,
                    full_text,
                    persona=persona,
                    extra_node_timings_prefix=pre_asr,
                    trace_source='audio_chunk_final',
                    emotion_preset=emotion_preset,
                    turn_context=turn_context,
                ):
                    if evt.get('type') == 'done':
                        wall = (time.perf_counter() - t_start) * 1000
                        evt = {**evt, 'pipeline_wall_ms': round(wall, 2)}
                    yield json.dumps(_external_stream_event(turn_context, evt), ensure_ascii=False) + '\n'
            return StreamingResponse(gen(), media_type='application/x-ndjson; charset=utf-8')

    except Exception as e:
        logger.exception('audio_chunk failed session=%s chunk=%s: %s', sid, chunk_id, e)
        clear_audio_session(audio_session_id)
        _chat_audio_clear_target_state(audio_session_id)
        return _external_stream_event(turn_context, {
            'type': 'error',
            'error': str(e),
            'user_text': '语音识别异常，请重试'
        })


LEGACY_MAIN_ROUTE_EXPORTS = (
    'index', 'health', 'frontend_contract', 'api_memory_health',
    'api_memory_users', 'api_memory_list', 'api_reminders_list', 'api_reminders_poll',
    'api_memory_search', 'api_memory_clear', 'api_memory_cleanup',
    'api_memory_delete', 'api_memory_write_test', 'ops_search_log',
    'ops_memory_retrieval_log', 'ops_final_prompt_log', 'ops_status', '_node_payload_to_state',
    '_node_response', 'graph_nodes', 'graph_diagnose', 'clear_person',
    'run_graph_node', 'ingest_units_sensor_data', 'api_notifications_test',
    'synthesize_tts_audio', 'upload_tts_voice_reference', 'reset_tts_voice', 'tts_voice_status',
    'upload_digital_human_face', 'reset_digital_human_face',
    'digital_human_face_status', 'digital_human_face_file', 'chat_text',
    'chat_text_stream', 'chat_audio', 'chat_audio_stream', 'chat_audio_chunk',
    'list_personas', 'create_persona', 'get_persona', 'update_persona',
    'delete_persona', 'activate_persona', 'bind_persona_voice', 'clear_persona_voice',
    'bind_persona_avatar', 'clear_persona_avatar',
    'upload_persona_voice_asset', 'upload_persona_avatar_asset',
    'get_persona_voice_asset_status', 'get_persona_avatar_asset_status',
    'list_persona_assets', 'persona_avatar_preview',
)


def install_routes(app: Any, runtime: Any) -> None:
    """Attach all cognitive API routes to an initialized FastAPI app."""
    for key, value in runtime.__dict__.items():
        if not key.startswith('__'):
            globals()[key] = value
    app.include_router(router)
    try:
        from cognitive_module.config import (
            DEVICE_AUDIO_FRAME_MS,
            DEVICE_AUDIO_KWS_MODEL_DIR,
            DEVICE_AUDIO_SAMPLE_RATE,
            DEVICE_AUDIO_WAKE_WORD,
        )
        from cognitive_module.device_audio.routes import DeviceAudioRuntime, install_device_audio_routes
    except Exception:
        from config import (  # type: ignore
            DEVICE_AUDIO_FRAME_MS,
            DEVICE_AUDIO_KWS_MODEL_DIR,
            DEVICE_AUDIO_SAMPLE_RATE,
            DEVICE_AUDIO_WAKE_WORD,
        )
        from device_audio.routes import DeviceAudioRuntime, install_device_audio_routes  # type: ignore

    def _device_kws_model_dir() -> Path:
        return Path(str(DEVICE_AUDIO_KWS_MODEL_DIR or '').strip())

    install_device_audio_routes(
        app,
        DeviceAudioRuntime(
            chat_graph=chat_graph,
            resolve_person_id=_effective_person_id,
            resolve_ws_person_id=_resolve_device_audio_ws_person_id,
            resolve_ws_persona=_resolve_device_audio_ws_persona,
            resolve_role_switch=_resolve_device_audio_role_switch,
            begin_turn_context=_begin_turn_context,
            external_stream_event=_external_stream_event,
            wake_word=str(DEVICE_AUDIO_WAKE_WORD or '小伴小伴'),
            sample_rate=int(DEVICE_AUDIO_SAMPLE_RATE or 16000),
            frame_ms=int(DEVICE_AUDIO_FRAME_MS or 20),
            kws_model_dir=_device_kws_model_dir,
        ),
    )
    for name in LEGACY_MAIN_ROUTE_EXPORTS:
        if name in globals():
            setattr(runtime, name, globals()[name])
