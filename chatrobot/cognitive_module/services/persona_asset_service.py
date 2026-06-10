"""Persona asset upload, task orchestration, and auto-binding."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    from cognitive_module.auth.store import AuthStore
except Exception:
    from auth.store import AuthStore
try:
    from cognitive_module.services.persona_service import PersonaService
except Exception:
    from services.persona_service import PersonaService
try:
    from cognitive_module.services.profile_store import validate_digital_human_face, validate_reference_audio
except Exception:
    from services.profile_store import validate_digital_human_face, validate_reference_audio


logger = logging.getLogger('chat_api')

_TASK_WORKERS = max(1, int(os.getenv('PERSONA_ASSET_TASK_WORKERS', '2')))
_VOICE_TASK_SLEEP_MS = max(0, int(os.getenv('PERSONA_VOICE_TASK_SLEEP_MS', '10')))
_AVATAR_TASK_SLEEP_MS = max(0, int(os.getenv('PERSONA_AVATAR_TASK_SLEEP_MS', '10')))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def _safe_name(prefix: str, filename: str) -> str:
    suffix = Path(filename or '').suffix.lower()
    return f'{prefix}_{uuid4().hex}{suffix}'


def _asset_root() -> Path:
    return Path(
        os.getenv('PERSONA_ASSET_ROOT')
        or (Path(__file__).resolve().parents[2] / 'runtime' / 'data' / 'users')
    )


def _persona_asset_dir(user_id: str, persona_id: str, kind: str, bucket: str) -> Path:
    path = _asset_root() / str(user_id) / 'personas' / str(persona_id) / str(kind) / str(bucket)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _decode_config(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        try:
            data = json.loads(value or '{}')
        except Exception:
            return {}
        return dict(data) if isinstance(data, dict) else {}
    return {}


class PersonaAssetService:
    def __init__(self, store: AuthStore, persona_service: PersonaService) -> None:
        self.store = store
        self.persona_service = persona_service
        self._executor = ThreadPoolExecutor(max_workers=_TASK_WORKERS, thread_name_prefix='persona-asset')
        self._task_lock = threading.RLock()
        self._running_voice_ids: set[str] = set()
        self._running_avatar_ids: set[str] = set()

    def create_voice_upload(
        self,
        user_id: str,
        persona_id: str,
        *,
        filename: str,
        content_type: str,
        file_bytes: bytes,
        voice_name: str = '',
        voice_provider: str = 'qwen3_tts',
        consent_confirmed: bool = False,
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        if not consent_confirmed:
            raise ValueError('consent_required')
        validate_reference_audio(filename, len(file_bytes))
        source_dir = _persona_asset_dir(owner_id, persona_id, 'voice', 'source')
        output_dir = _persona_asset_dir(owner_id, persona_id, 'voice', 'output')
        source_path = source_dir / _safe_name('source', filename)
        source_path.write_bytes(file_bytes)
        asset_name = str(voice_name or Path(filename or '').stem or '亲属音色').strip()
        asset = self.store.create_voice_asset(
            owner_id,
            persona_id,
            voice_name=asset_name,
            voice_provider=str(voice_provider or 'qwen3_tts').strip().lower() or 'qwen3_tts',
            source_audio_path=str(source_path),
            source_filename=filename or source_path.name,
            source_content_type=content_type or '',
            size_bytes=len(file_bytes),
            generated_voice_path=str(output_dir / f'{uuid4().hex}.json'),
            voice_config={},
            status='pending',
            error_message='',
            consent_confirmed=True,
        )
        logger.info(
            'persona voice upload ok user_id=%s persona_id=%s voice_id=%s provider=%s bytes=%s',
            owner_id,
            persona_id,
            str(asset.get('id') or ''),
            str(asset.get('voice_provider') or ''),
            len(file_bytes),
        )
        self._schedule_voice_task(owner_id, persona_id, str(asset.get('id') or ''))
        return self._sanitize_voice_asset(asset)

    def create_avatar_upload(
        self,
        user_id: str,
        persona_id: str,
        *,
        filename: str,
        content_type: str,
        file_bytes: bytes,
        avatar_name: str = '',
        avatar_provider: str = 'flashhead',
        consent_confirmed: bool = False,
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        if not consent_confirmed:
            raise ValueError('consent_required')
        ext = validate_digital_human_face(filename, content_type, file_bytes)
        source_dir = _persona_asset_dir(owner_id, persona_id, 'avatar', 'source')
        preview_dir = _persona_asset_dir(owner_id, persona_id, 'avatar', 'preview')
        output_dir = _persona_asset_dir(owner_id, persona_id, 'avatar', 'output')
        source_path = source_dir / _safe_name('source', filename)
        source_path.write_bytes(file_bytes)
        preview_name = f'preview_{uuid4().hex}{ext}'
        preview_path = preview_dir / preview_name
        preview_path.write_bytes(file_bytes)
        asset_name = str(avatar_name or Path(filename or '').stem or '亲属形象').strip()
        avatar_id = f'avatar_{uuid4().hex}'
        preview_url = self.avatar_preview_url(persona_id, avatar_id)
        asset = self.store.create_avatar_asset(
            owner_id,
            persona_id,
            avatar_name=asset_name,
            avatar_provider=str(avatar_provider or 'flashhead').strip().lower() or 'flashhead',
            source_image_path=str(source_path),
            source_filename=filename or source_path.name,
            source_content_type=content_type or '',
            size_bytes=len(file_bytes),
            generated_avatar_path=str(output_dir / f'{uuid4().hex}.json'),
            avatar_config={'preview_path': str(preview_path)},
            avatar_preview_url=preview_url,
            status='pending',
            error_message='',
            consent_confirmed=True,
        )
        if avatar_id != str(asset.get('id') or ''):
            asset = self.store.update_avatar_asset(
                owner_id,
                persona_id,
                str(asset.get('id') or ''),
                {'avatar_preview_url': self.avatar_preview_url(persona_id, str(asset.get('id') or ''))},
            ) or asset
        logger.info(
            'persona avatar upload ok user_id=%s persona_id=%s avatar_id=%s provider=%s bytes=%s',
            owner_id,
            persona_id,
            str(asset.get('id') or ''),
            str(asset.get('avatar_provider') or ''),
            len(file_bytes),
        )
        self._schedule_avatar_task(owner_id, persona_id, str(asset.get('id') or ''))
        return self._sanitize_avatar_asset(asset)

    def create_ready_voice_asset_from_upload(
        self,
        user_id: str,
        persona_id: str,
        *,
        filename: str,
        content_type: str,
        file_bytes: bytes,
        voice_name: str = '',
        voice_provider: str = 'qwen3_tts',
        ref_text: str = '',
        legacy_voice_id: str = '',
        migration_conflict: bool = False,
        bind_to_persona: bool = True,
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        validate_reference_audio(filename, len(file_bytes))
        source_dir = _persona_asset_dir(owner_id, persona_id, 'voice', 'source')
        source_path = source_dir / _safe_name('source', filename)
        source_path.write_bytes(file_bytes)
        return self.create_ready_voice_asset_from_source(
            owner_id,
            persona_id,
            source_audio_path=source_path,
            source_filename=filename or source_path.name,
            source_content_type=content_type or '',
            size_bytes=len(file_bytes),
            voice_name=voice_name or Path(filename or '').stem or '会话兼容音色',
            voice_provider=voice_provider,
            ref_text=ref_text,
            legacy_voice_id=legacy_voice_id,
            migration_conflict=migration_conflict,
            bind_to_persona=bind_to_persona,
            task_mode='legacy_api_compat_upload',
        )

    def create_ready_voice_asset_from_source(
        self,
        user_id: str,
        persona_id: str,
        *,
        source_audio_path: str | Path,
        source_filename: str = '',
        source_content_type: str = '',
        size_bytes: int = 0,
        voice_name: str = '',
        voice_provider: str = 'qwen3_tts',
        ref_text: str = '',
        legacy_voice_id: str = '',
        migration_conflict: bool = False,
        bind_to_persona: bool = True,
        task_mode: str = 'legacy_session_profile_migration',
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        source_path = Path(source_audio_path)
        if not source_path.exists():
            raise FileNotFoundError('source_audio_missing')
        generated_path = _persona_asset_dir(owner_id, persona_id, 'voice', 'output') / f'{uuid4().hex}.json'
        voice_config = {
            'source_audio_path': str(source_path),
            'source_filename': source_filename or source_path.name,
            'source_content_type': source_content_type or '',
            'ref_text': ref_text or '',
            'task_mode': task_mode,
            'generated_at': _utc_now_iso(),
        }
        if legacy_voice_id:
            voice_config['legacy_voice_id'] = str(legacy_voice_id)
        if migration_conflict:
            voice_config['migration_conflict'] = True
        generated_path.write_text(json.dumps(voice_config, ensure_ascii=False, indent=2), encoding='utf-8')
        asset = self.store.create_voice_asset(
            owner_id,
            persona_id,
            voice_name=str(voice_name or source_path.stem or '历史音色').strip(),
            voice_provider=str(voice_provider or 'qwen3_tts').strip().lower() or 'qwen3_tts',
            source_audio_path=str(source_path),
            source_filename=source_filename or source_path.name,
            source_content_type=source_content_type or '',
            size_bytes=int(size_bytes or source_path.stat().st_size),
            generated_voice_path=str(generated_path),
            voice_config=voice_config,
            status='ready',
            error_message='',
            consent_confirmed=True,
        )
        if bind_to_persona:
            self.persona_service.bind_persona_voice(
                owner_id,
                persona_id,
                {
                    'voice_id': str(asset.get('id') or ''),
                    'voice_name': str(asset.get('voice_name') or voice_name or source_path.stem),
                    'voice_provider': str(asset.get('voice_provider') or voice_provider or 'qwen3_tts'),
                    'voice_config': voice_config,
                },
            )
        return self._sanitize_voice_asset(asset)

    def create_ready_avatar_asset_from_upload(
        self,
        user_id: str,
        persona_id: str,
        *,
        filename: str,
        content_type: str,
        file_bytes: bytes,
        avatar_name: str = '',
        avatar_provider: str = 'flashhead',
        legacy_face_id: str = '',
        migration_conflict: bool = False,
        bind_to_persona: bool = True,
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        ext = validate_digital_human_face(filename, content_type, file_bytes)
        source_dir = _persona_asset_dir(owner_id, persona_id, 'avatar', 'source')
        preview_dir = _persona_asset_dir(owner_id, persona_id, 'avatar', 'preview')
        source_path = source_dir / _safe_name('source', filename)
        preview_path = preview_dir / f'preview_{uuid4().hex}{ext}'
        source_path.write_bytes(file_bytes)
        preview_path.write_bytes(file_bytes)
        return self.create_ready_avatar_asset_from_source(
            owner_id,
            persona_id,
            source_image_path=source_path,
            source_filename=filename or source_path.name,
            source_content_type=content_type or f'image/{ext.lstrip(".")}',
            size_bytes=len(file_bytes),
            avatar_name=avatar_name or Path(filename or '').stem or '会话兼容形象',
            avatar_provider=avatar_provider,
            preview_path=preview_path,
            legacy_face_id=legacy_face_id,
            migration_conflict=migration_conflict,
            bind_to_persona=bind_to_persona,
            task_mode='legacy_api_compat_upload',
        )

    def create_ready_avatar_asset_from_source(
        self,
        user_id: str,
        persona_id: str,
        *,
        source_image_path: str | Path,
        source_filename: str = '',
        source_content_type: str = '',
        size_bytes: int = 0,
        avatar_name: str = '',
        avatar_provider: str = 'flashhead',
        preview_path: str | Path | None = None,
        legacy_face_id: str = '',
        migration_conflict: bool = False,
        bind_to_persona: bool = True,
        task_mode: str = 'legacy_session_profile_migration',
    ) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        source_path = Path(source_image_path)
        if not source_path.exists():
            raise FileNotFoundError('source_image_missing')
        preview = Path(preview_path) if preview_path else source_path
        generated_path = _persona_asset_dir(owner_id, persona_id, 'avatar', 'output') / f'{uuid4().hex}.json'
        avatar_config = {
            'source_image_path': str(source_path),
            'source_filename': source_filename or source_path.name,
            'source_content_type': source_content_type or '',
            'preview_path': str(preview),
            'task_mode': task_mode,
            'generated_at': _utc_now_iso(),
        }
        if legacy_face_id:
            avatar_config['legacy_face_id'] = str(legacy_face_id)
        if migration_conflict:
            avatar_config['migration_conflict'] = True
        generated_path.write_text(json.dumps(avatar_config, ensure_ascii=False, indent=2), encoding='utf-8')
        asset = self.store.create_avatar_asset(
            owner_id,
            persona_id,
            avatar_name=str(avatar_name or source_path.stem or '历史形象').strip(),
            avatar_provider=str(avatar_provider or 'flashhead').strip().lower() or 'flashhead',
            source_image_path=str(source_path),
            source_filename=source_filename or source_path.name,
            source_content_type=source_content_type or '',
            size_bytes=int(size_bytes or source_path.stat().st_size),
            generated_avatar_path=str(generated_path),
            avatar_config=avatar_config,
            avatar_preview_url='',
            status='ready',
            error_message='',
            consent_confirmed=True,
        )
        preview_url = self.avatar_preview_url(persona_id, str(asset.get('id') or ''))
        updated = self.store.update_avatar_asset(
            owner_id,
            persona_id,
            str(asset.get('id') or ''),
            {'avatar_preview_url': preview_url},
        ) or asset
        if bind_to_persona:
            self.persona_service.bind_persona_avatar(
                owner_id,
                persona_id,
                {
                    'avatar_id': str(updated.get('id') or ''),
                    'avatar_name': str(updated.get('avatar_name') or avatar_name or source_path.stem),
                    'avatar_provider': str(updated.get('avatar_provider') or avatar_provider or 'flashhead'),
                    'avatar_config': avatar_config,
                    'avatar_preview_url': preview_url,
                },
            )
        return self._sanitize_avatar_asset(updated)

    def get_voice_asset_status(self, user_id: str, persona_id: str, voice_id: str) -> dict[str, Any] | None:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        asset = self.store.get_voice_asset(owner_id, persona_id, voice_id)
        return self._sanitize_voice_asset(asset) if asset else None

    def get_avatar_asset_status(self, user_id: str, persona_id: str, avatar_id: str) -> dict[str, Any] | None:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        asset = self.store.get_avatar_asset(owner_id, persona_id, avatar_id)
        return self._sanitize_avatar_asset(asset) if asset else None

    def list_assets(self, user_id: str, persona_id: str, limit: int = 200) -> dict[str, Any]:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        voices = [self._sanitize_voice_asset(item) for item in self.store.list_voice_assets(owner_id, persona_id, limit=limit)]
        avatars = [self._sanitize_avatar_asset(item) for item in self.store.list_avatar_assets(owner_id, persona_id, limit=limit)]
        return {'voices': voices, 'avatars': avatars}

    def avatar_preview_path(self, user_id: str, persona_id: str, avatar_id: str) -> Path | None:
        owner_id = self._require_owner_and_persona(user_id, persona_id)
        asset = self.store.get_avatar_asset(owner_id, persona_id, avatar_id)
        if not asset:
            return None
        config = _decode_config(asset.get('avatar_config'))
        preview_path = Path(str(config.get('preview_path') or '')) if config.get('preview_path') else None
        if preview_path and preview_path.exists():
            return preview_path
        source_path = Path(str(asset.get('source_image_path') or ''))
        return source_path if source_path.exists() else None

    @staticmethod
    def avatar_preview_url(persona_id: str, avatar_id: str) -> str:
        return f'/api/personas/{persona_id}/avatar/{avatar_id}/preview'

    def _schedule_voice_task(self, user_id: str, persona_id: str, voice_id: str) -> None:
        with self._task_lock:
            if voice_id in self._running_voice_ids:
                return
            self._running_voice_ids.add(voice_id)
        self._executor.submit(self._run_voice_task, user_id, persona_id, voice_id)

    def _schedule_avatar_task(self, user_id: str, persona_id: str, avatar_id: str) -> None:
        with self._task_lock:
            if avatar_id in self._running_avatar_ids:
                return
            self._running_avatar_ids.add(avatar_id)
        self._executor.submit(self._run_avatar_task, user_id, persona_id, avatar_id)

    def _run_voice_task(self, user_id: str, persona_id: str, voice_id: str) -> None:
        try:
            self.store.update_voice_asset(user_id, persona_id, voice_id, {'status': 'processing', 'error_message': ''})
            time.sleep(_VOICE_TASK_SLEEP_MS / 1000.0)
            asset = self.store.get_voice_asset(user_id, persona_id, voice_id)
            if not asset:
                raise ValueError('voice_asset_not_found')
            source_path = Path(str(asset.get('source_audio_path') or ''))
            if not source_path.exists():
                raise FileNotFoundError('source_audio_missing')
            generated_path = Path(str(asset.get('generated_voice_path') or ''))
            generated_path.parent.mkdir(parents=True, exist_ok=True)
            voice_config = {
                'source_audio_path': str(source_path),
                'source_filename': str(asset.get('source_filename') or source_path.name),
                'source_content_type': str(asset.get('source_content_type') or ''),
                'ref_text': '',
                'task_mode': 'mock_reference_audio_binding',
                'generated_at': _utc_now_iso(),
            }
            generated_path.write_text(json.dumps(voice_config, ensure_ascii=False, indent=2), encoding='utf-8')
            updated = self.store.update_voice_asset(
                user_id,
                persona_id,
                voice_id,
                {
                    'status': 'ready',
                    'error_message': '',
                    'generated_voice_path': str(generated_path),
                    'voice_config': voice_config,
                },
            )
            self.persona_service.bind_persona_voice(
                user_id,
                persona_id,
                {
                    'voice_id': voice_id,
                    'voice_name': str((updated or {}).get('voice_name') or voice_id),
                    'voice_provider': str((updated or {}).get('voice_provider') or 'qwen3_tts'),
                    'voice_config': voice_config,
                },
            )
            logger.info('persona voice task ready user_id=%s persona_id=%s voice_id=%s auto_bound=true', user_id, persona_id, voice_id)
        except Exception as exc:
            logger.warning('persona voice task failed user_id=%s persona_id=%s voice_id=%s err=%s', user_id, persona_id, voice_id, exc)
            self.store.update_voice_asset(
                user_id,
                persona_id,
                voice_id,
                {'status': 'failed', 'error_message': str(exc)},
            )
        finally:
            with self._task_lock:
                self._running_voice_ids.discard(voice_id)

    def _run_avatar_task(self, user_id: str, persona_id: str, avatar_id: str) -> None:
        try:
            self.store.update_avatar_asset(user_id, persona_id, avatar_id, {'status': 'processing', 'error_message': ''})
            time.sleep(_AVATAR_TASK_SLEEP_MS / 1000.0)
            asset = self.store.get_avatar_asset(user_id, persona_id, avatar_id)
            if not asset:
                raise ValueError('avatar_asset_not_found')
            source_path = Path(str(asset.get('source_image_path') or ''))
            if not source_path.exists():
                raise FileNotFoundError('source_image_missing')
            generated_path = Path(str(asset.get('generated_avatar_path') or ''))
            generated_path.parent.mkdir(parents=True, exist_ok=True)
            existing_config = _decode_config(asset.get('avatar_config'))
            avatar_config = {
                'source_image_path': str(source_path),
                'source_filename': str(asset.get('source_filename') or source_path.name),
                'source_content_type': str(asset.get('source_content_type') or ''),
                'preview_path': str(existing_config.get('preview_path') or source_path),
                'task_mode': 'mock_source_image_binding',
                'generated_at': _utc_now_iso(),
            }
            generated_path.write_text(json.dumps(avatar_config, ensure_ascii=False, indent=2), encoding='utf-8')
            preview_url = self.avatar_preview_url(persona_id, avatar_id)
            updated = self.store.update_avatar_asset(
                user_id,
                persona_id,
                avatar_id,
                {
                    'status': 'ready',
                    'error_message': '',
                    'generated_avatar_path': str(generated_path),
                    'avatar_config': avatar_config,
                    'avatar_preview_url': preview_url,
                },
            )
            self.persona_service.bind_persona_avatar(
                user_id,
                persona_id,
                {
                    'avatar_id': avatar_id,
                    'avatar_name': str((updated or {}).get('avatar_name') or avatar_id),
                    'avatar_provider': str((updated or {}).get('avatar_provider') or 'flashhead'),
                    'avatar_config': avatar_config,
                    'avatar_preview_url': preview_url,
                },
            )
            logger.info('persona avatar task ready user_id=%s persona_id=%s avatar_id=%s auto_bound=true', user_id, persona_id, avatar_id)
        except Exception as exc:
            logger.warning('persona avatar task failed user_id=%s persona_id=%s avatar_id=%s err=%s', user_id, persona_id, avatar_id, exc)
            self.store.update_avatar_asset(
                user_id,
                persona_id,
                avatar_id,
                {'status': 'failed', 'error_message': str(exc)},
            )
        finally:
            with self._task_lock:
                self._running_avatar_ids.discard(avatar_id)

    def _sanitize_voice_asset(self, asset: dict[str, Any] | None) -> dict[str, Any]:
        if not asset:
            return {}
        persona = self.persona_service.get_persona(str(asset.get('user_id') or ''), str(asset.get('persona_id') or '')) or {}
        config = _decode_config(asset.get('voice_config'))
        return {
            'id': str(asset.get('id') or ''),
            'voice_id': str(asset.get('id') or ''),
            'user_id': str(asset.get('user_id') or ''),
            'persona_id': str(asset.get('persona_id') or ''),
            'voice_name': str(asset.get('voice_name') or ''),
            'voice_provider': str(asset.get('voice_provider') or 'default'),
            'source_audio_path': str(asset.get('source_audio_path') or ''),
            'generated_voice_path': str(asset.get('generated_voice_path') or ''),
            'voice_config': config,
            'status': str(asset.get('status') or 'pending'),
            'error_message': str(asset.get('error_message') or ''),
            'consent_confirmed': bool(asset.get('consent_confirmed')),
            'created_at': str(asset.get('created_at') or ''),
            'updated_at': str(asset.get('updated_at') or ''),
            'bound_to_persona': str(persona.get('voice_id') or '') == str(asset.get('id') or ''),
        }

    def _sanitize_avatar_asset(self, asset: dict[str, Any] | None) -> dict[str, Any]:
        if not asset:
            return {}
        persona = self.persona_service.get_persona(str(asset.get('user_id') or ''), str(asset.get('persona_id') or '')) or {}
        config = _decode_config(asset.get('avatar_config'))
        preview_url = str(asset.get('avatar_preview_url') or '') or self.avatar_preview_url(str(asset.get('persona_id') or ''), str(asset.get('id') or ''))
        return {
            'id': str(asset.get('id') or ''),
            'avatar_id': str(asset.get('id') or ''),
            'user_id': str(asset.get('user_id') or ''),
            'persona_id': str(asset.get('persona_id') or ''),
            'avatar_name': str(asset.get('avatar_name') or ''),
            'avatar_provider': str(asset.get('avatar_provider') or 'default'),
            'source_image_path': str(asset.get('source_image_path') or ''),
            'generated_avatar_path': str(asset.get('generated_avatar_path') or ''),
            'avatar_config': config,
            'avatar_preview_url': preview_url,
            'status': str(asset.get('status') or 'pending'),
            'error_message': str(asset.get('error_message') or ''),
            'consent_confirmed': bool(asset.get('consent_confirmed')),
            'created_at': str(asset.get('created_at') or ''),
            'updated_at': str(asset.get('updated_at') or ''),
            'bound_to_persona': str(persona.get('avatar_id') or '') == str(asset.get('id') or ''),
        }

    def _require_owner_and_persona(self, user_id: str, persona_id: str) -> str:
        owner_id = str(user_id or '').strip()
        pid = str(persona_id or '').strip()
        if not owner_id:
            raise ValueError('user_id_required')
        if not pid:
            raise ValueError('persona_id_required')
        if not self.store.get_persona(owner_id, pid):
            raise ValueError('persona_not_found')
        return owner_id
