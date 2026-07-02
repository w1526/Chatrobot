"""Migrate legacy session-bound voice and face profiles into persona assets."""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any


logger = logging.getLogger('chat_api')


_COUNT_KEYS = (
    'migrated',
    'skipped_missing_file',
    'skipped_no_persona',
    'conflict_existing_binding',
    'failed',
)


def _empty_section() -> dict[str, Any]:
    data = {key: 0 for key in _COUNT_KEYS}
    data['items'] = []
    return data


def _load_legacy_json(path: Path) -> dict[str, Any]:
    try:
        if not path.exists():
            return {'profiles': {}, 'sessions': {}}
        data = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            return {'profiles': {}, 'sessions': {}}
        return {
            'profiles': dict(data.get('profiles') or {}),
            'sessions': dict(data.get('sessions') or {}),
        }
    except Exception as exc:
        logger.warning('legacy profile metadata load failed path=%s err=%s', path, exc)
        return {'profiles': {}, 'sessions': {}, '_load_error': str(exc)}


def _target_persona(persona_service: Any, user_id: str) -> dict[str, Any] | None:
    try:
        persona = persona_service.resolve_chat_persona(user_id, session_id=user_id)
    except Exception:
        return None
    if not persona or persona.get('is_builtin') or not str(persona.get('id') or '').strip():
        return None
    return dict(persona)


def _record(section: dict[str, Any], status: str, item: dict[str, Any]) -> None:
    section[status] = int(section.get(status) or 0) + 1
    section.setdefault('items', []).append({'status': status, **item})


def migrate_legacy_profiles(
    store: Any,
    persona_service: Any,
    persona_asset_service: Any,
    *,
    voice_profiles_path: str | Path,
    face_profiles_path: str | Path,
) -> dict[str, Any]:
    """Migrate active legacy session mappings without deleting legacy metadata."""
    report = {
        'ok': True,
        'voice': _empty_section(),
        'face': _empty_section(),
    }
    _migrate_voice_profiles(
        store,
        persona_service,
        persona_asset_service,
        Path(voice_profiles_path),
        report['voice'],
    )
    _migrate_face_profiles(
        store,
        persona_service,
        persona_asset_service,
        Path(face_profiles_path),
        report['face'],
    )
    report['ok'] = not bool(report['voice']['failed'] or report['face']['failed'])
    logger.info('legacy profile migration report=%s', json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


def _migrate_voice_profiles(
    store: Any,
    persona_service: Any,
    persona_asset_service: Any,
    path: Path,
    section: dict[str, Any],
) -> None:
    data = _load_legacy_json(path)
    if data.get('_load_error'):
        _record(section, 'failed', {'path': str(path), 'error': str(data.get('_load_error') or '')})
        return
    profiles = dict(data.get('profiles') or {})
    for session_id, voice_id in (data.get('sessions') or {}).items():
        sid = str(session_id or '').strip()
        vid = str(voice_id or '').strip()
        profile = dict(profiles.get(vid) or {})
        source_path = Path(str(profile.get('reference_audio_path') or ''))
        item = {'session_id': sid, 'legacy_voice_id': vid}
        if not source_path.exists():
            _record(section, 'skipped_missing_file', {**item, 'path': str(source_path)})
            continue
        if not store.get_user(sid):
            _record(section, 'skipped_no_persona', {**item, 'reason': 'user_not_found'})
            continue
        persona = _target_persona(persona_service, sid)
        if not persona:
            _record(section, 'skipped_no_persona', {**item, 'reason': 'persona_not_found'})
            continue
        conflict = bool(str(persona.get('voice_id') or '').strip())
        try:
            asset = persona_asset_service.create_ready_voice_asset_from_source(
                sid,
                str(persona.get('id') or ''),
                source_audio_path=source_path,
                source_filename=str(profile.get('filename') or source_path.name),
                source_content_type=str(profile.get('content_type') or ''),
                size_bytes=int(profile.get('size_bytes') or source_path.stat().st_size),
                voice_name=str(profile.get('voice_name') or profile.get('filename') or source_path.stem),
                voice_provider=str(profile.get('voice_provider') or 'qwen3_tts'),
                ref_text=str(profile.get('ref_text') or ''),
                legacy_voice_id=vid,
                migration_conflict=conflict,
                bind_to_persona=not conflict,
            )
        except Exception as exc:
            _record(section, 'failed', {**item, 'error': str(exc)})
            continue
        status = 'conflict_existing_binding' if conflict else 'migrated'
        _record(section, status, {**item, 'persona_id': str(persona.get('id') or ''), 'voice_id': str(asset.get('voice_id') or '')})


def _migrate_face_profiles(
    store: Any,
    persona_service: Any,
    persona_asset_service: Any,
    path: Path,
    section: dict[str, Any],
) -> None:
    data = _load_legacy_json(path)
    if data.get('_load_error'):
        _record(section, 'failed', {'path': str(path), 'error': str(data.get('_load_error') or '')})
        return
    profiles = dict(data.get('profiles') or {})
    for session_id, face_id in (data.get('sessions') or {}).items():
        sid = str(session_id or '').strip()
        fid = str(face_id or '').strip()
        profile = dict(profiles.get(fid) or {})
        source_path = Path(str(profile.get('reference_image_path') or ''))
        item = {'session_id': sid, 'legacy_face_id': fid}
        if not source_path.exists():
            _record(section, 'skipped_missing_file', {**item, 'path': str(source_path)})
            continue
        if not store.get_user(sid):
            _record(section, 'skipped_no_persona', {**item, 'reason': 'user_not_found'})
            continue
        persona = _target_persona(persona_service, sid)
        if not persona:
            _record(section, 'skipped_no_persona', {**item, 'reason': 'persona_not_found'})
            continue
        conflict = bool(str(persona.get('avatar_id') or '').strip())
        try:
            asset = persona_asset_service.create_ready_avatar_asset_from_source(
                sid,
                str(persona.get('id') or ''),
                source_image_path=source_path,
                source_filename=str(profile.get('filename') or source_path.name),
                source_content_type=str(profile.get('content_type') or ''),
                size_bytes=int(profile.get('size_bytes') or source_path.stat().st_size),
                avatar_name=str(profile.get('avatar_name') or profile.get('filename') or source_path.stem),
                avatar_provider=str(profile.get('avatar_provider') or 'flashhead'),
                preview_path=source_path,
                legacy_face_id=fid,
                migration_conflict=conflict,
                bind_to_persona=not conflict,
            )
        except Exception as exc:
            _record(section, 'failed', {**item, 'error': str(exc)})
            continue
        status = 'conflict_existing_binding' if conflict else 'migrated'
        _record(section, status, {**item, 'persona_id': str(persona.get('id') or ''), 'avatar_id': str(asset.get('avatar_id') or '')})


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description='Migrate legacy session voice/face profiles into persona assets.')
    parser.add_argument('--auth-db', default=os.getenv('AUTH_DB_PATH', '/app/data/auth.db'))
    parser.add_argument('--voice-profiles', default=str(Path(os.getenv('VOICE_CLONE_DIR', '/app/data/voice_clone')) / 'voice_profiles.json'))
    parser.add_argument('--face-profiles', default=str(Path(os.getenv('DIGITAL_HUMAN_FACE_DIR', '/app/digital_human_faces')) / 'face_profiles.json'))
    args = parser.parse_args(argv)

    try:
        from cognitive_module.auth.store import AuthStore
        from cognitive_module.services.persona_asset_service import PersonaAssetService
        from cognitive_module.services.persona_service import PersonaService
    except Exception:
        from auth.store import AuthStore
        from services.persona_asset_service import PersonaAssetService
        from services.persona_service import PersonaService

    store = AuthStore(args.auth_db)
    persona_service = PersonaService(store)
    persona_asset_service = PersonaAssetService(store, persona_service)
    report = migrate_legacy_profiles(
        store,
        persona_service,
        persona_asset_service,
        voice_profiles_path=args.voice_profiles,
        face_profiles_path=args.face_profiles,
    )
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return 0 if report.get('ok') else 1


if __name__ == '__main__':
    raise SystemExit(main())
