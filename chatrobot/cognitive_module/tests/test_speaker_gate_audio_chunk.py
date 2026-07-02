import asyncio
import json
import time
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cognitive_module.api import routes


class FakeUpload:
    filename = 'chunk.wav'
    content_type = 'audio/wav'

    async def read(self):
        return b'fake-audio'


class FakeRequest:
    headers = {}
    query_params = {}


class FakeLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def exception(self, *args, **kwargs):
        pass


async def _collect_ndjson(response):
    items = []
    async for chunk in response.body_iterator:
        text = chunk.decode('utf-8') if isinstance(chunk, bytes) else chunk
        for line in text.splitlines():
            if line.strip():
                items.append(json.loads(line))
    return items


class SpeakerGateAudioChunkTest(unittest.TestCase):
    def test_speaker_gate_detects_and_strips_wake_word(self):
        found, command = routes._speaker_gate_wake_command('小伴小伴，帮我查一下天气')

        self.assertTrue(found)
        self.assertEqual(command, '帮我查一下天气')

    def test_audio_chunk_rejects_bound_non_target_before_asr(self):
        async def run_case():
            old_env = {
                'CHATROBOT_SPEAKER_GATE_ENABLED': routes.os.environ.get('CHATROBOT_SPEAKER_GATE_ENABLED'),
                'CHATROBOT_SPEAKER_GATE_THRESHOLD': routes.os.environ.get('CHATROBOT_SPEAKER_GATE_THRESHOLD'),
            }
            old_attrs = {}
            names = [
                'time', 'json', 'logger', '_effective_person_id', '_chat_role_id', '_resolve_chat_persona',
                '_begin_turn_context', '_external_stream_event', 'frontend_state_event', 'timing_chunk',
                '_speaker_gate_extract_embedding', 'run_asr_and_emotion_for_audio',
            ]
            for name in names:
                old_attrs[name] = getattr(routes, name, None)
            old_profiles = dict(routes._SPEAKER_GATE_PROFILES)
            try:
                routes.os.environ['CHATROBOT_SPEAKER_GATE_ENABLED'] = '1'
                routes.os.environ['CHATROBOT_SPEAKER_GATE_THRESHOLD'] = '0.5'
                routes._SPEAKER_GATE_PROFILES.clear()
                routes._SPEAKER_GATE_PROFILES[routes._speaker_gate_profile_key('person-1', 'device-1')] = {
                    'embedding': [1.0, 0.0],
                    'bound_at': 1.0,
                }

                routes.time = time
                routes.json = json
                routes.logger = FakeLogger()
                routes._effective_person_id = lambda person_id, request, secret_key='': 'person-1'
                routes._chat_role_id = lambda role_id, persona_id: ''
                routes._resolve_chat_persona = lambda sid, request, role_id, secret_key='': {}
                routes._begin_turn_context = lambda sid, client_turn_id='', input_stream_id='': {'session_id': sid}
                routes._external_stream_event = lambda turn_context, event: event
                routes.frontend_state_event = lambda state, **kwargs: {'type': 'frontend_state', 'state': state, **kwargs}
                routes.timing_chunk = lambda node, t0: [{'node': node, 'elapsed_ms': 0.0}]
                routes._speaker_gate_extract_embedding = lambda *args, **kwargs: (True, [0.0, 1.0], '', {})

                calls = {'asr': 0}

                def fake_asr(*args, **kwargs):
                    calls['asr'] += 1
                    return True, '不应该识别', '', 'neutral', []

                routes.run_asr_and_emotion_for_audio = fake_asr

                response = await routes.chat_audio_chunk(
                    FakeRequest(),
                    file=FakeUpload(),
                    person_id='person-1',
                    chunk_id=1,
                    is_final=True,
                    input_stream_id='stream-1',
                    deviceSn='device-1',
                )
                events = await _collect_ndjson(response)
                return calls, events
            finally:
                for key, value in old_env.items():
                    if value is None:
                        routes.os.environ.pop(key, None)
                    else:
                        routes.os.environ[key] = value
                routes._SPEAKER_GATE_PROFILES.clear()
                routes._SPEAKER_GATE_PROFILES.update(old_profiles)
                for name, value in old_attrs.items():
                    if value is None and hasattr(routes, name):
                        delattr(routes, name)
                    elif value is not None:
                        setattr(routes, name, value)

        calls, events = asyncio.run(run_case())

        self.assertEqual(calls['asr'], 0)
        self.assertTrue(any(event.get('type') == 'speaker_reject' for event in events))
        reject = next(event for event in events if event.get('type') == 'speaker_reject')
        self.assertEqual(reject['reason'], 'speaker_reject')
        self.assertEqual(reject['speaker_gate_decision'], 'reject')


if __name__ == '__main__':
    unittest.main()
