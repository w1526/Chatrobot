import base64
import asyncio
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class TTSPCMEndpointTest(unittest.TestCase):
    def setUp(self):
        self.orig_synthesize = main._dashscope_synthesize_audio
        self.orig_create_voice = main._dashscope_create_voice
        self.orig_to_thread = main.asyncio.to_thread
        self.orig_cache = dict(main.VOICE_PROFILE_CACHE)
        self.orig_cache_order = list(main.VOICE_PROFILE_CACHE_ORDER)

        self.fake_wav = main.QWEN_TTS_OUTPUT_DIR / 'fake.wav'
        self.fake_wav.parent.mkdir(parents=True, exist_ok=True)
        self.fake_wav.write_bytes(b'RIFF0000WAVE')

        def fake_synthesize_audio(*, text, voice, model, prefix, language_type=None, instructions='', include_pcm=False):
            payload = {
                'ok': True,
                'status': 'success',
                'audio_url': '/audio/fake.wav',
                'sample_rate': 24000,
                'model': model,
                'path': str(self.fake_wav),
            }
            if include_pcm:
                pcm = b'\x00\x00\x10\x00\xf0\xff\x00\x00'
                payload.update(
                    {
                        'channels': 1,
                        'format': 'pcm_s16le',
                        'pcm_b64': base64.b64encode(pcm).decode('ascii'),
                        'pcm_bytes': len(pcm),
                        'pcm_samples': len(pcm) // 2,
                    }
                )
            return payload

        main._dashscope_synthesize_audio = fake_synthesize_audio
        self.created_voice_calls = []

        def fake_create_voice(audio_path, preferred_name, target_model=None):
            self.created_voice_calls.append({
                'audio_path': str(audio_path),
                'preferred_name': preferred_name,
                'target_model': target_model or main.DASHSCOPE_TTS_CLONE_MODEL,
            })
            return {
                'voice': 'voice-unit-test',
                'target_model': target_model or main.DASHSCOPE_TTS_CLONE_MODEL,
                'request_id': 'req-unit-test',
            }

        main._dashscope_create_voice = fake_create_voice

        class FakeAudioFormat:
            PCM_24000HZ_MONO_16BIT = 'pcm_24k'

        self.realtime_updates = []

        class FakeRealtimeCallback:
            def on_open(self):
                pass

            def on_close(self, close_status_code, close_msg):
                pass

            def on_event(self, response):
                pass

        test_self = self

        class FakeRealtimeSynthesizer:
            def __init__(self, model, callback, url):
                test_self.realtime_updates.append({'model': model, 'url': url, 'updates': []})
                self.callback = callback

            def connect(self):
                self.callback.on_open()
                self.callback.on_event({'type': 'session.created', 'session': {'id': 'rt-session'}})

            def update_session(self, **kwargs):
                test_self.realtime_updates[-1]['updates'].append(kwargs)

            def append_text(self, text):
                pcm_b64 = base64.b64encode(b'\x00\x00\x10\x00').decode('ascii')
                self.callback.on_event({'type': 'response.audio.delta', 'delta': pcm_b64})

            def finish(self):
                self.callback.on_event({'type': 'response.done'})
                self.callback.on_event({'type': 'session.finished'})

        self.orig_realtime_import_error = main.DASHSCOPE_REALTIME_IMPORT_ERROR
        self.orig_dashscope = main.dashscope
        self.orig_qwen_realtime = main.QwenTtsRealtime
        self.orig_realtime_callback = main.QwenTtsRealtimeCallback
        self.orig_audio_format = main.AudioFormat
        self.orig_api_key = main.DASHSCOPE_API_KEY
        main.DASHSCOPE_REALTIME_IMPORT_ERROR = None
        main.dashscope = type('FakeDashscope', (), {'api_key': '', 'base_websocket_api_url': ''})()
        main.QwenTtsRealtime = FakeRealtimeSynthesizer
        main.QwenTtsRealtimeCallback = FakeRealtimeCallback
        main.AudioFormat = FakeAudioFormat
        main.DASHSCOPE_API_KEY = 'unit-test-key'

        async def direct_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        main.asyncio.to_thread = direct_to_thread

    def tearDown(self):
        main._dashscope_synthesize_audio = self.orig_synthesize
        main._dashscope_create_voice = self.orig_create_voice
        main.asyncio.to_thread = self.orig_to_thread
        main.DASHSCOPE_REALTIME_IMPORT_ERROR = self.orig_realtime_import_error
        main.dashscope = self.orig_dashscope
        main.QwenTtsRealtime = self.orig_qwen_realtime
        main.QwenTtsRealtimeCallback = self.orig_realtime_callback
        main.AudioFormat = self.orig_audio_format
        main.DASHSCOPE_API_KEY = self.orig_api_key
        main.VOICE_PROFILE_CACHE.clear()
        main.VOICE_PROFILE_CACHE.update(self.orig_cache)
        main.VOICE_PROFILE_CACHE_ORDER[:] = self.orig_cache_order
        self.fake_wav.unlink(missing_ok=True)

    def test_synthesize_pcm_contract(self):
        req = main.TTSRequest(text='你好。', speaker='default', emotion='neutral')
        data = asyncio.run(main.synthesize_speech_pcm(req))
        self.assertTrue(data['ok'])
        self.assertEqual(data['sample_rate'], 24000)
        self.assertEqual(data['channels'], 1)
        self.assertEqual(data['format'], 'pcm_s16le')
        pcm = base64.b64decode(data['pcm_b64'])
        self.assertGreater(len(pcm), 0)
        self.assertEqual(len(pcm) % 2, 0)

    def test_synthesize_pcm_accepts_voice_binding_fields(self):
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            voice_id='son_voice_001',
            voice_provider='qwen3_tts',
            voice_config={},
        )
        data = asyncio.run(main.synthesize_speech_pcm(req))
        self.assertTrue(data['ok'])
        self.assertEqual(data['voice_id_requested'], 'son_voice_001')
        self.assertEqual(data['voice_provider_requested'], 'qwen3_tts')
        self.assertTrue(data['persona_voice_used'])

    def test_synthesize_pcm_echoes_isolation_context(self):
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            session_id='elder-a',
            turn_id=12,
            stream_id='stream-abc',
            tts_request_id='tts-abc',
        )
        data = asyncio.run(main.synthesize_speech_pcm(req))

        self.assertTrue(data['ok'])
        self.assertEqual(data['session_id'], 'elder-a')
        self.assertEqual(data['turn_id'], 12)
        self.assertEqual(data['stream_id'], 'stream-abc')
        self.assertEqual(data['tts_request_id'], 'tts-abc')

    def test_unsupported_voice_provider_falls_back_to_default(self):
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            voice_id='son_voice_001',
            voice_provider='cosyvoice',
            voice_config={},
        )
        data = asyncio.run(main.synthesize_speech_pcm(req))
        self.assertTrue(data['ok'])
        self.assertTrue(data['voice_fallback'])
        self.assertEqual(data['voice_provider_used'], 'default')

    def test_persona_voice_generation_failure_does_not_retry_default_voice(self):
        calls = []

        def failing_synthesize_audio(**kwargs):
            calls.append(kwargs)
            raise RuntimeError('dashscope voice failed')

        main._dashscope_synthesize_audio = failing_synthesize_audio
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            voice_id='son_voice_001',
            voice_provider='qwen3_tts',
            session_id='elder-a',
            turn_id=2,
            stream_id='stream-fail',
        )

        data = asyncio.run(main.synthesize_speech_pcm(req))

        self.assertFalse(data['ok'])
        self.assertEqual(len(calls), 1)
        self.assertFalse(data['voice_fallback'])
        self.assertEqual(data['voice_provider_used'], 'qwen3_tts')
        self.assertEqual(data['session_id'], 'elder-a')

    def test_clone_pcm_contract(self):
        ref = main.QWEN_TTS_OUTPUT_DIR / 'fake-ref.wav'
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b'RIFF0000WAVE')
        try:
            data = main._clone_voice_from_request(ref, '你好。', '', 'Chinese', True, include_pcm=True)
        finally:
            ref.unlink(missing_ok=True)
        self.assertTrue(data['ok'])
        self.assertEqual(data['sample_rate'], 24000)
        self.assertEqual(data['channels'], 1)
        self.assertEqual(data['format'], 'pcm_s16le')
        self.assertGreater(len(base64.b64decode(data['pcm_b64'])), 0)

    def test_clone_pcm_profile_echoes_isolation_context(self):
        main.VOICE_PROFILE_CACHE['profile-unit'] = {
            'voice_profile_id': 'profile-unit',
            'voice': 'voice-unit-test',
            'target_model': main.DASHSCOPE_TTS_CLONE_MODEL,
            'language': 'Chinese',
        }
        main.VOICE_PROFILE_CACHE_ORDER.append('profile-unit')
        req = main.VoiceProfileSynthesisRequest(
            text='你好。',
            voice_profile_id='profile-unit',
            session_id='elder-profile',
            turn_id=8,
            stream_id='stream-profile',
            tts_request_id='tts-profile',
        )

        data = asyncio.run(main.clone_speech_pcm_profile(req))

        self.assertTrue(data['ok'])
        self.assertEqual(data['session_id'], 'elder-profile')
        self.assertEqual(data['turn_id'], 8)
        self.assertEqual(data['stream_id'], 'stream-profile')
        self.assertEqual(data['tts_request_id'], 'tts-profile')

    def test_prepare_voice_profile_accepts_realtime_target_model(self):
        ref = main.QWEN_TTS_OUTPUT_DIR / 'fake-realtime-ref.wav'
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_bytes(b'RIFF0000WAVE')
        try:
            data = main._prepare_voice_profile(
                ref,
                'voice-profile-realtime',
                '',
                'Chinese',
                True,
                target_model='qwen3-tts-vc-realtime-2026-01-15',
            )
        finally:
            ref.unlink(missing_ok=True)

        self.assertTrue(data['ok'])
        self.assertEqual(data['voice_profile_id'], 'voice-profile-realtime')
        self.assertEqual(data['voice'], 'voice-unit-test')
        self.assertEqual(data['target_model'], 'qwen3-tts-vc-realtime-2026-01-15')
        self.assertEqual(self.created_voice_calls[-1]['target_model'], 'qwen3-tts-vc-realtime-2026-01-15')

    def test_voice_enrollment_preferred_name_uses_safe_identifier(self):
        name = main._dashscope_voice_name('voice_8e72a82483874df5b868ee321087720c::qwen3-tts-vc-realtime-2026-01-15')

        self.assertLessEqual(len(name), 16)
        self.assertRegex(name, re.compile(r'^[a-z][a-z0-9]+$'))
        self.assertNotIn('-', name)
        self.assertNotIn('_', name)

    def test_realtime_voice_clone_stream_uses_vc_realtime_model(self):
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            voice_id='dashscope-realtime-clone-voice',
            voice_provider='qwen3_tts_vc_realtime',
        )

        events = list(main._dashscope_realtime_stream_events(req))

        self.assertEqual(self.realtime_updates[-1]['model'], main.DASHSCOPE_TTS_VC_REALTIME_MODEL)
        update = self.realtime_updates[-1]['updates'][0]
        self.assertEqual(update['voice'], 'dashscope-realtime-clone-voice')
        self.assertNotIn('instructions', update)
        self.assertNotIn('optimize_instructions', update)
        self.assertIn('audio_meta', [event['type'] for event in events])
        self.assertIn('audio_chunk', [event['type'] for event in events])
        end = [event for event in events if event['type'] == 'tts_segment_end'][-1]
        self.assertEqual(end['voice_provider_used'], 'qwen3_tts_vc_realtime')
        self.assertEqual(end['model'], main.DASHSCOPE_TTS_VC_REALTIME_MODEL)

    def test_realtime_stream_events_echo_isolation_context(self):
        req = main.TTSRequest(
            text='你好。',
            speaker='default',
            emotion='neutral',
            session_id='elder-stream',
            turn_id=3,
            stream_id='stream-rt',
            tts_request_id='tts-rt',
        )

        events = list(main._dashscope_realtime_stream_events(req))

        emitted = [event for event in events if event['type'] in {'tts_segment_start', 'audio_meta', 'audio_chunk', 'tts_segment_end'}]
        self.assertGreaterEqual(len(emitted), 4)
        for event in emitted:
            self.assertEqual(event['session_id'], 'elder-stream')
            self.assertEqual(event['turn_id'], 3)
            self.assertEqual(event['stream_id'], 'stream-rt')
            self.assertEqual(event['tts_request_id'], 'tts-rt')


if __name__ == '__main__':
    unittest.main()
