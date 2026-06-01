import base64
import asyncio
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
        main._dashscope_create_voice = lambda audio_path, preferred_name: {
            'voice': 'voice-unit-test',
            'target_model': main.DASHSCOPE_TTS_CLONE_MODEL,
            'request_id': 'req-unit-test',
        }

        async def direct_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        main.asyncio.to_thread = direct_to_thread

    def tearDown(self):
        main._dashscope_synthesize_audio = self.orig_synthesize
        main._dashscope_create_voice = self.orig_create_voice
        main.asyncio.to_thread = self.orig_to_thread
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


if __name__ == '__main__':
    unittest.main()
