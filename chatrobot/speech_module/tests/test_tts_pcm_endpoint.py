import base64
import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


class TTSPCMEndpointTest(unittest.TestCase):
    def setUp(self):
        self.orig_load = main._load_tts_model
        self.orig_write = main._write_tts_wav
        self.orig_to_thread = main.asyncio.to_thread

        class FakeModel:
            def generate_custom_voice(self, **kwargs):
                return [[0.0, 0.25, -0.25, 0.0]], 24000
            def generate_voice_clone(self, **kwargs):
                return [[0.0, 0.2, -0.2, 0.0]], 24000

        main._load_tts_model = lambda kind: FakeModel()
        main._write_tts_wav = lambda wav, sample_rate, prefix='qwen3_tts': ('/audio/fake.wav', main.QWEN_TTS_OUTPUT_DIR / 'fake.wav')

        async def direct_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        main.asyncio.to_thread = direct_to_thread

    def tearDown(self):
        main._load_tts_model = self.orig_load
        main._write_tts_wav = self.orig_write
        main.asyncio.to_thread = self.orig_to_thread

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
