import io
import math
import sys
import unittest
import wave
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def _wav_bytes(samples, sample_rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        frames = bytearray()
        for sample in samples:
            frames.extend(int(sample).to_bytes(2, 'little', signed=True))
        wav.writeframes(bytes(frames))
    return buf.getvalue()


class FakeUpload:
    def __init__(self, filename, content, content_type='audio/wav'):
        self.filename = filename
        self._content = content
        self.content_type = content_type

    async def read(self):
        return self._content


class ASRVadEndpointTest(unittest.TestCase):
    def setUp(self):
        self.orig_model = main.ASR_MODEL
        self.orig_error = main.ASR_ERROR
        self.orig_backend = main.ASR_BACKEND
        self.orig_api_key = main.DASHSCOPE_API_KEY
        self.orig_to_thread = main.asyncio.to_thread

        class FakeResult:
            text = '你好，测试通过'

        class FakeASRModel:
            def transcribe(self, **kwargs):
                return [FakeResult()]

        main.ASR_MODEL = FakeASRModel()
        main.ASR_ERROR = None

        async def direct_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        main.asyncio.to_thread = direct_to_thread

    def tearDown(self):
        main.ASR_MODEL = self.orig_model
        main.ASR_ERROR = self.orig_error
        main.ASR_BACKEND = self.orig_backend
        main.DASHSCOPE_API_KEY = self.orig_api_key
        main.asyncio.to_thread = self.orig_to_thread

    def test_silence_is_rejected_by_server_vad(self):
        audio = _wav_bytes([0] * 16000)
        upload = FakeUpload('silence.wav', audio)
        data = asyncio.run(
            main.transcribe(
                file=upload,
                session_id='vad-test',
                chunk_id=1,
                is_final=False,
                vad_verify=True,
            )
        )
        self.assertFalse(data['ok'])
        self.assertTrue(data['no_speech'])
        self.assertEqual(data['error'], 'vad_no_speech')
        self.assertFalse(data['vad']['has_speech'])

    def test_voiced_audio_reaches_asr(self):
        samples = [math.sin(2 * math.pi * 440 * i / 16000) * 8000 for i in range(16000)]
        audio = _wav_bytes(samples)
        upload = FakeUpload('voice.wav', audio)
        data = asyncio.run(
            main.transcribe(
                file=upload,
                session_id='vad-test',
                chunk_id=2,
                is_final=True,
                vad_verify=True,
            )
        )
        self.assertTrue(data['ok'])
        self.assertEqual(data['text'], '你好，测试通过')
        self.assertTrue(data['vad']['has_speech'])
        self.assertEqual(data['streaming']['chunk_id'], 2)

    def test_dashscope_backend_transcribes_without_local_model(self):
        calls = []
        orig_post = main.requests.post
        main.ASR_BACKEND = 'dashscope'
        main.DASHSCOPE_API_KEY = 'test-key'
        main.ASR_MODEL = None

        class FakeResp:
            status_code = 200

            def json(self):
                return {
                    'id': 'chatcmpl-test',
                    'model': 'qwen3-asr-flash',
                    'choices': [
                        {
                            'message': {
                                'role': 'assistant',
                                'content': '云端识别通过',
                                'annotations': [{'type': 'audio_info', 'language': 'zh', 'emotion': 'neutral'}],
                            }
                        }
                    ],
                    'usage': {'seconds': 1},
                }

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append({'url': url, 'headers': headers, 'json': json, 'timeout': timeout})
            return FakeResp()

        main.requests.post = fake_post
        try:
            samples = [math.sin(2 * math.pi * 440 * i / 16000) * 8000 for i in range(16000)]
            upload = FakeUpload('voice.wav', _wav_bytes(samples))
            data = asyncio.run(
                main.transcribe(
                    file=upload,
                    session_id='dashscope-test',
                    chunk_id=3,
                    is_final=True,
                    vad_verify=True,
                )
            )
        finally:
            main.requests.post = orig_post

        self.assertTrue(data['ok'])
        self.assertEqual(data['backend'], 'dashscope')
        self.assertEqual(data['text'], '云端识别通过')
        self.assertEqual(data['dashscope']['audio_info']['language'], 'zh')
        self.assertEqual(len(calls), 1)
        payload = calls[0]['json']
        self.assertEqual(payload['model'], main.DASHSCOPE_ASR_MODEL)
        self.assertFalse(payload['stream'])
        self.assertEqual(payload['asr_options']['enable_itn'], main.DASHSCOPE_ASR_ENABLE_ITN)
        audio_data = payload['messages'][-1]['content'][0]['input_audio']['data']
        self.assertTrue(audio_data.startswith('data:audio/wav;base64,'))


class SpeakerEmbeddingEndpointTest(unittest.TestCase):
    def setUp(self):
        self.orig_model = main.SPEAKER_EMBEDDING_MODEL
        self.orig_error = main.SPEAKER_EMBEDDING_ERROR
        self.orig_enabled = main.SPEAKER_EMBEDDING_ENABLED

        class FakeSpeakerModel:
            def generate(self, **kwargs):
                if not kwargs.get('input'):
                    raise AssertionError('speaker extractor should receive pcm bytes')
                return [{'spk_embedding': [[0.6, 0.8]]}]

        main.SPEAKER_EMBEDDING_MODEL = FakeSpeakerModel()
        main.SPEAKER_EMBEDDING_ERROR = None
        main.SPEAKER_EMBEDDING_ENABLED = True

    def tearDown(self):
        main.SPEAKER_EMBEDDING_MODEL = self.orig_model
        main.SPEAKER_EMBEDDING_ERROR = self.orig_error
        main.SPEAKER_EMBEDDING_ENABLED = self.orig_enabled

    def test_speaker_embedding_endpoint_returns_vector(self):
        samples = [math.sin(2 * math.pi * 440 * i / 16000) * 8000 for i in range(16000)]
        upload = FakeUpload('voice.wav', _wav_bytes(samples))
        data = asyncio.run(
            main.extract_speaker_embedding(
                file=upload,
                session_id='speaker-test',
                chunk_id=7,
            )
        )

        self.assertTrue(data['ok'])
        self.assertEqual(data['embedding'], [0.6, 0.8])
        self.assertEqual(data['embedding_dim'], 2)
        self.assertEqual(data['streaming']['session_id'], 'speaker-test')


if __name__ == '__main__':
    unittest.main()
