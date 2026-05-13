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


if __name__ == '__main__':
    unittest.main()
