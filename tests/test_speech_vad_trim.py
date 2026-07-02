from __future__ import annotations

import math
import sys
import wave
from array import array
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from speech_module.main import _trim_wav_to_vad_speech, _vad_verify_wav  # noqa: E402


def _write_test_wav(path: Path, sample_rate: int = 16000) -> None:
    samples = array("h")
    samples.extend([0] * int(sample_rate * 0.5))
    for i in range(int(sample_rate * 0.4)):
        samples.append(int(2200 * math.sin(2 * math.pi * 440 * i / sample_rate)))
    samples.extend([0] * int(sample_rate * 0.6))

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())


def test_vad_trim_removes_leading_and_trailing_silence(tmp_path: Path):
    path = tmp_path / "input.wav"
    _write_test_wav(path)

    vad = _vad_verify_wav(path)
    trimmed_path, trim = _trim_wav_to_vad_speech(path, vad)

    assert vad["has_speech"] is True
    assert trim is not None
    assert trim["applied"] is True
    assert trimmed_path.name == "trimmed.wav"
    assert 700 <= trim["trimmed_ms"] <= 800
    assert trim["saved_ms"] >= 650

    with wave.open(str(trimmed_path), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
