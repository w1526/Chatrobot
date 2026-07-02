from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


ASR_CHUNK_SIZE = [0, 10, 5]
ASR_CHUNK_SAMPLES = ASR_CHUNK_SIZE[1] * 960
LEGACY_ASR_MODEL = "paraformer-zh-streaming"
DEFAULT_ASR_MODEL = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online"


@dataclass(slots=True)
class ASRStream:
    cache: dict[str, Any] = field(default_factory=dict)
    audio_buffer: bytearray = field(default_factory=bytearray)
    committed_text: str = ""


class FunASRStreamingASR:
    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str = "cpu",
        model_factory: Callable[..., Any] | None = None,
    ):
        if model_factory is None:
            from funasr import AutoModel

            model_factory = AutoModel
        model_name = resolve_asr_model_name(model_name)
        self.model = model_factory(model=model_name, vad_model=None, device=device, disable_update=True)

    def new_stream(self) -> ASRStream:
        return ASRStream()

    def accept_chunk(self, stream: ASRStream, pcm: bytes, *, is_final: bool = False) -> tuple[list[str], str]:
        stream.audio_buffer.extend(pcm)
        outputs: list[str] = []
        while _sample_count(stream.audio_buffer) >= ASR_CHUNK_SAMPLES:
            chunk = _pop_samples(stream.audio_buffer, ASR_CHUNK_SAMPLES)
            delta = self._generate(stream, chunk, is_final=False)
            if delta:
                delta, stream.committed_text = _merge_recognition_text(stream.committed_text, delta)
                if delta:
                    outputs.append(delta)
        if is_final:
            tail = bytes(stream.audio_buffer)
            stream.audio_buffer.clear()
            delta = self._generate(stream, tail, is_final=True)
            if delta:
                delta, stream.committed_text = _merge_recognition_text(stream.committed_text, delta)
                if delta:
                    outputs.append(delta)
        return outputs, stream.committed_text

    def _generate(self, stream: ASRStream, pcm: bytes, *, is_final: bool) -> str:
        result = self.model.generate(
            input=_pcm16_to_float32(pcm),
            cache=stream.cache,
            is_final=is_final,
            chunk_size=ASR_CHUNK_SIZE,
            encoder_chunk_look_back=4,
            decoder_chunk_look_back=1,
        )
        return _extract_text(result)


def _sample_count(buffer: bytearray) -> int:
    return len(buffer) // 2


def _pop_samples(buffer: bytearray, samples: int) -> bytes:
    byte_count = samples * 2
    chunk = bytes(buffer[:byte_count])
    del buffer[:byte_count]
    return chunk


def _merge_recognition_text(committed: str, emitted: str) -> tuple[str, str]:
    if emitted.startswith(committed):
        return emitted[len(committed) :], emitted
    return emitted, committed + emitted


def resolve_asr_model_name(model_name: str | None = None) -> str:
    requested = model_name or os.getenv("FUNASR_ASR_MODEL") or DEFAULT_ASR_MODEL
    if requested == LEGACY_ASR_MODEL:
        requested = DEFAULT_ASR_MODEL
    if Path(requested).exists():
        return requested
    cached = _modelscope_cached_model_dir(requested)
    if cached.exists():
        return str(cached)
    return requested


def _modelscope_cached_model_dir(model_name: str) -> Path:
    cache_root = Path(os.getenv("MODELSCOPE_CACHE", str(Path.home() / ".cache" / "modelscope")))
    return cache_root / "hub" / "models" / Path(*model_name.split("/"))


def _pcm16_to_float32(pcm: bytes):
    try:
        import numpy as np
    except ModuleNotFoundError:
        return pcm
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm, dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def _extract_text(result: Any) -> str:
    if not result:
        return ""
    first = result[0] if isinstance(result, list) and result else result
    if isinstance(first, dict):
        return str(first.get("text") or "")
    return ""
