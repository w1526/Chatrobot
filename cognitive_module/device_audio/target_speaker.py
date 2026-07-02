from __future__ import annotations

import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.signal import resample_poly

from cognitive_module.device_audio.speaker import cosine_similarity


DEFAULT_TARGET_SEPARATOR_MODEL = os.getenv(
    "DEVICE_AUDIO_TARGET_SEPARATOR_MODEL",
    os.getenv("TARGET_SEPARATOR_MODEL", "damo/speech_mossformer2_separation_temporal_8k"),
)
DEFAULT_TARGET_SEPARATOR_SAMPLE_RATE = int(os.getenv("TARGET_SEPARATOR_SAMPLE_RATE", "8000"))


class SpeakerEmbeddingModel(Protocol):
    def extract_embedding(self, pcm: bytes) -> tuple[float, ...]:
        ...


class SpeechSeparator(Protocol):
    def separate(self, pcm: bytes, *, sample_rate: int) -> list[bytes]:
        ...


@dataclass(frozen=True, slots=True)
class TargetSpeechResult:
    pcm: bytes
    used: bool
    reason: str
    speaker_score: float | None = None
    source_count: int = 0


class CandidateTargetExtractor:
    def __init__(
        self,
        *,
        separator: SpeechSeparator | None,
        speaker_threshold: float = 0.45,
    ) -> None:
        self.separator = separator
        self.speaker_threshold = speaker_threshold

    def extract_target(
        self,
        pcm: bytes,
        *,
        target_embedding: tuple[float, ...],
        speaker: SpeakerEmbeddingModel,
        sample_rate: int,
        raw_speaker_score: float | None = None,
    ) -> TargetSpeechResult:
        if self.separator is None:
            return TargetSpeechResult(
                pcm=pcm,
                used=False,
                reason="separator_unavailable",
                speaker_score=raw_speaker_score,
                source_count=0,
            )
        if not target_embedding:
            return TargetSpeechResult(
                pcm=pcm,
                used=False,
                reason="missing_target_embedding",
                speaker_score=raw_speaker_score,
                source_count=0,
            )
        candidates = [candidate for candidate in self.separator.separate(pcm, sample_rate=sample_rate) if candidate]
        if not candidates:
            return TargetSpeechResult(
                pcm=pcm,
                used=False,
                reason="no_candidates",
                speaker_score=raw_speaker_score,
                source_count=0,
            )

        best_pcm = pcm
        best_score = -1.0
        for candidate in candidates:
            embedding = speaker.extract_embedding(candidate)
            score = cosine_similarity(target_embedding, embedding)
            if score > best_score:
                best_score = score
                best_pcm = candidate

        if best_score < self.speaker_threshold:
            return TargetSpeechResult(
                pcm=pcm,
                used=False,
                reason="no_matching_candidate",
                speaker_score=best_score,
                source_count=len(candidates),
            )
        return TargetSpeechResult(
            pcm=best_pcm,
            used=True,
            reason="selected_candidate",
            speaker_score=best_score,
            source_count=len(candidates),
        )


class FunASRSeparator:
    def __init__(
        self,
        model_name: str = DEFAULT_TARGET_SEPARATOR_MODEL,
        *,
        model_sample_rate: int = DEFAULT_TARGET_SEPARATOR_SAMPLE_RATE,
        pipeline_factory: Any | None = None,
    ) -> None:
        if not model_name:
            raise ValueError("target separator model is not configured")
        self.model_name = model_name
        self.model_path = _resolve_model_path(model_name)
        self.model_sample_rate = model_sample_rate
        if pipeline_factory is None:
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks

            pipeline_factory = lambda model: pipeline(Tasks.speech_separation, model=model)
        self.pipeline = pipeline_factory(self.model_path)

    def separate(self, pcm: bytes, *, sample_rate: int) -> list[bytes]:
        model_pcm = _resample_pcm16(pcm, source_rate=sample_rate, target_rate=self.model_sample_rate)
        samples = _pcm16_to_float_array(model_pcm)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as audio_file:
            try:
                import soundfile as sf
            except Exception as exc:
                raise RuntimeError(f"soundfile is required for target separation: {exc}") from exc
            sf.write(audio_file.name, samples, self.model_sample_rate, subtype="PCM_16")
            output = self.pipeline(audio_file.name)
        candidates = _extract_pcm_candidates(output)
        return [
            _resample_pcm16(candidate, source_rate=self.model_sample_rate, target_rate=sample_rate)
            for candidate in candidates
        ]


class LazyTargetExtractor:
    def __init__(self) -> None:
        self._impl: CandidateTargetExtractor | None = None
        self.last_error = ""

    def extract_target(
        self,
        pcm: bytes,
        *,
        target_embedding: tuple[float, ...],
        speaker: SpeakerEmbeddingModel,
        sample_rate: int,
        raw_speaker_score: float | None = None,
    ) -> TargetSpeechResult:
        if self._impl is None:
            separator = None
            if DEFAULT_TARGET_SEPARATOR_MODEL and (
                os.getenv("TARGET_SEPARATOR_ALLOW_REMOTE") == "1"
                or target_separator_model_cached(DEFAULT_TARGET_SEPARATOR_MODEL)
            ):
                try:
                    separator = FunASRSeparator()
                    self.last_error = ""
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    separator = None
            self._impl = CandidateTargetExtractor(separator=separator)
        return self._impl.extract_target(
            pcm,
            target_embedding=target_embedding,
            speaker=speaker,
            sample_rate=sample_rate,
            raw_speaker_score=raw_speaker_score,
        )

    def reset(self) -> None:
        self._impl = None


def target_separator_model_cached(model_name: str = DEFAULT_TARGET_SEPARATOR_MODEL) -> bool:
    if not model_name:
        return False
    if "/" not in model_name:
        return Path(model_name).exists()
    owner, suffix = model_name.split("/", 1)
    for root_name in _modelscope_cache_roots():
        candidate = Path(root_name) / "hub" / "models" / owner / suffix
        if candidate.exists():
            return True
    return False


def _modelscope_cache_roots() -> tuple[str, ...]:
    roots = [os.getenv("MODELSCOPE_CACHE"), str(Path.home() / ".cache" / "modelscope")]
    return tuple(root for root in roots if root)


def _resolve_model_path(model_name: str) -> str:
    if "/" not in model_name:
        return model_name
    owner, suffix = model_name.split("/", 1)
    for root_name in _modelscope_cache_roots():
        candidate = Path(root_name) / "hub" / "models" / owner / suffix
        if candidate.exists():
            return str(candidate)
    return model_name


def _extract_pcm_candidates(output: Any) -> list[bytes]:
    candidates: list[bytes] = []

    def visit(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, bytes):
            if item:
                candidates.append(item)
            return
        if isinstance(item, dict):
            for key in (
                "output_pcm_list",
                "wav",
                "audio",
                "value",
                "separated_audio",
                "separated",
                "spks",
            ):
                if key in item:
                    visit(item[key])
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        if hasattr(item, "detach"):
            item = item.detach()
        if hasattr(item, "cpu"):
            item = item.cpu()
        if hasattr(item, "numpy"):
            item = item.numpy()
        if hasattr(item, "tolist"):
            item = item.tolist()
        array = np.asarray(item)
        if array.size:
            if array.ndim > 1:
                for row in array.reshape((-1, array.shape[-1])):
                    candidates.append(_float_array_to_pcm16(row))
            else:
                candidates.append(_float_array_to_pcm16(array))

    visit(output)
    return candidates


def _float_array_to_pcm16(values: Any) -> bytes:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if not array.size:
        return b""
    if np.nanmax(np.abs(array)) > 1.5:
        array = array / 32768.0
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=-1.0)
    array = np.clip(array, -1.0, 1.0)
    ints = (array * 32767.0).astype("<i2")
    return ints.tobytes()


def _pcm16_to_float_array(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.asarray([], dtype=np.float32)
    sample_count = len(pcm) // 2
    samples = struct.unpack(f"<{sample_count}h", pcm)
    return np.asarray(samples, dtype=np.float32) / 32768.0


def _resample_pcm16(pcm: bytes, *, source_rate: int, target_rate: int) -> bytes:
    if source_rate == target_rate or not pcm:
        return pcm
    samples = _pcm16_to_float_array(pcm)
    if not samples.size:
        return b""
    return _float_array_to_pcm16(resample_poly(samples, target_rate, source_rate))
