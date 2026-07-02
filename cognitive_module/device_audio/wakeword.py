from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


class WakeDetector(Protocol):
    def accept_pcm16(self, pcm: bytes) -> str | None:
        ...


class NullWakeDetector:
    def accept_pcm16(self, pcm: bytes) -> str | None:
        return None


class LazyWakeDetector:
    def __init__(
        self,
        config_factory: Callable[[], "KeywordSpotterConfig"],
        *,
        detector_factory: Callable[["KeywordSpotterConfig"], WakeDetector] | None = None,
    ) -> None:
        self._config_factory = config_factory
        self._detector_factory = detector_factory or SherpaKeywordSpotter
        self._impl: WakeDetector | None = None
        self.available = False
        self.last_error = ""

    def accept_pcm16(self, pcm: bytes) -> str | None:
        impl = self._get_impl()
        if impl is None:
            return None
        return impl.accept_pcm16(pcm)

    def reset(self) -> None:
        if self._impl is not None and hasattr(self._impl, "reset"):
            self._impl.reset()

    def _get_impl(self) -> WakeDetector | None:
        if self._impl is not None:
            return self._impl
        config = self._config_factory()
        if not config.exists():
            self.available = False
            self.last_error = "kws_model_files_missing"
            return None
        try:
            self._impl = self._detector_factory(config)
        except Exception as exc:
            self.available = False
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        self.available = True
        self.last_error = ""
        return self._impl


@dataclass(frozen=True, slots=True)
class KeywordSpotterConfig:
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path
    keywords_file: Path
    sample_rate: int = 16_000
    num_threads: int = 2
    keywords_score: float = 1.5
    keywords_threshold: float = 0.35
    provider: str = "cpu"

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "KeywordSpotterConfig":
        return cls(
            tokens=model_dir / "tokens.txt",
            encoder=_first_existing(
                model_dir,
                [
                    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                    "encoder.onnx",
                ],
            ),
            decoder=_first_existing(
                model_dir,
                [
                    "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
                    "decoder.onnx",
                ],
            ),
            joiner=_first_existing(
                model_dir,
                [
                    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
                    "joiner.onnx",
                ],
            ),
            keywords_file=_first_existing(
                model_dir,
                [
                    "xiaoban_keywords.txt",
                    "keywords.txt",
                    "test_wavs/test_keywords.txt",
                ],
            ),
        )

    def exists(self) -> bool:
        return all(
            path.is_file()
            for path in (self.tokens, self.encoder, self.decoder, self.joiner, self.keywords_file)
        )


class SherpaKeywordSpotter:
    def __init__(
        self,
        config: KeywordSpotterConfig,
        *,
        spotter_factory: Callable[..., object] | None = None,
    ):
        if not config.exists():
            raise FileNotFoundError("sherpa-onnx KWS model files are incomplete")
        if spotter_factory is None:
            import sherpa_onnx

            spotter_factory = sherpa_onnx.KeywordSpotter
        self.config = config
        self.spotter = spotter_factory(
            tokens=str(config.tokens),
            encoder=str(config.encoder),
            decoder=str(config.decoder),
            joiner=str(config.joiner),
            keywords_file=str(config.keywords_file),
            num_threads=config.num_threads,
            sample_rate=config.sample_rate,
            keywords_score=config.keywords_score,
            keywords_threshold=config.keywords_threshold,
            provider=config.provider,
        )
        self.stream = self.spotter.create_stream()

    def accept_pcm16(self, pcm: bytes) -> str | None:
        samples = _pcm16_to_float32(pcm)
        self.stream.accept_waveform(self.config.sample_rate, samples)
        keyword = None
        while self.spotter.is_ready(self.stream):
            self.spotter.decode_stream(self.stream)
            result = self.spotter.get_result(self.stream)
            if result:
                keyword = result
                self.spotter.reset_stream(self.stream)
                break
        return keyword

    def reset(self) -> None:
        self.spotter.reset_stream(self.stream)


def _first_existing(model_dir: Path, candidates: list[str]) -> Path:
    for candidate in candidates:
        path = model_dir / candidate
        if path.exists():
            return path
    return model_dir / candidates[0]


def _pcm16_to_float32(pcm: bytes):
    import numpy as np

    if not pcm:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm, dtype="<i2")
    return samples.astype(np.float32) / 32768.0
