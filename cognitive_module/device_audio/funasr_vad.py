from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable


LEGACY_VAD_MODEL = "fsmn-vad"
DEFAULT_VAD_MODEL = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
VAD_CHUNK_MS = 200


class FunASRStreamingVAD:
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
        self.cache: dict[str, Any] = {}
        model_name = resolve_vad_model_name(model_name)
        self.model = model_factory(model=model_name, device=device, disable_update=True)

    def accept_chunk(self, pcm: bytes, *, is_final: bool = False) -> list[str]:
        result = self.model.generate(
            input=pcm,
            cache=self.cache,
            is_final=is_final,
            chunk_size=VAD_CHUNK_MS,
        )
        return interpret_vad_segments(_extract_segments(result))

    def reset(self) -> None:
        self.cache = {}


def interpret_vad_segments(segments: list[list[int]]) -> list[str]:
    if not segments:
        return ["speech_chunk"]
    events: list[str] = []
    for segment in segments:
        if len(segment) < 2:
            continue
        begin, end = segment[0], segment[1]
        if begin >= 0:
            events.append("speech_start")
        if end >= 0:
            events.append("speech_end")
    return events or ["speech_chunk"]


def resolve_vad_model_name(model_name: str | None = None) -> str:
    requested = model_name or os.getenv("FUNASR_VAD_MODEL") or DEFAULT_VAD_MODEL
    if requested == LEGACY_VAD_MODEL:
        requested = DEFAULT_VAD_MODEL
    if Path(requested).exists():
        return requested
    cached = _modelscope_cached_model_dir(requested)
    if cached.exists():
        return str(cached)
    return requested


def _modelscope_cached_model_dir(model_name: str) -> Path:
    cache_root = Path(os.getenv("MODELSCOPE_CACHE", str(Path.home() / ".cache" / "modelscope")))
    return cache_root / "hub" / "models" / Path(*model_name.split("/"))


def _extract_segments(result: Any) -> list[list[int]]:
    if not result:
        return []
    first = result[0] if isinstance(result, list) and result else result
    if isinstance(first, dict):
        value = first.get("value") or first.get("segments") or []
        return value if isinstance(value, list) else []
    return first if isinstance(first, list) else []
