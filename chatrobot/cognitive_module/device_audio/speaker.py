from __future__ import annotations

import math
from typing import Any, Callable


DEFAULT_SPEAKER_MODEL = "iic/speech_eres2netv2_sv_zh-cn_16k-common"


class SpeakerVerifier:
    def __init__(
        self,
        model_name: str = DEFAULT_SPEAKER_MODEL,
        *,
        device: str = "cpu",
        threshold: float = 0.45,
        model_factory: Callable[..., Any] | None = None,
    ):
        if model_factory is None:
            from funasr import AutoModel

            model_factory = AutoModel
        self.threshold = threshold
        self.model = model_factory(model=model_name, device=device, disable_update=True)

    def extract_embedding(self, pcm: bytes) -> tuple[float, ...]:
        result = self.model.generate(input=pcm)
        return _extract_embedding(result)

    def same_speaker(self, left: tuple[float, ...], right: tuple[float, ...]) -> tuple[bool, float]:
        score = cosine_similarity(left, right)
        return score >= self.threshold, score


def cosine_similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or not right:
        return 0.0
    length = min(len(left), len(right))
    left_part = left[:length]
    right_part = right[:length]
    left_norm = math.sqrt(sum(value * value for value in left_part))
    right_norm = math.sqrt(sum(value * value for value in right_part))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(left_part[index] * right_part[index] for index in range(length)) / (
        left_norm * right_norm
    )


def _extract_embedding(result: Any) -> tuple[float, ...]:
    if not result:
        return ()
    first = result[0] if isinstance(result, list) and result else result
    if not isinstance(first, dict):
        return ()
    for key in ("spk_embedding", "embedding", "emb", "vector"):
        value = first.get(key)
        if value is not None:
            return tuple(float(item) for item in _flatten_embedding(value))
    return ()


def _flatten_embedding(value: Any) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()

    flat: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
            return
        flat.append(float(item))

    visit(value)
    return flat
