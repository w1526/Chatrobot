from __future__ import annotations

import math
import struct
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PcmStats:
    duration_ms: int
    rms: float
    dbfs: float


def pcm16_stats(pcm: bytes, *, sample_rate: int = 16_000) -> PcmStats:
    if len(pcm) % 2 != 0:
        raise ValueError("PCM16 frame length must be even")
    sample_count = len(pcm) // 2
    if sample_count == 0:
        return PcmStats(duration_ms=0, rms=0.0, dbfs=-120.0)
    samples = struct.unpack(f"<{sample_count}h", pcm)
    mean_square = sum(sample * sample for sample in samples) / sample_count
    rms = math.sqrt(mean_square) / 32768.0
    dbfs = 20 * math.log10(max(rms, 1e-6))
    duration_ms = round(sample_count / sample_rate * 1000)
    return PcmStats(duration_ms=duration_ms, rms=rms, dbfs=dbfs)
