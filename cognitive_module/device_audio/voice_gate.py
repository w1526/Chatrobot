from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from cognitive_module.device_audio.intent import looks_addressed_to_assistant


class VoiceSessionState(str, Enum):
    STANDBY = "standby"
    LISTENING = "listening"


@dataclass(frozen=True, slots=True)
class VoiceGateConfig:
    min_duration_ms: int = 300
    min_rms: float = 0.01
    min_snr_db: float = 8.0
    speaker_threshold: float = 0.45
    speaker_soft_threshold: float = 0.25
    speaker_grace_ms: int = 12_000
    speaker_grace_segments: int = 2
    idle_timeout_ms: int = 90_000
    non_target_timeout_ms: int = 20_000


@dataclass(frozen=True, slots=True)
class VoiceFeatures:
    duration_ms: int
    rms: float
    snr_db: float
    embedding: tuple[float, ...]
    is_echo: bool = False


@dataclass(frozen=True, slots=True)
class VoiceDecision:
    accepted: bool
    reason: str
    state: VoiceSessionState
    send_to_asr: bool = False
    allow_interrupt: bool = False
    speaker_score: float | None = None
    semantic_addressed: bool = False


class VoiceSessionGate:
    def __init__(self, config: VoiceGateConfig | None = None):
        self.config = config or VoiceGateConfig()
        self.state = VoiceSessionState.STANDBY
        self.active_speaker: tuple[float, ...] | None = None
        self.last_activity_ms: int | None = None
        self.non_target_speech_ms = 0
        self.speaker_grace_until_ms: int | None = None
        self.speaker_grace_segments_remaining = 0

    def on_wake(self, features: VoiceFeatures, now_ms: int) -> VoiceDecision:
        if not _has_embedding(features.embedding):
            return self._decision(False, "missing_embedding")
        self.active_speaker = _normalize_embedding(features.embedding)
        self.state = VoiceSessionState.LISTENING
        self.last_activity_ms = now_ms
        self.non_target_speech_ms = 0
        self.speaker_grace_until_ms = now_ms + self.config.speaker_grace_ms
        self.speaker_grace_segments_remaining = self.config.speaker_grace_segments
        return self._decision(True, "wake_locked", send_to_asr=True, speaker_score=1.0)

    def handle_segment(
        self,
        features: VoiceFeatures,
        text: str,
        now_ms: int,
        *,
        tts_playing: bool = False,
        speaker_gate_enabled: bool = True,
    ) -> VoiceDecision:
        if self.state == VoiceSessionState.STANDBY or self.active_speaker is None:
            return self._decision(False, "standby")

        reject_reason = self._quality_reject_reason(features)
        if reject_reason is not None:
            return self._decision(False, reject_reason)

        speaker_score = cosine_similarity(self.active_speaker, features.embedding)
        speaker_grace = self._can_use_speaker_grace(speaker_score, now_ms)
        speaker_matches = speaker_score >= self.config.speaker_threshold
        semantic_addressed = looks_addressed_to_assistant(text, tts_playing=tts_playing)

        if speaker_gate_enabled and not speaker_matches and not speaker_grace:
            self.non_target_speech_ms += max(features.duration_ms, 0)
            if self._has_wake_grace_window(now_ms):
                self._consume_wake_grace_segment()
            if self.non_target_speech_ms >= self.config.non_target_timeout_ms:
                self.reset()
                return self._decision(False, "non_target_timeout", speaker_score=speaker_score)
            return self._decision(False, "speaker_reject", speaker_score=speaker_score)

        self.non_target_speech_ms = 0
        allow_interrupt = tts_playing and semantic_addressed

        if not semantic_addressed:
            return self._decision(
                False,
                "not_addressed",
                send_to_asr=True,
                speaker_score=speaker_score,
                semantic_addressed=False,
            )

        self.last_activity_ms = now_ms
        if speaker_gate_enabled:
            self._adapt_active_speaker(features.embedding)
            if speaker_grace:
                self._consume_wake_grace_segment()
        return self._decision(
            True,
            "interrupt" if allow_interrupt else "accepted",
            send_to_asr=True,
            allow_interrupt=allow_interrupt,
            speaker_score=speaker_score,
            semantic_addressed=True,
        )

    def check_timeouts(self, now_ms: int) -> VoiceDecision:
        if self.state == VoiceSessionState.STANDBY or self.last_activity_ms is None:
            return self._decision(False, "standby")
        if now_ms - self.last_activity_ms > self.config.idle_timeout_ms:
            self.reset()
            return self._decision(False, "idle_timeout")
        return self._decision(False, "active")

    def can_try_asr_for_speaker_score(
        self,
        speaker_score: float | None,
        now_ms: int,
        *,
        speaker_gate_enabled: bool = True,
    ) -> bool:
        if not speaker_gate_enabled or speaker_score is None:
            return True
        return speaker_score >= self.config.speaker_threshold or self._can_use_speaker_grace(
            speaker_score,
            now_ms,
        )

    def reset(self) -> None:
        self.state = VoiceSessionState.STANDBY
        self.active_speaker = None
        self.last_activity_ms = None
        self.non_target_speech_ms = 0
        self.speaker_grace_until_ms = None
        self.speaker_grace_segments_remaining = 0

    def _quality_reject_reason(self, features: VoiceFeatures) -> str | None:
        if features.duration_ms < self.config.min_duration_ms:
            return "too_short"
        if features.rms < self.config.min_rms:
            return "too_quiet"
        if features.snr_db < self.config.min_snr_db:
            return "low_snr"
        if features.is_echo:
            return "echo_reject"
        if not _has_embedding(features.embedding):
            return "missing_embedding"
        return None

    def _can_use_speaker_grace(self, speaker_score: float, now_ms: int) -> bool:
        return self._has_wake_grace_window(now_ms) and speaker_score >= self.config.speaker_soft_threshold

    def _has_wake_grace_window(self, now_ms: int) -> bool:
        return (
            self.speaker_grace_until_ms is not None
            and self.speaker_grace_segments_remaining > 0
            and now_ms <= self.speaker_grace_until_ms
        )

    def _consume_wake_grace_segment(self) -> None:
        if self.speaker_grace_segments_remaining > 0:
            self.speaker_grace_segments_remaining -= 1

    def _adapt_active_speaker(self, embedding: tuple[float, ...]) -> None:
        if not _has_embedding(embedding):
            return
        current = _normalize_embedding(embedding)
        if self.active_speaker is None:
            self.active_speaker = current
            return
        self.active_speaker = _normalize_embedding(
            tuple(0.85 * left + 0.15 * right for left, right in zip(self.active_speaker, current))
        )

    def _decision(
        self,
        accepted: bool,
        reason: str,
        *,
        send_to_asr: bool = False,
        allow_interrupt: bool = False,
        speaker_score: float | None = None,
        semantic_addressed: bool = False,
    ) -> VoiceDecision:
        return VoiceDecision(
            accepted=accepted,
            reason=reason,
            state=self.state,
            send_to_asr=send_to_asr,
            allow_interrupt=allow_interrupt,
            speaker_score=speaker_score,
            semantic_addressed=semantic_addressed,
        )


def _has_embedding(embedding: tuple[float, ...]) -> bool:
    return any(abs(value) > 1e-9 for value in embedding)


def _normalize_embedding(embedding: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in embedding))
    if norm == 0:
        return embedding
    return tuple(value / norm for value in embedding)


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
