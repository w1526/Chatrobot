from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from cognitive_module.device_audio.features import pcm16_stats
from cognitive_module.device_audio.funasr_asr import FunASRStreamingASR
from cognitive_module.device_audio.funasr_vad import FunASRStreamingVAD
from cognitive_module.device_audio.intent import (
    contains_wake_word,
    is_exit_intent,
    is_only_stop_command,
    strip_wake_word,
)
from cognitive_module.device_audio.speaker import SpeakerVerifier, cosine_similarity
from cognitive_module.device_audio.target_speaker import TargetSpeechResult
from cognitive_module.device_audio.voice_gate import VoiceDecision, VoiceFeatures, VoiceSessionGate, VoiceSessionState
from cognitive_module.device_audio.wakeword import NullWakeDetector, WakeDetector


class StreamingVAD(Protocol):
    def accept_chunk(self, pcm: bytes, *, is_final: bool = False) -> list[str]:
        ...


class StreamingASR(Protocol):
    def new_stream(self):
        ...

    def accept_chunk(self, stream, pcm: bytes, *, is_final: bool = False) -> tuple[list[str], str]:
        ...


class SpeakerEmbeddingModel(Protocol):
    def extract_embedding(self, pcm: bytes) -> tuple[float, ...]:
        ...


class TargetSpeechExtractor(Protocol):
    def extract_target(
        self,
        pcm: bytes,
        *,
        target_embedding: tuple[float, ...],
        speaker: SpeakerEmbeddingModel,
        sample_rate: int,
        raw_speaker_score: float | None = None,
    ) -> TargetSpeechResult:
        ...


class CommandSubmitter(Protocol):
    async def submit(self, text: str, *, interrupt: bool = False, utterance_id: str | None = None) -> None:
        ...

    async def submit_fixed_reply(self, text: str, *, utterance_id: str | None = None, reason: str = "") -> None:
        ...

    async def cancel(self, reason: str) -> None:
        ...

    async def publish(self, event: dict[str, Any]) -> None:
        ...


class NullTargetExtractor:
    def extract_target(
        self,
        pcm: bytes,
        *,
        target_embedding: tuple[float, ...],
        speaker: SpeakerEmbeddingModel,
        sample_rate: int,
        raw_speaker_score: float | None = None,
    ) -> TargetSpeechResult:
        return TargetSpeechResult(
            pcm=pcm,
            used=False,
            reason="target_extractor_disabled",
            speaker_score=raw_speaker_score,
            source_count=0,
        )


@dataclass(slots=True)
class AudioSessionEngine:
    submitter: CommandSubmitter
    voice_gate: VoiceSessionGate
    vad: StreamingVAD = field(default_factory=lambda: LazyVAD())
    asr: StreamingASR = field(default_factory=lambda: LazyASR())
    speaker: SpeakerEmbeddingModel = field(default_factory=lambda: LazySpeaker())
    target_extractor: TargetSpeechExtractor = field(default_factory=NullTargetExtractor)
    wake_detector: WakeDetector = field(default_factory=NullWakeDetector)
    wake_word: str = "小伴小伴"
    sample_rate: int = 16_000
    vad_chunk_ms: int = 200
    pre_speech_ms: int = 300
    final_tail_silence_ms: int = 240
    silence_fallback_ms: int = 900
    silence_rms_threshold: float = 0.006
    target_speaker_window_ms: int = 600
    target_speaker_end_timeout_ms: int = 900
    target_speaker_trailing_pad_ms: int = 200
    default_snr_db: float = 18.0
    _vad_buffer: bytearray = field(default_factory=bytearray, init=False)
    _pre_speech_buffer: bytearray = field(default_factory=bytearray, init=False)
    _utterance_buffer: bytearray = field(default_factory=bytearray, init=False)
    _target_speaker_buffer: bytearray = field(default_factory=bytearray, init=False)
    _speech_silence_ms: int = field(default=0, init=False)
    _target_speaker_absent_ms: int = field(default=0, init=False)
    _target_speaker_cutoff_ms: int | None = field(default=None, init=False)
    _target_speaker_seen: bool = field(default=False, init=False)
    _target_speaker_last_score: float | None = field(default=None, init=False)
    _current_utterance_id: str | None = field(default=None, init=False)
    _in_speech: bool = field(default=False, init=False)
    _wake_detected_keyword: str | None = field(default=None, init=False)
    _recent_diagnostics: list[dict[str, Any]] = field(default_factory=list, init=False)

    async def process_pcm16(
        self,
        frame: bytes,
        *,
        now_ms: int | None = None,
        tts_playing: bool = False,
        speaker_gate_enabled: bool = True,
    ) -> None:
        self._vad_buffer.extend(frame)
        now = now_ms if now_ms is not None else current_now_ms()
        await self.check_timeouts(now_ms=now)
        chunk_bytes = self._vad_chunk_samples * 2
        while len(self._vad_buffer) >= chunk_bytes:
            chunk = bytes(self._vad_buffer[:chunk_bytes])
            del self._vad_buffer[:chunk_bytes]
            await self._process_vad_chunk(
                chunk,
                now_ms=now,
                tts_playing=tts_playing,
                speaker_gate_enabled=speaker_gate_enabled,
            )

    def reset_stream(self) -> None:
        self._vad_buffer.clear()
        self._pre_speech_buffer.clear()
        self._utterance_buffer.clear()
        self._reset_target_speaker_tracking()
        self._speech_silence_ms = 0
        self._current_utterance_id = None
        self._in_speech = False
        self._wake_detected_keyword = None
        for component in (self.vad, self.asr, self.wake_detector, self.target_extractor):
            if hasattr(component, "reset"):
                component.reset()

    def recent_diagnostics(self, *, limit: int = 10) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return [dict(item) for item in self._recent_diagnostics[-limit:]]

    async def check_timeouts(self, *, now_ms: int | None = None) -> VoiceDecision:
        decision = self.voice_gate.check_timeouts(now_ms if now_ms is not None else current_now_ms())
        if decision.reason.endswith("timeout"):
            await self._publish("session_timeout", payload=_decision_payload(decision))
        return decision

    @property
    def _vad_chunk_samples(self) -> int:
        return round(self.sample_rate * self.vad_chunk_ms / 1000)

    async def _process_vad_chunk(
        self,
        chunk: bytes,
        *,
        now_ms: int,
        tts_playing: bool,
        speaker_gate_enabled: bool,
    ) -> None:
        if self.voice_gate.state == VoiceSessionState.STANDBY:
            keyword = self.wake_detector.accept_pcm16(chunk)
            if keyword and self._wake_detected_keyword is None:
                self._wake_detected_keyword = keyword
                await self._publish(
                    "wake_hit",
                    payload={"keyword": keyword, "source": "kws", "state": "enrolling"},
                    ts_ms=now_ms,
                )

        vad_events = self.vad.accept_chunk(chunk, is_final=False)
        if not vad_events:
            if not self._in_speech:
                self._remember_pre_speech(chunk)
            return

        if "speech_start" in vad_events and not self._in_speech:
            await self._start_utterance(now_ms=now_ms, initial_pcm=bytes(self._pre_speech_buffer))

        if self._in_speech:
            self._utterance_buffer.extend(chunk)
            await self._publish("speech_chunk", payload={"duration_ms": self.vad_chunk_ms})
            target_speaker_timed_out = (
                False
                if "speech_end" in vad_events
                else self._update_target_speaker_activity(
                    chunk,
                    speaker_gate_enabled=speaker_gate_enabled,
                )
            )
        else:
            target_speaker_timed_out = False

        if "speech_end" in vad_events and self._in_speech:
            await self._publish("speech_end")
            await self._finish_utterance(
                now_ms=now_ms,
                tts_playing=tts_playing,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            self._pre_speech_buffer.clear()
        elif self._in_speech and target_speaker_timed_out:
            await self._publish("speech_end", payload=self._target_speaker_timeout_payload())
            await self._finish_utterance(
                now_ms=now_ms,
                tts_playing=tts_playing,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            self._pre_speech_buffer.clear()
        elif self._in_speech and self._should_force_speech_end(chunk):
            await self._publish("speech_end", payload={"source": "silence_fallback"})
            await self._finish_utterance(
                now_ms=now_ms,
                tts_playing=tts_playing,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            self._pre_speech_buffer.clear()
        elif not self._in_speech:
            self._remember_pre_speech(chunk)

    async def _start_utterance(self, *, now_ms: int, initial_pcm: bytes = b"") -> None:
        self._in_speech = True
        self._utterance_buffer.clear()
        self._reset_target_speaker_tracking()
        self._speech_silence_ms = 0
        if initial_pcm:
            self._utterance_buffer.extend(initial_pcm)
        self._pre_speech_buffer.clear()
        self._current_utterance_id = uuid.uuid4().hex
        await self._publish("speech_start", ts_ms=now_ms)

    async def _finish_utterance(
        self,
        *,
        now_ms: int,
        tts_playing: bool,
        speaker_gate_enabled: bool,
    ) -> None:
        utterance_id = self._current_utterance_id
        pcm = self._trim_to_target_speaker(bytes(self._utterance_buffer))
        self._in_speech = False
        self._current_utterance_id = None
        self._utterance_buffer.clear()
        self._reset_target_speaker_tracking()
        self._speech_silence_ms = 0
        if not pcm:
            return
        if self.voice_gate.state == VoiceSessionState.STANDBY:
            await self._handle_standby_utterance(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            return
        await self._handle_session_utterance(
            pcm,
            utterance_id=utterance_id,
            now_ms=now_ms,
            tts_playing=tts_playing,
            speaker_gate_enabled=speaker_gate_enabled,
        )

    async def _handle_standby_utterance(
        self,
        pcm: bytes,
        *,
        utterance_id: str | None,
        now_ms: int,
        speaker_gate_enabled: bool,
    ) -> None:
        text = self._recognize_final(pcm)
        wake_detected = self._wake_detected_keyword is not None or contains_wake_word(text, self.wake_word)
        if not wake_detected:
            await self._publish(
                "speaker_reject",
                utterance_id=utterance_id,
                payload={
                    "accepted": False,
                    "reason": "wake_not_detected",
                    "state": self.voice_gate.state.value,
                    "text": text,
                },
            )
            self._record_diagnostic(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                asr_text=text,
                accepted=False,
                decision_reason="wake_not_detected",
                speaker_gate_enabled=False,
            )
            self._wake_detected_keyword = None
            return

        features = self._features_for_pcm(pcm)
        decision = self.voice_gate.on_wake(features, now_ms=now_ms)
        if self._wake_detected_keyword is None:
            await self._publish(
                "wake_hit",
                utterance_id=utterance_id,
                payload={
                    "keyword": self.wake_word,
                    "source": "asr",
                    "reason": decision.reason,
                    "state": decision.state.value,
                },
            )
        await self._publish_decision(decision, text=text, utterance_id=utterance_id)

        command_text = strip_wake_word(text, self.wake_word) if contains_wake_word(text, self.wake_word) else text.strip()
        self._wake_detected_keyword = None
        if command_text:
            await self._publish("asr_final", utterance_id=utterance_id, payload={"text": command_text})
            command_decision = self.voice_gate.handle_segment(
                features,
                command_text,
                now_ms=now_ms,
                tts_playing=False,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            await self._publish_decision(command_decision, text=command_text, utterance_id=utterance_id)
            self._record_diagnostic(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                asr_text=command_text,
                accepted=command_decision.accepted,
                decision_reason=command_decision.reason,
                speaker_gate_enabled=speaker_gate_enabled,
                speaker_score=command_decision.speaker_score,
            )
            if command_decision.accepted:
                await self.submitter.submit(command_text, interrupt=False, utterance_id=utterance_id)
        else:
            await self._publish(
                "wake_ack",
                utterance_id=utterance_id,
                payload={
                    "text": "我在",
                    "reason": "wake_word_only",
                    "state": self.voice_gate.state.value,
                },
            )
            self._record_diagnostic(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                asr_text=text,
                accepted=decision.accepted,
                decision_reason=decision.reason,
                speaker_gate_enabled=speaker_gate_enabled,
                speaker_score=decision.speaker_score,
            )
            await self.submitter.submit_fixed_reply("我在", utterance_id=utterance_id, reason="wake_word_only")

    async def _handle_session_utterance(
        self,
        pcm: bytes,
        *,
        utterance_id: str | None,
        now_ms: int,
        tts_playing: bool,
        speaker_gate_enabled: bool,
    ) -> None:
        features = self._features_for_pcm(pcm)
        speaker_score = self._speaker_score(features.embedding)
        target_result = self._extract_target_pcm(
            pcm,
            raw_speaker_score=speaker_score,
            speaker_gate_enabled=speaker_gate_enabled,
        )
        if target_result.used:
            pcm = target_result.pcm
            features = self._features_for_pcm(pcm)
            speaker_score = self._speaker_score(features.embedding)

        if not self.voice_gate.can_try_asr_for_speaker_score(
            speaker_score,
            now_ms,
            speaker_gate_enabled=speaker_gate_enabled,
        ):
            reject = self.voice_gate.handle_segment(
                features,
                "",
                now_ms=now_ms,
                tts_playing=tts_playing,
                speaker_gate_enabled=speaker_gate_enabled,
            )
            await self._publish_decision(reject, text="", utterance_id=utterance_id)
            self._record_diagnostic(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                asr_text="",
                accepted=reject.accepted,
                decision_reason=reject.reason,
                speaker_gate_enabled=speaker_gate_enabled,
                speaker_score=reject.speaker_score,
                target_extraction=target_result,
            )
            return

        text = self._recognize_final(pcm)
        if not text:
            self._record_diagnostic(
                pcm,
                utterance_id=utterance_id,
                now_ms=now_ms,
                asr_text="",
                accepted=False,
                decision_reason="empty_asr",
                speaker_gate_enabled=speaker_gate_enabled,
                speaker_score=speaker_score,
                target_extraction=target_result,
            )
            return
        await self._publish("asr_final", utterance_id=utterance_id, payload={"text": text})

        if is_exit_intent(text):
            self.voice_gate.reset()
            await self._publish(
                "session_timeout",
                utterance_id=utterance_id,
                payload={"reason": "user_exit", "state": self.voice_gate.state.value, "text": text},
            )
            return

        decision = self.voice_gate.handle_segment(
            features,
            text,
            now_ms=now_ms,
            tts_playing=tts_playing,
            speaker_gate_enabled=speaker_gate_enabled,
        )
        await self._publish_decision(decision, text=text, utterance_id=utterance_id)
        self._record_diagnostic(
            pcm,
            utterance_id=utterance_id,
            now_ms=now_ms,
            asr_text=text,
            accepted=decision.accepted,
            decision_reason=decision.reason,
            speaker_gate_enabled=speaker_gate_enabled,
            speaker_score=decision.speaker_score,
            target_extraction=target_result,
        )

        if decision.allow_interrupt:
            await self.submitter.cancel("voice_interrupt")
            if is_only_stop_command(text):
                return
        if decision.accepted:
            await self.submitter.submit(text, interrupt=decision.allow_interrupt, utterance_id=utterance_id)

    def _features_for_pcm(self, pcm: bytes) -> VoiceFeatures:
        stats = pcm16_stats(pcm, sample_rate=self.sample_rate)
        embedding = self.speaker.extract_embedding(pcm)
        return VoiceFeatures(
            duration_ms=stats.duration_ms,
            rms=stats.rms,
            snr_db=self.default_snr_db,
            embedding=embedding,
            is_echo=False,
        )

    def _recognize_final(self, pcm: bytes) -> str:
        stream = self.asr.new_stream()
        pcm_for_asr = _append_tail_silence(
            pcm,
            sample_rate=self.sample_rate,
            tail_ms=self.final_tail_silence_ms,
        )
        _deltas, text = self.asr.accept_chunk(stream, pcm_for_asr, is_final=True)
        return text.strip()

    def _extract_target_pcm(
        self,
        pcm: bytes,
        *,
        raw_speaker_score: float | None,
        speaker_gate_enabled: bool,
    ) -> TargetSpeechResult:
        target_embedding = self.voice_gate.active_speaker
        if not speaker_gate_enabled or target_embedding is None:
            return TargetSpeechResult(
                pcm=pcm,
                used=False,
                reason="speaker_gate_disabled" if not speaker_gate_enabled else "missing_active_speaker",
                speaker_score=raw_speaker_score,
                source_count=0,
            )
        return self.target_extractor.extract_target(
            pcm,
            target_embedding=target_embedding,
            speaker=self.speaker,
            sample_rate=self.sample_rate,
            raw_speaker_score=raw_speaker_score,
        )

    def _remember_pre_speech(self, chunk: bytes) -> None:
        self._pre_speech_buffer.extend(chunk)
        max_bytes = round(self.sample_rate * self.pre_speech_ms / 1000) * 2
        if max_bytes <= 0:
            self._pre_speech_buffer.clear()
            return
        overflow = len(self._pre_speech_buffer) - max_bytes
        if overflow > 0:
            del self._pre_speech_buffer[:overflow]

    def _should_force_speech_end(self, chunk: bytes) -> bool:
        if self.silence_fallback_ms <= 0:
            return False
        stats = pcm16_stats(chunk, sample_rate=self.sample_rate)
        if stats.rms <= self.silence_rms_threshold:
            self._speech_silence_ms += self.vad_chunk_ms
        else:
            self._speech_silence_ms = 0
        return self._speech_silence_ms >= self.silence_fallback_ms

    def _update_target_speaker_activity(self, chunk: bytes, *, speaker_gate_enabled: bool) -> bool:
        if not self._target_speaker_tracking_enabled(speaker_gate_enabled=speaker_gate_enabled):
            return False
        window_bytes = round(self.sample_rate * self.target_speaker_window_ms / 1000) * 2
        if window_bytes <= 0:
            return False

        self._target_speaker_buffer.extend(chunk)
        overflow = len(self._target_speaker_buffer) - window_bytes
        if overflow > 0:
            del self._target_speaker_buffer[:overflow]
        if len(self._target_speaker_buffer) < window_bytes:
            return False

        embedding = self.speaker.extract_embedding(bytes(self._target_speaker_buffer))
        speaker_score = self._speaker_score(embedding)
        self._target_speaker_last_score = speaker_score
        if speaker_score is not None and speaker_score >= self.voice_gate.config.speaker_threshold:
            self._target_speaker_absent_ms = 0
            self._target_speaker_seen = True
            self._target_speaker_cutoff_ms = self._current_utterance_duration_ms()
            return False

        self._target_speaker_absent_ms += self.vad_chunk_ms
        return self._target_speaker_absent_ms >= self.target_speaker_end_timeout_ms

    def _target_speaker_tracking_enabled(self, *, speaker_gate_enabled: bool) -> bool:
        return (
            speaker_gate_enabled
            and self.target_speaker_end_timeout_ms > 0
            and self.target_speaker_window_ms > 0
            and self.voice_gate.state == VoiceSessionState.LISTENING
            and self.voice_gate.active_speaker is not None
        )

    def _target_speaker_timeout_payload(self) -> dict[str, Any]:
        return {
            "source": "target_speaker_timeout",
            "target_absent_ms": self._target_speaker_absent_ms,
            "target_cutoff_ms": self._target_speaker_cutoff_ms,
            "speaker_score": self._target_speaker_last_score,
        }

    def _current_utterance_duration_ms(self) -> int:
        sample_count = len(self._utterance_buffer) // 2
        return round(sample_count / self.sample_rate * 1000)

    def _trim_to_target_speaker(self, pcm: bytes) -> bytes:
        if not self._target_speaker_seen or self._target_speaker_cutoff_ms is None:
            return pcm
        cutoff_ms = max(0, self._target_speaker_cutoff_ms + self.target_speaker_trailing_pad_ms)
        cutoff_bytes = round(self.sample_rate * cutoff_ms / 1000) * 2
        return pcm[: min(len(pcm), cutoff_bytes)]

    def _reset_target_speaker_tracking(self) -> None:
        self._target_speaker_buffer.clear()
        self._target_speaker_absent_ms = 0
        self._target_speaker_cutoff_ms = None
        self._target_speaker_seen = False
        self._target_speaker_last_score = None

    def _record_diagnostic(
        self,
        pcm: bytes,
        *,
        utterance_id: str | None,
        now_ms: int,
        asr_text: str,
        accepted: bool,
        decision_reason: str,
        speaker_gate_enabled: bool,
        speaker_score: float | None = None,
        target_extraction: TargetSpeechResult | None = None,
    ) -> None:
        stats = pcm16_stats(pcm, sample_rate=self.sample_rate)
        self._recent_diagnostics.append(
            {
                "utterance_id": utterance_id,
                "ts_ms": now_ms,
                "sample_rate": self.sample_rate,
                "duration_ms": stats.duration_ms,
                "rms": stats.rms,
                "dbfs": stats.dbfs,
                "byte_count": len(pcm),
                "asr_text": asr_text,
                "accepted": accepted,
                "decision_reason": decision_reason,
                "speaker_gate_enabled": speaker_gate_enabled,
                "speaker_score": speaker_score,
                "target_extraction": _target_extraction_payload(target_extraction),
                "voice_state": self.voice_gate.state.value,
            }
        )
        del self._recent_diagnostics[:-10]

    def _speaker_score(self, embedding: tuple[float, ...]) -> float | None:
        if self.voice_gate.active_speaker is None:
            return None
        return cosine_similarity(self.voice_gate.active_speaker, embedding)

    async def _publish_decision(
        self,
        decision: VoiceDecision,
        *,
        text: str,
        utterance_id: str | None,
    ) -> None:
        event_type = "speaker_pass" if decision.accepted else "speaker_reject"
        if decision.reason in {"wake_locked", "not_addressed"}:
            event_type = "speaker_pass"
        await self._publish(
            event_type,
            utterance_id=utterance_id,
            payload={**_decision_payload(decision), "text": text},
        )

    async def _publish(
        self,
        event_type: str,
        *,
        utterance_id: str | None = None,
        payload: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> None:
        await self.submitter.publish(
            {
                "type": event_type,
                "utterance_id": utterance_id if utterance_id is not None else self._current_utterance_id,
                "payload": payload or {},
                "ts_ms": ts_ms if ts_ms is not None else current_now_ms(),
            }
        )


class LazyVAD:
    def __init__(self) -> None:
        self._impl: FunASRStreamingVAD | None = None
        self.last_error = ""

    def accept_chunk(self, pcm: bytes, *, is_final: bool = False) -> list[str]:
        if self._impl is None:
            try:
                self._impl = FunASRStreamingVAD()
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return []
        return self._impl.accept_chunk(pcm, is_final=is_final)

    def reset(self) -> None:
        self._impl = None


class LazyASR:
    def __init__(self) -> None:
        self._impl: FunASRStreamingASR | None = None
        self.last_error = ""

    def new_stream(self):
        if self._impl is None:
            try:
                self._impl = FunASRStreamingASR()
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return {}
        return self._impl.new_stream()

    def accept_chunk(self, stream, pcm: bytes, *, is_final: bool = False) -> tuple[list[str], str]:
        if self._impl is None:
            return [], ""
        return self._impl.accept_chunk(stream, pcm, is_final=is_final)

    def reset(self) -> None:
        self._impl = None


class LazySpeaker:
    def __init__(self) -> None:
        self._impl: SpeakerVerifier | None = None
        self.last_error = ""

    def extract_embedding(self, pcm: bytes) -> tuple[float, ...]:
        if self._impl is None:
            try:
                self._impl = SpeakerVerifier()
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                return ()
        return self._impl.extract_embedding(pcm)


def _decision_payload(decision: VoiceDecision) -> dict[str, Any]:
    return {
        "accepted": decision.accepted,
        "reason": decision.reason,
        "state": decision.state.value,
        "send_to_asr": decision.send_to_asr,
        "allow_interrupt": decision.allow_interrupt,
        "speaker_score": decision.speaker_score,
        "semantic_addressed": decision.semantic_addressed,
    }


def _target_extraction_payload(result: TargetSpeechResult | None) -> dict[str, Any]:
    if result is None:
        return {
            "used": False,
            "reason": "not_attempted",
            "speaker_score": None,
            "source_count": 0,
        }
    return {
        "used": result.used,
        "reason": result.reason,
        "speaker_score": result.speaker_score,
        "source_count": result.source_count,
    }


def _append_tail_silence(pcm: bytes, *, sample_rate: int, tail_ms: int) -> bytes:
    if tail_ms <= 0:
        return pcm
    return pcm + (b"\x00\x00" * round(sample_rate * tail_ms / 1000))


def current_now_ms() -> int:
    return int(time.time() * 1000)
