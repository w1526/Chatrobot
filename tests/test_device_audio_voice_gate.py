from cognitive_module.device_audio.voice_gate import (
    VoiceFeatures,
    VoiceSessionGate,
    VoiceSessionState,
)


ACTIVE = (1.0, 0.0, 0.0)
SAME = (0.99, 0.01, 0.0)
OTHER = (0.0, 1.0, 0.0)


def features(embedding=ACTIVE, *, duration_ms=900, rms=0.12, snr_db=18.0):
    return VoiceFeatures(
        duration_ms=duration_ms,
        rms=rms,
        snr_db=snr_db,
        embedding=embedding,
        is_echo=False,
    )


def test_wake_locks_current_speaker():
    gate = VoiceSessionGate()

    decision = gate.on_wake(features(ACTIVE), now_ms=0)

    assert decision.accepted is True
    assert decision.reason == "wake_locked"
    assert decision.speaker_score == 1.0
    assert gate.state == VoiceSessionState.LISTENING
    assert gate.active_speaker is not None


def test_non_wake_speaker_is_rejected_before_asr():
    gate = VoiceSessionGate()
    gate.on_wake(features(ACTIVE), now_ms=0)

    decision = gate.handle_segment(
        features(OTHER),
        "帮我打开灯",
        now_ms=13_000,
        tts_playing=False,
        speaker_gate_enabled=True,
    )

    assert decision.accepted is False
    assert decision.send_to_asr is False
    assert decision.reason == "speaker_reject"
    assert decision.speaker_score is not None
    assert decision.speaker_score < gate.config.speaker_threshold


def test_wake_speaker_can_barge_in():
    gate = VoiceSessionGate()
    gate.on_wake(features(ACTIVE), now_ms=0)

    decision = gate.handle_segment(
        features(SAME),
        "停一下",
        now_ms=1_000,
        tts_playing=True,
        speaker_gate_enabled=True,
    )

    assert decision.accepted is True
    assert decision.allow_interrupt is True
    assert decision.reason == "interrupt"


def test_different_speaker_cannot_barge_in():
    gate = VoiceSessionGate()
    gate.on_wake(features(ACTIVE), now_ms=0)

    decision = gate.handle_segment(
        features(OTHER),
        "停一下",
        now_ms=13_000,
        tts_playing=True,
        speaker_gate_enabled=True,
    )

    assert decision.accepted is False
    assert decision.allow_interrupt is False
    assert decision.reason == "speaker_reject"
