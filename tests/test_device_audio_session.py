import asyncio

from cognitive_module.device_audio.session import AudioSessionEngine
from cognitive_module.device_audio.target_speaker import TargetSpeechResult
from cognitive_module.device_audio.voice_gate import VoiceFeatures, VoiceSessionGate


ACTIVE = (1.0, 0.0, 0.0)
SAME = (0.99, 0.01, 0.0)
OTHER = (0.0, 1.0, 0.0)


class ScriptedVAD:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def accept_chunk(self, pcm, *, is_final=False):
        return self.chunks.pop(0) if self.chunks else []


class ScriptedASR:
    def __init__(self, finals):
        self.finals = list(finals)
        self.calls = 0
        self.final_pcms = []

    def new_stream(self):
        return {}

    def accept_chunk(self, stream, pcm, *, is_final=False):
        self.calls += 1
        if is_final:
            self.final_pcms.append(pcm)
        text = self.finals.pop(0) if is_final else ""
        return [text] if text else [], text


class ScriptedSpeaker:
    def __init__(self, embeddings):
        self.embeddings = list(embeddings)

    def extract_embedding(self, pcm):
        return self.embeddings.pop(0)


class ScriptedWake:
    def __init__(self, hits):
        self.hits = list(hits)

    def accept_pcm16(self, pcm):
        return self.hits.pop(0) if self.hits else None


class NullTargetExtractor:
    def extract_target(self, pcm, *, target_embedding, speaker, sample_rate, raw_speaker_score=None):
        return TargetSpeechResult(
            pcm=pcm,
            used=False,
            reason="disabled",
            speaker_score=raw_speaker_score,
            source_count=0,
        )


class RecordingSubmitter:
    def __init__(self):
        self.submitted = []
        self.fixed_replies = []
        self.cancelled = []
        self.events = []

    async def submit(self, text, *, interrupt=False, utterance_id=None):
        self.submitted.append((text, interrupt, utterance_id))

    async def submit_fixed_reply(self, text, *, utterance_id=None, reason=""):
        self.fixed_replies.append((text, utterance_id, reason))

    async def cancel(self, reason):
        self.cancelled.append(reason)

    async def publish(self, event):
        self.events.append(event)


def pcm_chunk(value=1000):
    return value.to_bytes(2, "little", signed=True) * 3200


def speech_script():
    return [["speech_start"], ["speech_chunk"], ["speech_end"]]


def test_inline_wake_command_submits_text():
    asyncio.run(_inline_wake_command_submits_text())


async def _inline_wake_command_submits_text():
    submitter = RecordingSubmitter()
    engine = AudioSessionEngine(
        submitter=submitter,
        voice_gate=VoiceSessionGate(),
        vad=ScriptedVAD(speech_script()),
        asr=ScriptedASR(["小伴小伴，帮我查天气"]),
        speaker=ScriptedSpeaker([ACTIVE]),
        wake_detector=ScriptedWake([]),
        target_extractor=NullTargetExtractor(),
        final_tail_silence_ms=0,
    )

    for idx in range(3):
        await engine.process_pcm16(pcm_chunk(), now_ms=idx * 200)

    assert submitter.submitted == [("帮我查天气", False, submitter.submitted[0][2])]


def test_wake_word_only_replies_without_submitting_chat():
    asyncio.run(_wake_word_only_replies_without_submitting_chat())


async def _wake_word_only_replies_without_submitting_chat():
    submitter = RecordingSubmitter()
    engine = AudioSessionEngine(
        submitter=submitter,
        voice_gate=VoiceSessionGate(),
        vad=ScriptedVAD(speech_script()),
        asr=ScriptedASR(["小伴小伴"]),
        speaker=ScriptedSpeaker([ACTIVE]),
        wake_detector=ScriptedWake([]),
        target_extractor=NullTargetExtractor(),
        final_tail_silence_ms=0,
    )

    for idx in range(3):
        await engine.process_pcm16(pcm_chunk(), now_ms=idx * 200)

    assert submitter.submitted == []
    assert submitter.fixed_replies == [("我在", submitter.fixed_replies[0][1], "wake_word_only")]
    assert any(event["type"] == "wake_ack" for event in submitter.events)


def test_non_target_speaker_rejects_before_asr():
    asyncio.run(_non_target_speaker_rejects_before_asr())


async def _non_target_speaker_rejects_before_asr():
    submitter = RecordingSubmitter()
    gate = VoiceSessionGate()
    gate.on_wake(
        VoiceFeatures(duration_ms=900, rms=0.12, snr_db=18.0, embedding=ACTIVE),
        now_ms=0,
    )
    asr = ScriptedASR(["帮我打开灯"])
    engine = AudioSessionEngine(
        submitter=submitter,
        voice_gate=gate,
        vad=ScriptedVAD(speech_script()),
        asr=asr,
        speaker=ScriptedSpeaker([OTHER]),
        wake_detector=ScriptedWake([]),
        target_extractor=NullTargetExtractor(),
        final_tail_silence_ms=0,
    )

    for idx in range(3):
        await engine.process_pcm16(pcm_chunk(), now_ms=13_000 + idx * 200)

    assert asr.calls == 0
    assert submitter.submitted == []
    assert any(event["type"] == "speaker_reject" for event in submitter.events)


def test_target_speaker_timeout_finishes_before_other_speaker_keeps_talking():
    asyncio.run(_target_speaker_timeout_finishes_before_other_speaker_keeps_talking())


async def _target_speaker_timeout_finishes_before_other_speaker_keeps_talking():
    submitter = RecordingSubmitter()
    gate = VoiceSessionGate()
    gate.on_wake(
        VoiceFeatures(duration_ms=900, rms=0.12, snr_db=18.0, embedding=ACTIVE),
        now_ms=0,
    )
    asr = ScriptedASR(["帮我打开灯"])
    engine = AudioSessionEngine(
        submitter=submitter,
        voice_gate=gate,
        vad=ScriptedVAD([["speech_start"], ["speech_chunk"], ["speech_chunk"]] + [["speech_chunk"]] * 8),
        asr=asr,
        speaker=ScriptedSpeaker([ACTIVE, OTHER, OTHER, OTHER, OTHER, OTHER, ACTIVE]),
        wake_detector=ScriptedWake([]),
        target_extractor=NullTargetExtractor(),
        final_tail_silence_ms=0,
        target_speaker_trailing_pad_ms=0,
    )

    owner_chunk = pcm_chunk(1000)
    other_chunk = pcm_chunk(2000)
    for idx, chunk in enumerate([owner_chunk, owner_chunk, owner_chunk, other_chunk, other_chunk, other_chunk, other_chunk, other_chunk]):
        await engine.process_pcm16(chunk, now_ms=13_000 + idx * 200)

    assert asr.calls == 1
    assert asr.final_pcms == [owner_chunk * 3]
    assert submitter.submitted == [("帮我打开灯", False, submitter.submitted[0][2])]
    assert any(
        event["type"] == "speech_end" and event["payload"].get("source") == "target_speaker_timeout"
        for event in submitter.events
    )
