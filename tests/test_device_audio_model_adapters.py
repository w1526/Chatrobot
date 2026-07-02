from cognitive_module.device_audio.funasr_vad import interpret_vad_segments
from cognitive_module.device_audio.speaker import SpeakerVerifier, cosine_similarity


class FakeEmbeddingModel:
    def generate(self, input):
        return [{"spk_embedding": [[1.0, 0.0, 0.0]]}]


def test_vad_segments_map_to_events():
    assert interpret_vad_segments([[0, -1]]) == ["speech_start"]
    assert interpret_vad_segments([[-1, 800]]) == ["speech_end"]
    assert interpret_vad_segments([]) == ["speech_chunk"]


def test_speaker_verifier_extracts_embedding():
    verifier = SpeakerVerifier(model_factory=lambda **kwargs: FakeEmbeddingModel())

    embedding = verifier.extract_embedding(b"pcm")

    assert embedding == (1.0, 0.0, 0.0)


def test_cosine_similarity_handles_basic_vectors():
    assert cosine_similarity((1.0, 0.0), (1.0, 0.0)) == 1.0
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == 0.0
