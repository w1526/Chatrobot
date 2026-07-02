from pathlib import Path


DOC = Path("docs/音箱端声纹唤醒WebSocket对接说明.md")


def test_device_audio_integration_doc_exists_and_documents_contract():
    text = DOC.read_text(encoding="utf-8")

    assert "/ws/device/audio" in text
    assert "/api/device/audio/capabilities" in text
    assert "pcm_s16le" in text
    assert "16000" in text
    assert "640" in text
    assert "speaker_reject" in text
    assert "wake_hit" in text
    assert "不要在文档中写入 secretKey 的真实值" in text
