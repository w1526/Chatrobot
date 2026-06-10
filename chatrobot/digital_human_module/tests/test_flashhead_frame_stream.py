from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import vision_server as vision


def test_default_stream_mode_prefers_flashhead_frame_stream():
    assert vision.DIGITAL_HUMAN_STREAM_MODE == "flashhead_frames"
    assert vision._flashhead_frame_stream_ready() is True


class _FakeVideo:
    def __init__(self, frames):
        self.frames = np.asarray(frames, dtype=np.uint8)

    def __getitem__(self, item):
        return _FakeVideo(self.frames[item])

    def cpu(self):
        return self

    def numpy(self):
        return self.frames


def _install_flashhead_session(monkeypatch, tmp_path):
    session_id = "u1_turn0001"
    monkeypatch.setattr(vision, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "flashhead_frames")
    session_dir = tmp_path / "flashhead_sessions" / session_id
    session_dir.mkdir(parents=True)
    audio_path = session_dir / "audio.wav"
    audio_path.write_bytes(b"fake wav")

    vision._FLASHHEAD_SESSIONS.clear()
    vision._FLASHHEAD_SESSIONS[session_id] = {
        "session_id": session_id,
        "status": "active",
        "pipeline": object(),
        "sample_rate": 1000,
        "tgt_fps": 2,
        "speech_slice_len": 2,
        "motion_frames_num": 0,
        "audio_start_idx": 0,
        "audio_end_idx": 1,
        "audio_dq": deque([0.0, 0.0], maxlen=2),
        "chunks": {},
        "audio_paths": [],
        "video_paths": [],
    }
    monkeypatch.setitem(
        sys.modules,
        "librosa",
        SimpleNamespace(load=lambda path, sr, mono: (np.array([0.1, 0.2], dtype=np.float32), sr)),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    return session_id, audio_path


def test_component_status_exposes_flashhead_frame_stream_contract(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "flashhead_frames")

    status = vision._component_status()

    assert status["stream_mode"] == "flashhead_frames"
    assert status["frame_stream_ready"] is True
    removed_ready_key = "live" + "talking_url_ready"
    removed_transport_key = "web" + "rtc_ready"
    removed_model_key = "live" + "talking_musetalk"
    assert removed_ready_key not in status
    assert removed_transport_key not in status
    assert removed_model_key not in status["models"]
    assert status["models"]["soulx_flashhead_2d"]["frame_stream_ready"] is True


def test_flashhead_session_chunk_pushes_jpeg_frames_before_mp4_fallback(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    events = []
    save_calls = []

    monkeypatch.setattr(vision, "_push_stream_event", lambda sid, event: events.append((sid, event)))
    monkeypatch.setattr(vision, "_encode_flashhead_frame_jpeg", lambda frame: b"jpeg-frame")
    monkeypatch.setattr(vision, "_flashhead_cuda_sync", lambda torch_mod: None)
    monkeypatch.setattr(vision, "_flashhead_restore_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(vision, "_flashhead_capture_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(
        vision,
        "_flashhead_api",
        lambda: {
            "get_audio_embedding": lambda pipeline, audio_array, start, end: object(),
            "run_pipeline": lambda pipeline, embedding: _FakeVideo(
                [
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    np.ones((4, 4, 3), dtype=np.uint8) * 255,
                ]
            ),
            "save_video": lambda frames, output, audio, fps: save_calls.append((frames, output, audio, fps)) or Path(output).write_bytes(b"mp4"),
        },
    )

    result = vision._run_flashhead_session_chunk(
        vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0, audio_path=str(audio_path), turn_id=7),
        audio_path,
    )

    frame_events = [event for _, event in events if event.get("type") == "frame"]
    assert result["ok"] is True
    assert result["video_chunk_url"].endswith("/chunk_0000.mp4")
    assert len(frame_events) == 2
    assert save_calls, "mp4 fallback should still be generated"
    assert frame_events[0]["stream_mode"] == "flashhead_frames"
    assert frame_events[0]["mode"] == "soulx_flashhead_2d"
    assert frame_events[0]["session_id"] == session_id
    assert frame_events[0]["flashhead_session_id"] == session_id
    assert frame_events[0]["turn_id"] == 7
    assert frame_events[0]["chunk_index"] == 0
    assert frame_events[0]["frame_index"] == 0
    assert frame_events[0]["fps"] == 2
    assert frame_events[0]["mime"] == "image/jpeg"
    assert frame_events[0]["data"]


def test_flashhead_frame_encode_failure_keeps_mp4_chunk_success(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    events = []

    def raise_encode_error(frame):
        raise RuntimeError("jpeg failed")

    monkeypatch.setattr(vision, "_push_stream_event", lambda sid, event: events.append((sid, event)))
    monkeypatch.setattr(vision, "_encode_flashhead_frame_jpeg", raise_encode_error)
    monkeypatch.setattr(vision, "_flashhead_cuda_sync", lambda torch_mod: None)
    monkeypatch.setattr(vision, "_flashhead_restore_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(vision, "_flashhead_capture_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(
        vision,
        "_flashhead_api",
        lambda: {
            "get_audio_embedding": lambda pipeline, audio_array, start, end: object(),
            "run_pipeline": lambda pipeline, embedding: _FakeVideo([np.zeros((4, 4, 3), dtype=np.uint8)]),
            "save_video": lambda frames, output, audio, fps: Path(output).write_bytes(b"mp4"),
        },
    )

    result = vision._run_flashhead_session_chunk(
        vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0, audio_path=str(audio_path)),
        audio_path,
    )

    assert result["ok"] is True
    assert result["status"] == "success"
    assert any(event.get("type") == "warning" and "jpeg failed" in event.get("message", "") for _, event in events)
