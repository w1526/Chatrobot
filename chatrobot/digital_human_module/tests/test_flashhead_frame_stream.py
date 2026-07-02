from collections import deque
from concurrent.futures import ThreadPoolExecutor
import asyncio
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient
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
    assert "lite_streaming_enabled" in status
    assert "lite_streaming_ready" in status
    assert "fallback_to_current" in status["models"]["soulx_flashhead_2d"]


def test_flashhead_lite_disabled_uses_current_session_start(monkeypatch):
    calls = []
    monkeypatch.setattr(vision, "FLASHHEAD_LITE_STREAMING_ENABLED", False, raising=False)
    monkeypatch.setattr(
        vision,
        "_start_flashhead_current_session",
        lambda req: calls.append(req.session_id) or {"ok": True, "status": "success", "session_id": req.session_id, "engine": "current"},
        raising=False,
    )

    result = vision._start_flashhead_session(vision.FlashHeadSessionStartRequest(session_id="u1"))

    assert calls == ["u1"]
    assert result["engine"] == "current"


def test_flashhead_lite_start_falls_back_to_current_when_unready(monkeypatch):
    calls = []
    monkeypatch.setattr(vision, "FLASHHEAD_LITE_STREAMING_ENABLED", True, raising=False)
    monkeypatch.setattr(vision, "FLASHHEAD_LITE_FALLBACK_TO_CURRENT", True, raising=False)
    monkeypatch.setattr(vision, "_flashhead_lite_api_ready", lambda: False, raising=False)
    monkeypatch.setattr(
        vision,
        "_start_flashhead_current_session",
        lambda req: calls.append(req.session_id) or {"ok": True, "status": "success", "session_id": req.session_id, "engine": "current"},
        raising=False,
    )

    result = vision._start_flashhead_session(vision.FlashHeadSessionStartRequest(session_id="u1"))

    assert calls == ["u1"]
    assert result["engine"] == "current_fallback"
    assert result["fallback_reason"] == "lite_streaming_unready"


def test_flashhead_lite_chunk_timeout_falls_back_to_current(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    vision._FLASHHEAD_SESSIONS[session_id]["engine"] = "lite_streaming"
    current_calls = []

    def raise_timeout(req, path, save_mp4=True):
        raise TimeoutError("lite first frame timeout")

    monkeypatch.setattr(vision, "FLASHHEAD_LITE_FALLBACK_TO_CURRENT", True, raising=False)
    monkeypatch.setattr(vision, "_run_flashhead_lite_session_chunk", raise_timeout, raising=False)
    monkeypatch.setattr(vision, "_fallback_flashhead_session_to_current", lambda sid, reason: {"ok": True, "status": "success", "session_id": sid}, raising=False)
    monkeypatch.setattr(
        vision,
        "_run_flashhead_current_session_chunk",
        lambda req, path, save_mp4=True: current_calls.append((req.session_id, save_mp4)) or {"ok": True, "status": "success", "session_id": req.session_id, "engine": "current"},
        raising=False,
    )

    result = vision._run_flashhead_session_chunk(
        vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0, audio_path=str(audio_path)),
        audio_path,
    )

    assert current_calls == [(session_id, True)]
    assert result["engine"] == "current_fallback"
    assert "lite first frame timeout" in result["fallback_reason"]


def test_flashhead_lite_inferencer_constructs_inside_flashhead_root(monkeypatch, tmp_path):
    flashhead_root = tmp_path / "FlashHead"
    flashhead_root.mkdir()
    ckpt_dir = tmp_path / "ckpt"
    wav2vec_dir = tmp_path / "wav2vec"
    image_path = tmp_path / "girl.png"
    ckpt_dir.mkdir()
    wav2vec_dir.mkdir()
    image_path.write_bytes(b"png")
    cwd_seen = []

    class FakeInferencer:
        def __init__(self, **kwargs):
            cwd_seen.append(Path(os.getcwd()))
            self.person_png = kwargs["person_png"]

        def replace_person_image(self, *args, **kwargs):
            return {}

    monkeypatch.setattr(vision, "FLASHHEAD_ROOT", flashhead_root)
    monkeypatch.setattr(vision, "FLASHHEAD_CKPT_DIR", ckpt_dir)
    monkeypatch.setattr(vision, "FLASHHEAD_WAV2VEC_DIR", wav2vec_dir)
    monkeypatch.setattr(vision, "_FLASHHEAD_LITE_INFERENCER", None, raising=False)
    monkeypatch.setattr(vision, "_FLASHHEAD_LITE_INFERENCER_KEY", "", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "flashhead_lite_streaming_inferencer",
        SimpleNamespace(FlashHeadLiteStreamingInferencer=FakeInferencer),
    )

    vision._get_flashhead_lite_inferencer(image_path)

    assert cwd_seen == [flashhead_root]


def test_component_status_exposes_webrtc_contract(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc")
    monkeypatch.setattr(vision, "WEBRTC_ICE_SERVERS", [{"urls": "turn:turn.example.com"}], raising=False)

    status = vision._component_status()

    assert status["stream_mode"] == "webrtc"
    assert status["webrtc_ready"] is True
    assert status["fallback_stream_mode"] == "flashhead_frames"
    assert status["ice_servers"] == [{"urls": "turn:turn.example.com"}]
    assert "aiortc" in status["dependencies"]
    assert "av" in status["dependencies"]
    assert status["models"]["soulx_flashhead_2d"]["webrtc_ready"] is True


def test_avatar_ws_ready_advertises_webrtc_signaling(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc")
    monkeypatch.setattr(vision, "WEBRTC_ICE_SERVERS", [{"urls": "stun:stun.example.com"}], raising=False)

    with TestClient(vision.app).websocket_connect("/ws/avatar/u1") as websocket:
        ready = websocket.receive_json()

    assert ready["type"] == "ready"
    assert ready["session_id"] == "u1"
    assert ready["stream_mode"] == "webrtc"
    assert ready["fallback_stream_mode"] == "flashhead_frames"
    assert ready["ice_servers"] == [{"urls": "stun:stun.example.com"}]
    assert "webrtc_offer" in ready["supported_signal_types"]
    assert "webrtc_ice" in ready["supported_signal_types"]


def test_webrtc_video_frame_selection_follows_audio_master_clock():
    session = {
        "audio_samples_sent": 24_000,
        "audio_sample_rate": 24_000,
        "video_frames": {
            0: "frame-0",
            20: "frame-20",
            24: "frame-24",
            25: "frame-25",
            26: "frame-26",
        },
        "last_video_frame": None,
        "last_video_frame_index": -1,
    }

    target_index = vision._webrtc_target_frame_index(session, 25)
    selected = vision._select_webrtc_video_frame(session, target_index)

    assert target_index == 25
    assert selected == "frame-25"
    assert session["last_video_frame_index"] == 25
    assert 0 not in session["video_frames"]
    assert 20 not in session["video_frames"]


def test_webrtc_video_frame_selection_holds_latest_when_video_is_late():
    session = {
        "audio_samples_sent": 48_000,
        "audio_sample_rate": 24_000,
        "video_frames": {
            0: "frame-0",
            24: "frame-24",
            35: "frame-35",
        },
        "last_video_frame": None,
        "last_video_frame_index": -1,
    }

    target_index = vision._webrtc_target_frame_index(session, 25)
    selected = vision._select_webrtc_video_frame(session, target_index)

    assert target_index == 50
    assert selected == "frame-35"
    assert session["last_video_frame_index"] == 35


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


def test_flashhead_frame_stream_pushes_to_stream_session_when_different(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    events = []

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
            "run_pipeline": lambda pipeline, embedding: _FakeVideo([np.zeros((4, 4, 3), dtype=np.uint8)]),
            "save_video": lambda frames, output, audio, fps: Path(output).write_bytes(b"mp4"),
        },
    )

    result = vision._run_flashhead_session_chunk(
        vision.FlashHeadAudioChunkRequest(
            session_id=session_id,
            stream_session_id="browser-session",
            chunk_index=0,
            audio_path=str(audio_path),
            turn_id=7,
        ),
        audio_path,
    )

    frame_events = [(sid, event) for sid, event in events if event.get("type") == "frame"]
    assert result["ok"] is True
    assert frame_events
    assert frame_events[0][0] == "browser-session"
    assert frame_events[0][1]["session_id"] == "browser-session"
    assert frame_events[0][1]["flashhead_session_id"] == session_id


def test_flashhead_webrtc_audio_pushes_raw_frames_without_mp4_chunk(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    events = []
    video_frames = []
    save_calls = []

    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc")
    monkeypatch.setattr(vision, "_push_stream_event", lambda sid, event: events.append((sid, event)))
    monkeypatch.setattr(vision, "_push_webrtc_video_frames", lambda sid, req, video, fps, start: video_frames.append((sid, req, fps, start)) or 2)
    monkeypatch.setattr(vision, "_push_webrtc_audio_file", lambda sid, path, sample_rate=24000: events.append((sid, {"type": "audio", "path": str(path), "sample_rate": sample_rate})))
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
        vision.FlashHeadAudioChunkRequest(
            session_id=session_id,
            stream_session_id="u1",
            stream_mode="webrtc",
            chunk_index=0,
            audio_path=str(audio_path),
            turn_id=7,
        ),
        audio_path,
        save_mp4=False,
    )

    assert result["ok"] is True
    assert result["status"] == "streaming"
    assert result["stream_mode"] == "webrtc"
    assert result["webrtc_primary"] is True
    assert not result.get("video_chunk_url")
    assert not save_calls
    assert video_frames
    assert video_frames[0][0] == "u1"
    assert any(event.get("type") == "audio" for _, event in events)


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


def test_flashhead_lite_frame_stream_saves_mp4_in_background(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    events = []
    save_started = threading.Event()
    save_continue = threading.Event()

    class InferenceMode:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class FakeTorch:
        def inference_mode(self):
            return InferenceMode()

    class FakeInferencer:
        pipeline = object()
        _torch = FakeTorch()

        def _get_audio_embedding(self, pipeline, audio_array, start, end):
            return object()

        def _cuda_synchronize(self):
            return None

        def _run_pipeline(self, pipeline, audio_embedding):
            return _FakeVideo([np.zeros((4, 4, 3), dtype=np.uint8)])

    vision._FLASHHEAD_SESSIONS[session_id]["engine"] = "lite_streaming"
    vision._FLASHHEAD_SESSIONS[session_id]["inferencer"] = FakeInferencer()

    def blocking_save_video(frames, output, audio, fps):
        save_started.set()
        save_continue.wait(timeout=2)
        Path(output).write_bytes(b"mp4")

    monkeypatch.setattr(vision, "_push_stream_event", lambda sid, event: events.append((sid, event)))
    monkeypatch.setattr(vision, "_encode_flashhead_frame_jpeg", lambda frame: b"jpeg-frame")
    monkeypatch.setattr(vision, "_flashhead_restore_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(vision, "_flashhead_capture_session_state", lambda pipeline, session: None)
    monkeypatch.setattr(vision, "_flashhead_api", lambda: {"save_video": blocking_save_video})

    runner = ThreadPoolExecutor(max_workers=1)
    future = runner.submit(
        vision._run_flashhead_lite_session_chunk,
        vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0, audio_path=str(audio_path)),
        audio_path,
    )
    try:
        assert save_started.wait(timeout=1)
        time.sleep(0.05)
        assert future.done(), "frame stream push should return without waiting for mp4 fallback save"
        result = future.result(timeout=1)
    finally:
        save_continue.set()
        runner.shutdown(wait=True)

    assert result["ok"] is True
    assert result["frame_stream_primary"] is True
    assert result["details"]["mp4_save_status"] == "pending"
    assert any(event.get("type") == "frame" for _, event in events)


def test_flashhead_push_audio_chunk_runs_in_thread(monkeypatch, tmp_path):
    session_id = "u1_turn_thread"
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"wav")
    to_thread_calls = []

    monkeypatch.setattr(vision, "_write_flashhead_uploaded_audio", lambda req: audio_path)
    monkeypatch.setattr(
        vision,
        "_run_flashhead_session_chunk",
        lambda req, path: {"ok": True, "status": "success", "session_id": req.session_id, "audio_path": str(path)},
    )

    async def fake_to_thread(func, *args, **kwargs):
        to_thread_calls.append((func, args, kwargs))
        return func(*args, **kwargs)

    monkeypatch.setattr(vision.asyncio, "to_thread", fake_to_thread)

    result = asyncio.run(
        vision.flashhead_push_audio_chunk(
            vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0)
        )
    )

    assert result["ok"] is True
    assert to_thread_calls
    assert to_thread_calls[0][0] is vision._run_flashhead_session_chunk


def test_flashhead_finish_waits_for_pending_mp4_save_before_merge(monkeypatch, tmp_path):
    session_id = "u1_turn_wait"
    output_path = tmp_path / "flashhead_sessions" / session_id / "chunk_0000.mp4"
    audio_path = tmp_path / "flashhead_sessions" / session_id / "audio.wav"
    output_path.parent.mkdir(parents=True)
    audio_path.write_bytes(b"wav")

    monkeypatch.setattr(vision, "OUTPUT_DIR", tmp_path)
    merge_calls = []

    def finish_save():
        time.sleep(0.05)
        output_path.write_bytes(b"mp4")
        return {"ok": True, "path": str(output_path)}

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(finish_save)
    vision._FLASHHEAD_SESSIONS.clear()
    vision._FLASHHEAD_SESSIONS[session_id] = {
        "session_id": session_id,
        "status": "active",
        "chunks": {
            0: {
                "chunk_index": 0,
                "audio_path": str(audio_path),
                "video_chunk_path": str(output_path),
                "video_chunk_url": "/outputs/flashhead_sessions/u1_turn_wait/chunk_0000.mp4",
            }
        },
        "audio_paths": [str(audio_path)],
        "video_paths": [str(output_path)],
        "save_futures": {0: future},
    }

    def fake_concat(paths, final_path):
        merge_calls.append(list(paths))
        final_path.write_bytes(b"final")
        return {"returncode": 0}

    monkeypatch.setattr(vision, "_concat_mp4_chunks", fake_concat)

    try:
        with TestClient(vision.app) as client:
            result = client.post(
                "/flashhead/session/finish",
                json={"session_id": session_id, "merge": True, "cleanup": False},
            ).json()
    finally:
        executor.shutdown(wait=True)

    assert result["ok"] is True
    assert result["merged"] is True
    assert merge_calls == [[output_path]]
    assert result["chunks"][0]["mp4_save_status"] == "done"
