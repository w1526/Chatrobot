from collections import deque
from concurrent.futures import ThreadPoolExecutor
import asyncio
import base64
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


def test_flashhead_lite_session_restores_person_image_before_chunk(tmp_path):
    default_image = tmp_path / "default.png"
    clone_image = tmp_path / "clone.png"
    default_image.write_bytes(b"default")
    clone_image.write_bytes(b"clone")
    calls = []

    class FakeInferencer:
        def __init__(self):
            self.person_png = str(default_image)

        def replace_person_image(self, image_path, *, base_seed=None, use_face_crop=None):
            calls.append((str(image_path), base_seed, use_face_crop))
            self.person_png = str(image_path)

    inferencer = FakeInferencer()
    session = {
        "image_path": str(clone_image),
        "base_seed": 123,
        "use_face_crop": True,
    }

    vision._ensure_flashhead_lite_session_image(inferencer, session)
    vision._ensure_flashhead_lite_session_image(inferencer, session)

    assert calls == [(str(clone_image), 123, True)]
    assert inferencer.person_png == str(clone_image)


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


def test_component_status_exposes_webrtc_sync_contract(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc_sync")
    monkeypatch.setattr(vision, "WEBRTC_ICE_SERVERS", [{"urls": "turn:turn.example.com"}], raising=False)

    status = vision._component_status()

    assert status["stream_mode"] == "webrtc_sync"
    assert status["webrtc_sync_ready"] is True
    assert status["fallback_stream_mode"] == "flashhead_frames"
    assert status["webrtc_clock_mode"] == "frame_audio_sync"
    assert status["ice_servers"] == [{"urls": "turn:turn.example.com"}]
    assert status["models"]["soulx_flashhead_2d"]["webrtc_sync_ready"] is True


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


def test_avatar_ws_ready_advertises_webrtc_sync_signaling(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "webrtc_sync")
    monkeypatch.setattr(vision, "WEBRTC_ICE_SERVERS", [{"urls": "stun:stun.example.com"}], raising=False)

    with TestClient(vision.app).websocket_connect("/ws/avatar/u1") as websocket:
        ready = websocket.receive_json()

    assert ready["type"] == "ready"
    assert ready["session_id"] == "u1"
    assert ready["stream_mode"] == "webrtc_sync"
    assert ready["fallback_stream_mode"] == "flashhead_frames"
    assert ready["webrtc_ready"] is True
    assert ready["webrtc_sync_ready"] is True
    assert ready["ice_servers"] == [{"urls": "stun:stun.example.com"}]
    assert "webrtc_offer" in ready["supported_signal_types"]
    assert "webrtc_ice" in ready["supported_signal_types"]


def test_av_ws_ready_advertises_audio_master_binary_protocol(monkeypatch):
    monkeypatch.setattr(vision, "DIGITAL_HUMAN_STREAM_MODE", "ws_av_clocked")

    with TestClient(vision.app).websocket_connect("/ws/av/u1") as websocket:
        ready = websocket.receive_json()

    assert ready["type"] == "hello"
    assert ready["session_id"] == "u1"
    assert ready["stream_mode"] == "ws_av_clocked"
    assert ready["clock_mode"] == "audio_master"
    assert ready["audio_codec"] == "pcm_s16le"
    assert ready["video_codec"] == "jpeg"
    assert ready["media_format"] == "binary"


def test_av_ws_binary_header_round_trip_for_audio_and_video():
    audio_header = vision._encode_av_ws_media_header(
        kind="audio",
        sequence=3,
        pts_ms=120,
        sample_rate=24000,
        channels=1,
        frame_index=0,
        payload_size=3200,
    )
    video_header = vision._encode_av_ws_media_header(
        kind="video",
        sequence=4,
        pts_ms=160,
        sample_rate=0,
        channels=0,
        frame_index=25,
        payload_size=4096,
    )

    audio = vision._decode_av_ws_media_header(audio_header)
    video = vision._decode_av_ws_media_header(video_header)

    assert audio["kind"] == "audio"
    assert audio["sequence"] == 3
    assert audio["pts_ms"] == 120
    assert audio["sample_rate"] == 24000
    assert audio["channels"] == 1
    assert audio["payload_size"] == 3200

    assert video["kind"] == "video"
    assert video["sequence"] == 4
    assert video["pts_ms"] == 160
    assert video["frame_index"] == 25
    assert video["payload_size"] == 4096


def test_flashhead_av_audio_chunk_push_updates_audio_clock(monkeypatch):
    vision._AV_WS_SESSIONS.clear()
    req = vision.FlashHeadAudioChunkRequest(
        session_id="u1_turn0001",
        stream_session_id="u1",
        stream_mode="ws_av_clocked",
        chunk_index=0,
        audio_b64=base64.b64encode(b"\x01\x00" * 160).decode("ascii"),
        sample_rate=16000,
    )

    result = asyncio.run(vision.flashhead_av_audio_chunk(req))

    assert result["ok"] is True
    session = vision._AV_WS_SESSIONS["u1"]
    assert session["audio_start_sample"] == 160
    queued = session["queue"].get_nowait()
    assert queued["kind"] == "media"
    decoded = vision._decode_av_ws_media_header(bytes(queued["data"][:vision._AV_WS_HEADER_STRUCT.size]))
    assert decoded["kind"] == "audio"
    assert decoded["sample_rate"] == 16000
    assert decoded["payload_size"] == 320


def test_av_ws_start_resets_clock_for_new_turn():
    vision._AV_WS_SESSIONS.clear()
    vision._push_av_ws_audio_chunk("u1", b"\x01\x00" * 160, 16000)
    assert vision._AV_WS_SESSIONS["u1"]["audio_start_sample"] == 160

    vision._reset_av_ws_clock("u1", flashhead_session_id="u1_turn0002", turn_id=2)

    session = vision._AV_WS_SESSIONS["u1"]
    assert session["audio_start_sample"] == 0
    assert session["next_video_frame_index"] == 0
    assert session["last_flashhead_session_id"] == "u1_turn0002"
    assert session["last_turn_id"] == 2
    assert session["queue"].empty()


def test_av_ws_video_frames_are_global_across_flashhead_chunks(monkeypatch):
    vision._AV_WS_SESSIONS.clear()
    monkeypatch.setattr(vision, "_encode_flashhead_frame_jpeg", lambda frame: b"jpeg-frame")
    frames = _FakeVideo(
        [
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.ones((4, 4, 3), dtype=np.uint8),
        ]
    )

    first_count = vision._push_flashhead_frames(
        "flashhead_turn0001",
        vision.FlashHeadAudioChunkRequest(
            session_id="flashhead_turn0001",
            stream_session_id="u1",
            stream_mode="ws_av_clocked",
            chunk_index=0,
        ),
        frames,
        25,
        0,
        "u1",
    )
    second_count = vision._push_flashhead_frames(
        "flashhead_turn0001",
        vision.FlashHeadAudioChunkRequest(
            session_id="flashhead_turn0001",
            stream_session_id="u1",
            stream_mode="ws_av_clocked",
            chunk_index=1,
        ),
        frames,
        25,
        0,
        "u1",
    )

    session = vision._AV_WS_SESSIONS["u1"]
    media = [session["queue"].get_nowait() for _ in range(session["queue"].qsize()) if not session["queue"].empty()]
    video_indexes = [
        vision._decode_av_ws_media_header(bytes(item["data"][:vision._AV_WS_HEADER_STRUCT.size]))["frame_index"]
        for item in media
        if item["kind"] == "media"
    ]

    assert first_count == 2
    assert second_count == 2
    assert video_indexes == [0, 1, 2, 3]
    assert session["next_video_frame_index"] == 4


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


def test_webrtc_video_frame_selection_reuses_numpy_last_frame_when_next_frame_is_late():
    last_frame = np.ones((4, 4, 3), dtype=np.uint8)
    next_frame = np.zeros((4, 4, 3), dtype=np.uint8)
    session = {
        "audio_samples_sent": 0,
        "audio_sample_rate": 24_000,
        "video_frames": {
            10: next_frame,
        },
        "last_video_frame": last_frame,
        "last_video_frame_index": 9,
    }

    selected = vision._select_webrtc_video_frame(session, 0)

    assert selected is last_frame
    assert session["last_video_frame_index"] == 9


def test_webrtc_sync_frame_audio_items_slice_playback_audio_per_video_frame():
    vision._WEBRTC_SYNC_SESSIONS.clear()
    frames = _FakeVideo(
        [
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.ones((4, 4, 3), dtype=np.uint8),
            np.ones((4, 4, 3), dtype=np.uint8) * 2,
        ]
    )
    pcm = b"\x01\x00\x02\x00\x03\x00\x04\x00\x05\x00"

    emitted = vision._push_webrtc_sync_frame_audio_items(
        "u1",
        vision.FlashHeadAudioChunkRequest(
            session_id="flashhead_turn0001",
            stream_session_id="u1",
            stream_mode="webrtc_sync",
            chunk_index=0,
        ),
        frames,
        pcm,
        sample_rate=4,
        fps=2,
        start_frame_index=0,
    )

    session = vision._WEBRTC_SYNC_SESSIONS["u1"]
    queued = [session["media_queue"].get_nowait() for _ in range(session["media_queue"].qsize())]
    assert emitted == 3
    assert [item.frame_index for item in queued] == [0, 1, 2]
    assert [len(item.audio_segment) for item in queued] == [4, 4, 4]
    assert queued[0].audio_segment == b"\x01\x00\x02\x00"
    assert queued[1].audio_segment == b"\x03\x00\x04\x00"
    assert queued[2].audio_segment == b"\x05\x00\x00\x00"
    assert session["next_frame_index"] == 3
    assert session["audio_samples_per_frame"] == 2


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


def test_flashhead_mp4_save_records_mse_chunk_fields(monkeypatch, tmp_path):
    session_id = "u1_turn_mse"
    output_path = tmp_path / "flashhead_sessions" / session_id / "chunk_0000.mp4"
    mse_path = output_path.with_name("chunk_0000.mse.mp4")
    output_path.parent.mkdir(parents=True)
    output_path.write_bytes(b"mp4")
    monkeypatch.setattr(vision, "OUTPUT_DIR", tmp_path)
    calls = []
    vision._FLASHHEAD_SESSIONS.clear()
    vision._FLASHHEAD_SESSIONS[session_id] = {
        "session_id": session_id,
        "status": "active",
        "chunks": {0: {"chunk_index": 0}},
        "video_paths": [],
    }

    def fake_remux(path):
        calls.append(path)
        mse_path.write_bytes(b"mse")
        return {
            "ok": True,
            "path": str(mse_path),
            "url": "/outputs/flashhead_sessions/u1_turn_mse/chunk_0000.mse.mp4",
            "mime": 'video/mp4; codecs="avc1.64001e, mp4a.40.2"',
        }

    monkeypatch.setattr(vision, "_remux_mp4_for_mse", fake_remux, raising=False)

    vision._mark_flashhead_mp4_save_result(session_id, 0, output_path, {"ok": True})

    chunk = vision._FLASHHEAD_SESSIONS[session_id]["chunks"][0]
    assert calls == [output_path]
    assert chunk["video_chunk_path"] == str(output_path)
    assert chunk["mse_chunk_path"] == str(mse_path)
    assert chunk["mse_chunk_url"].endswith("/chunk_0000.mse.mp4")
    assert chunk["mse_mime"] == 'video/mp4; codecs="avc1.64001e, mp4a.40.2"'


def test_flashhead_lite_streaming_session_buffers_short_audio_without_padding(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)
    calls = []

    class FakeStreamingSession:
        pending_sample_count = 1

        def feed_audio_file(self, audio_path_arg, **kwargs):
            calls.append((audio_path_arg, dict(kwargs)))
            return iter(())

    class FakeInferencer:
        sample_rate = 1000
        tgt_fps = 2
        frame_num = 4
        motion_frames_num = 0
        native_frame_count = 2
        cached_audio_duration = 1
        pipeline = object()

        def create_session(self, *, emit_frame_count=None):
            return FakeStreamingSession()

    vision._FLASHHEAD_SESSIONS[session_id]["engine"] = "lite_streaming"
    vision._FLASHHEAD_SESSIONS[session_id]["inferencer"] = FakeInferencer()
    monkeypatch.setattr(vision, "_push_stream_event", lambda sid, event: None)

    result = vision._run_flashhead_lite_session_chunk(
        vision.FlashHeadAudioChunkRequest(session_id=session_id, chunk_index=0, audio_path=str(audio_path)),
        audio_path,
    )

    assert result["ok"] is True
    assert result["status"] == "pending"
    assert calls == [(str(audio_path), {"segment_id": "0", "is_final": False, "emit_frame_count": vision.FLASHHEAD_EMIT_FRAME_COUNT, "frames_to_cpu": True})]
    assert result["details"]["pending_sample_count"] == 1
    assert result["details"]["frame_count"] == 0


def test_flashhead_lite_finish_flushes_pending_tail_to_mse_chunk(monkeypatch, tmp_path):
    session_id, audio_path = _install_flashhead_session(monkeypatch, tmp_path)

    class FakeStreamingSession:
        pending_sample_count = 1

        def flush(self, **kwargs):
            self.pending_sample_count = 0
            return [np.zeros((1, 4, 4, 3), dtype=np.uint8)]

    vision._FLASHHEAD_SESSIONS[session_id]["engine"] = "lite_streaming"
    vision._FLASHHEAD_SESSIONS[session_id]["streaming_session"] = FakeStreamingSession()
    vision._FLASHHEAD_SESSIONS[session_id]["pending_sample_count"] = 1
    vision._FLASHHEAD_SESSIONS[session_id]["audio_paths"] = [str(audio_path)]
    vision._FLASHHEAD_SESSIONS[session_id]["chunks"] = {
        0: {
            "chunk_index": 0,
            "audio_path": str(audio_path),
            "mp4_save_status": "waiting_for_audio",
        }
    }

    monkeypatch.setattr(
        vision,
        "_flashhead_api",
        lambda: {"save_video": lambda frames, output, audio, fps: Path(output).write_bytes(b"mp4")},
    )

    def fake_remux(path):
        mse_path = path.with_name("chunk_0000.mse.mp4")
        mse_path.write_bytes(b"mse")
        return {
            "ok": True,
            "path": str(mse_path),
            "url": f"/outputs/flashhead_sessions/{session_id}/chunk_0000.mse.mp4",
            "mime": 'video/mp4; codecs="avc1.64001e, mp4a.40.2"',
        }

    monkeypatch.setattr(vision, "_remux_mp4_for_mse", fake_remux)

    result = vision._flush_flashhead_lite_streaming_tail(session_id)

    chunk = vision._FLASHHEAD_SESSIONS[session_id]["chunks"][0]
    assert result["ok"] is True
    assert result["status"] == "done"
    assert chunk["mp4_save_status"] == "done"
    assert chunk["video_chunk_url"].endswith("/chunk_0000.mp4")
    assert chunk["mse_chunk_url"].endswith("/chunk_0000.mse.mp4")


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
