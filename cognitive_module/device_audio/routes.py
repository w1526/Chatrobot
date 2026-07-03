from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from cognitive_module.device_audio.session import AudioSessionEngine
from cognitive_module.device_audio.target_speaker import LazyTargetExtractor
from cognitive_module.device_audio.voice_gate import VoiceSessionGate
from cognitive_module.device_audio.wakeword import KeywordSpotterConfig, LazyWakeDetector, NullWakeDetector


router = APIRouter()


@dataclass(slots=True)
class DeviceAudioRuntime:
    chat_graph: Any
    resolve_person_id: Callable[..., str]
    resolve_ws_person_id: Callable[[str, str], str]
    resolve_ws_persona: Callable[..., dict]
    begin_turn_context: Callable[..., dict]
    external_stream_event: Callable[..., dict]
    resolve_role_switch: Callable[..., dict] | None = None
    wake_word: str = "小伴小伴"
    sample_rate: int = 16_000
    frame_ms: int = 20
    kws_model_dir: Callable[[], Path] | None = None
    sessions: dict[str, AudioSessionEngine] = field(default_factory=dict)
    queues: dict[str, asyncio.Queue] = field(default_factory=dict)


runtime: DeviceAudioRuntime | None = None


class DeviceCommandSubmitter:
    def __init__(
        self,
        rt: DeviceAudioRuntime,
        *,
        person_id: str,
        persona: dict,
        client_turn_id: str = "",
        device_id: str = "",
        secret_key: str = "",
    ) -> None:
        self.rt = rt
        self.person_id = person_id
        self.persona = persona
        self.client_turn_id = client_turn_id
        self.device_id = device_id
        self.secret_key = secret_key
        self.queue = rt.queues.setdefault(person_id, asyncio.Queue())

    async def publish(self, event: dict[str, Any]) -> None:
        await self.queue.put(event)

    async def cancel(self, reason: str) -> None:
        await self.queue.put(
            {
                "type": "cancel_generation",
                "payload": {"reason": reason},
                "ts_ms": now_ms(),
            }
        )

    async def submit(self, text: str, *, interrupt: bool = False, utterance_id: str | None = None) -> None:
        switch_result = self._resolve_role_switch(text)
        if switch_result.get("matched") and isinstance(switch_result.get("persona"), dict):
            self.persona = switch_result["persona"]
            event = switch_result.get("event") if isinstance(switch_result.get("event"), dict) else {}
            if event:
                await self.queue.put({**event, "utterance_id": utterance_id, "ts_ms": now_ms()})
        await self.queue.put(
            {
                "type": "user_command",
                "utterance_id": utterance_id,
                "payload": {"text": text, "interrupt": interrupt},
                "ts_ms": now_ms(),
            }
        )
        turn_context = self.rt.begin_turn_context(
            self.person_id,
            client_turn_id=self.client_turn_id,
            device_sn=self.device_id,
            digital_human_transport="device_audio_ws",
        )
        try:
            events = self.rt.chat_graph.iter_stream_events(
                self.person_id,
                text,
                persona=self.persona,
                trace_source="device_audio_ws",
                turn_context=turn_context,
            )
            for event in events:
                await self.queue.put(self.rt.external_stream_event(turn_context, event))
        except Exception as exc:
            await self.queue.put(
                {
                    "type": "error",
                    "utterance_id": utterance_id,
                    "payload": {
                        "code": "chat_flow_error",
                        "message": str(exc),
                    },
                    "ts_ms": now_ms(),
                }
            )

    def _resolve_role_switch(self, text: str) -> dict[str, Any]:
        resolver = self.rt.resolve_role_switch
        if resolver is None:
            return {"matched": False}
        try:
            result = resolver(
                self.person_id,
                text,
                current_persona=self.persona,
                device_sn=self.device_id,
                secret_key=self.secret_key,
            )
            return result if isinstance(result, dict) else {"matched": False}
        except Exception as exc:
            return {"matched": False, "error": str(exc)}

    async def submit_fixed_reply(self, text: str, *, utterance_id: str | None = None, reason: str = "") -> None:
        await self.queue.put(
            {
                "type": "fixed_reply",
                "utterance_id": utterance_id,
                "payload": {"text": text, "reason": reason},
                "ts_ms": now_ms(),
            }
        )
        turn_context = self.rt.begin_turn_context(
            self.person_id,
            client_turn_id=self.client_turn_id,
            device_sn=self.device_id,
            digital_human_transport="device_audio_ws",
        )
        try:
            events = self.rt.chat_graph.iter_fixed_reply_events(
                self.person_id,
                text,
                persona=self.persona,
                trace_source=f"device_audio_{reason or 'fixed_reply'}",
                turn_context=turn_context,
            )
            for event in events:
                await self.queue.put(self.rt.external_stream_event(turn_context, event))
        except Exception as exc:
            await self.queue.put(
                {
                    "type": "error",
                    "utterance_id": utterance_id,
                    "payload": {
                        "code": "fixed_reply_flow_error",
                        "message": str(exc),
                    },
                    "ts_ms": now_ms(),
                }
            )


def install_device_audio_routes(app: Any, rt: DeviceAudioRuntime) -> None:
    global runtime
    runtime = rt
    app.include_router(router)


@router.get("/api/device/audio/capabilities")
async def device_audio_capabilities() -> dict[str, Any]:
    rt = runtime
    sample_rate = rt.sample_rate if rt is not None else 16_000
    frame_ms = rt.frame_ms if rt is not None else 20
    wake_word = rt.wake_word if rt is not None else "小伴小伴"
    return {
        "ok": True,
        "websocket": "/ws/device/audio",
        "audio": {
            "sample_rate": sample_rate,
            "channels": 1,
            "sample_format": "pcm_s16le",
            "frame_ms": frame_ms,
            "frame_bytes": _frame_bytes(sample_rate, frame_ms),
        },
        "voice_gate": {
            "wake_word": wake_word,
            "wake_speaker_lock": True,
            "speaker_gate_default": True,
            "idle_timeout_ms": 90_000,
            "non_target_timeout_ms": 20_000,
            "target_speaker_window_ms": 600,
            "target_speaker_end_timeout_ms": 900,
            "target_speaker_trailing_pad_ms": 200,
        },
        "events": [
            "status",
            "wake_hit",
            "speech_start",
            "speech_chunk",
            "speech_end",
            "asr_final",
            "speaker_pass",
            "speaker_reject",
            "session_timeout",
            "user_command",
            "cancel_generation",
            "state",
            "token",
            "tts_segment_start",
            "audio_meta",
            "audio_chunk",
            "tts_segment_end",
            "done",
            "error",
        ],
    }


@router.post("/api/device/audio/reset")
async def device_audio_reset(payload: dict | None = None) -> JSONResponse:
    if runtime is None:
        return JSONResponse({"ok": False, "error": "device_audio_runtime_not_installed"}, status_code=500)
    data = payload or {}
    try:
        person_id = runtime.resolve_ws_person_id(
            str(data.get("person_id") or "default"),
            str(data.get("secretKey") or ""),
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=401)

    engine = runtime.sessions.pop(person_id, None)
    if engine is not None:
        engine.reset_stream()
        engine.voice_gate.reset()
    queue = runtime.queues.get(person_id)
    if queue is not None:
        _drain_queue(queue)
    return JSONResponse({"ok": True, "person_id": person_id, "voice_state": "standby"})


@router.websocket("/ws/device/audio")
async def ws_device_audio(websocket: WebSocket) -> None:
    if runtime is None:
        await websocket.close(code=1011)
        return

    await websocket.accept()
    outbound_task: asyncio.Task | None = None
    person_id = ""
    try:
        hello = await websocket.receive_text()
        payload = json.loads(hello)
        if str(payload.get("type") or "hello") != "hello":
            await websocket.close(code=1003)
            return

        secret_key = str(payload.get("secretKey") or "")
        person_id = runtime.resolve_ws_person_id(str(payload.get("person_id") or "default"), secret_key)
        device_id = str(payload.get("device_id") or payload.get("deviceSn") or payload.get("device_sn") or "")
        persona = _resolve_ws_persona(runtime, person_id, str(payload.get("persona_id") or payload.get("role_id") or ""), device_id, secret_key)
        submitter = DeviceCommandSubmitter(
            runtime,
            person_id=person_id,
            persona=persona,
            client_turn_id=str(payload.get("client_turn_id") or ""),
            device_id=device_id,
            secret_key=secret_key,
        )
        engine = build_engine(runtime, submitter)
        runtime.sessions[person_id] = engine
        queue = runtime.queues.setdefault(person_id, asyncio.Queue())
        _drain_queue(queue)

        speaker_gate_enabled = bool(payload.get("speaker_gate_enabled", True))
        tts_playing = bool(payload.get("tts_playing", False))
        outbound_task = asyncio.create_task(_send_events(websocket, queue))
        await websocket.send_json(
            {
                "type": "status",
                "payload": {
                    "ready": True,
                    "person_id": person_id,
                    "voice_state": engine.voice_gate.state.value,
                    "speaker_gate_enabled": speaker_gate_enabled,
                },
                "ts_ms": now_ms(),
            }
        )

        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await engine.process_pcm16(
                    message["bytes"],
                    now_ms=now_ms(),
                    tts_playing=tts_playing,
                    speaker_gate_enabled=speaker_gate_enabled,
                )
                continue
            text = message.get("text")
            if text is None:
                continue
            command = json.loads(text)
            command_type = str(command.get("type") or "")
            if command_type == "speaker_gate":
                speaker_gate_enabled = bool(command.get("enabled", True))
                await websocket.send_json(
                    {
                        "type": "status",
                        "payload": {"speaker_gate_enabled": speaker_gate_enabled},
                        "ts_ms": now_ms(),
                    }
                )
            elif command_type == "tts_state":
                tts_playing = bool(command.get("speaking", False))
            elif command_type == "reset":
                engine.reset_stream()
                engine.voice_gate.reset()
                await websocket.send_json(
                    {
                        "type": "status",
                        "payload": {"voice_state": engine.voice_gate.state.value},
                        "ts_ms": now_ms(),
                    }
                )
            elif command_type == "ping":
                await websocket.send_json({"type": "pong", "ts_ms": now_ms()})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "payload": {"code": "device_audio_ws_error", "message": str(exc)},
                    "ts_ms": now_ms(),
                }
            )
        except Exception:
            pass
    finally:
        if outbound_task is not None:
            outbound_task.cancel()
        if person_id and runtime is not None:
            engine = runtime.sessions.pop(person_id, None)
            if engine is not None:
                engine.reset_stream()


async def _send_events(websocket: WebSocket, queue: asyncio.Queue) -> None:
    while True:
        event = await queue.get()
        await websocket.send_json(event)


def build_engine(rt: DeviceAudioRuntime, submitter: DeviceCommandSubmitter) -> AudioSessionEngine:
    wake_detector = NullWakeDetector()
    if rt.kws_model_dir is not None:
        wake_detector = LazyWakeDetector(lambda: KeywordSpotterConfig.from_model_dir(rt.kws_model_dir()))
    return AudioSessionEngine(
        submitter=submitter,
        voice_gate=VoiceSessionGate(),
        wake_detector=wake_detector,
        target_extractor=LazyTargetExtractor(),
        wake_word=rt.wake_word,
        sample_rate=rt.sample_rate,
        vad_chunk_ms=max(rt.frame_ms, 20),
    )


def _resolve_ws_persona(rt: DeviceAudioRuntime, person_id: str, persona_id: str, device_id: str, secret_key: str) -> dict:
    try:
        return rt.resolve_ws_persona(person_id, persona_id, device_id, secret_key)
    except TypeError:
        return rt.resolve_ws_persona(person_id, persona_id)


def now_ms() -> int:
    return int(time.time() * 1000)


def _frame_bytes(sample_rate: int, frame_ms: int) -> int:
    return round(sample_rate * frame_ms / 1000) * 2


def _drain_queue(queue: asyncio.Queue) -> None:
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return
