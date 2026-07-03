from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
COMPOSER = ROOT / "frontend" / "src" / "components" / "Composer.tsx"
CHAT_PAGE = ROOT / "frontend" / "src" / "pages" / "ChatPage.tsx"
USE_CHAT_ROBOT = ROOT / "frontend" / "src" / "hooks" / "useChatRobot.ts"
API = ROOT / "frontend" / "src" / "services" / "api.ts"
FORMAT = ROOT / "frontend" / "src" / "services" / "format.ts"


def test_frontend_labels_bocha_search_provider():
    source = FORMAT.read_text(encoding="utf-8")

    assert "bocha: 'Bocha 搜索'" in source
    assert "tavily: 'Tavily 搜索'" not in source


def test_composer_blocks_new_submit_while_stream_is_busy():
    source = COMPOSER.read_text(encoding="utf-8")

    assert "if (busy || !clean) return;" in source
    assert "disabled={busy || !text.trim()}" in source
    assert 'placeholder={busy ? "正在处理上一轮回复..." : "输入问题，按回车发送"}' in source


def test_send_text_ignores_overlap_while_current_turn_is_busy():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "if (busy) return;" in source
    match = re.search(r"const sendText = useCallback\(.*?\}, \[(.*?)\]\);", source, re.S)
    assert match is not None
    assert "busy" in match.group(1)


def test_frontend_sends_and_filters_turn_isolation_context():
    api_source = API.read_text(encoding="utf-8")
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "clientTurnId" in api_source
    assert "client_turn_id" in api_source
    assert "input_stream_id" in api_source
    assert "activeStreamRef" in hook_source
    assert "isCurrentStreamEvent" in hook_source
    assert "await tts.pushPcm" in hook_source
    audio_push_pos = hook_source.index("await tts.pushPcm")
    guard_pos = hook_source.rfind("isCurrentStreamEvent(event)", 0, audio_push_pos)
    assert guard_pos != -1


def test_frontend_can_route_test_browser_to_ws_av_clocked_transport():
    config_source = (ROOT / "frontend" / "src" / "config.ts").read_text(encoding="utf-8")
    api_source = API.read_text(encoding="utf-8")

    assert "getDigitalHumanTransportPreference" in config_source
    assert "digital_human_transport" in config_source
    assert "deviceSn" in config_source
    assert "digital_human_transport" in api_source
    assert "deviceSn" in api_source
    assert "getDigitalHumanTransportPreference()" in api_source


def test_ws_av_clocked_suppresses_local_tts_and_uses_audio_master_player():
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    avatar_source = (ROOT / "frontend" / "src" / "hooks" / "useAvatarQueue.ts").read_text(encoding="utf-8")

    assert "streamMode === 'webrtc' || streamMode === 'ws_av_clocked'" in hook_source
    assert "socket.binaryType = 'arraybuffer'" in avatar_source
    assert "AV_WS_HEADER_BYTES" in avatar_source
    assert "parseAvMediaHeader" in avatar_source
    assert "kind === AV_WS_KIND_AUDIO" in avatar_source
    assert "kind === AV_WS_KIND_VIDEO" in avatar_source
    assert "playedSamples" in avatar_source
    assert "targetFrameIndex" in avatar_source
    assert "Math.round((playedSamples / Math.max(1, avSampleRateRef.current)) * avFpsRef.current)" in avatar_source


def test_avatar_queue_filters_stale_stream_events():
    source = (ROOT / "frontend" / "src" / "hooks" / "useAvatarQueue.ts").read_text(encoding="utf-8")

    assert "activeContextRef" in source
    assert "isActiveEvent" in source
    assert "setActiveContext" in source
    assert "if (!isActiveEvent(data)) return;" in source


def test_avatar_queue_reuses_connecting_socket_for_same_stream_url():
    source = (ROOT / "frontend" / "src" / "hooks" / "useAvatarQueue.ts").read_text(encoding="utf-8")

    assert "WebSocket.CONNECTING" in source
    assert "sameStreamSocketReusable" in source
    assert "if (sameStreamSocketReusable && frameStreamPrimary)" in source


def test_selected_persona_avatar_preview_overrides_session_face_preview():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "const rawUrl = selectedPersonaAvatarPreview || sessionFaceUrl || '';" in source


def test_no_speech_transcript_does_not_append_chat_message():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    no_speech_guard = "event.type === 'transcript' && event.no_speech === true"
    normal_transcript_guard = "event.type === 'transcript' && event.user_text"
    assert no_speech_guard in source
    assert normal_transcript_guard in source

    no_speech_pos = source.index(no_speech_guard)
    normal_pos = source.index(normal_transcript_guard)
    assert no_speech_pos < normal_pos

    no_speech_block = source[no_speech_pos:normal_pos]
    assert "appendMessage('user'" not in no_speech_block
    assert "removeMessage(" in no_speech_block
    assert "return;" in no_speech_block


def test_utterance_pending_updates_partial_without_appending_chat_message():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    pending_guard = "event.type === 'utterance_pending'"
    transcript_guard = "event.type === 'transcript' && event.no_speech === true"
    assert pending_guard in source
    assert transcript_guard in source

    pending_pos = source.index(pending_guard)
    transcript_pos = source.index(transcript_guard)
    assert pending_pos < transcript_pos

    pending_block = source[pending_pos:transcript_pos]
    assert "setPartialTranscript(String(event.buffer_text || event.user_text || ''))" in pending_block
    assert "setStatus('asr', 'processing', '等待继续说'" in pending_block
    assert "appendMessage('user'" not in pending_block
    assert "appendMessage('assistant'" not in pending_block
    assert "return;" in pending_block


def test_vad_final_upload_does_not_precreate_assistant_bubble():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    upload_start = source.index("const uploadVadChunk = useCallback")
    upload_end = source.index("const stopSpeechSegment = useCallback", upload_start)
    upload_block = source[upload_start:upload_end]

    assert "botMessageIdRef.current = appendMessage('assistant'" not in upload_block


def test_vad_partial_force_final_stops_current_speech_segment():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    upload_start = source.index("const uploadVadChunk = useCallback")
    upload_end = source.index("const stopSpeechSegment = useCallback", upload_start)
    upload_block = source[upload_start:upload_end]

    assert "data.force_final" in upload_block
    assert "target_speaker_timeout" in upload_block
    assert "recorder.requestData()" in upload_block
    assert "recorder.stop()" in upload_block


def test_frontend_can_create_custom_family_persona():
    api_source = API.read_text(encoding="utf-8")
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    assert "export async function createPersona" in api_source
    assert "saveNewPersona" in hook_source
    assert "新增角色" in page_source
    assert "关系类型" in page_source
    assert "儿子" in page_source


def test_persona_asset_controls_match_direct_clone_flow():
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    assert "克隆家属语音" in page_source
    assert "personaAvatarExpanded" in page_source
    assert "personaAssetsExpanded" in page_source
    assert "setPersonaAvatarExpanded(false)" in page_source
    assert "setPersonaAssetsExpanded(false)" in page_source
    assert "我已确认获得亲属授权" not in page_source
    assert "uploadPersonaAvatarAsset(\n        selectedRoleId,\n        file,\n        true," in hook_source


def test_persona_voice_upload_input_stays_mounted_when_assets_panel_collapses():
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    voice_input_pos = page_source.index("ref={voiceUploadRef}")
    assets_panel_conditional_pos = page_source.index(
        "robot.selectedPersona && !robot.selectedPersona.is_builtin && personaAssetsExpanded ?"
    )

    assert voice_input_pos < assets_panel_conditional_pos
