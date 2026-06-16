from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
COMPOSER = ROOT / "frontend" / "src" / "components" / "Composer.tsx"
CHAT_PAGE = ROOT / "frontend" / "src" / "pages" / "ChatPage.tsx"
USE_CHAT_ROBOT = ROOT / "frontend" / "src" / "hooks" / "useChatRobot.ts"
API = ROOT / "frontend" / "src" / "services" / "api.ts"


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


def test_frontend_labels_react_decision_and_keeps_error_events_out_of_messages():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "ReACT 决策" in source
    assert "意图识别" not in source
    assert "正在由 ReACT 判断下一步" in source
    assert "event.type === 'error'" in source
    error_branch = source.split("event.type === 'error'", 1)[1].split("}", 1)[0]
    assert "appendMessage" not in error_branch


def test_frontend_mcp_status_uses_search_evidence_not_need_flag_only():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    format_source = (ROOT / "frontend" / "src" / "services" / "format.ts").read_text(encoding="utf-8")

    assert "function hasMcpSearchEvidence(event: StreamEvent): boolean" in source
    assert "const mcpSearchInvoked = hasMcpSearchEvidence(event);" in source
    assert "setStatus('mcp', mcpSearchInvoked ? 'success' : 'waiting'" in source
    assert "search_invoked: hasMcpSearchEvidence(event)" in source
    helper_source = source.split("function hasMcpSearchEvidence(event: StreamEvent): boolean", 1)[1].split("function summarizeMcp", 1)[0]
    assert "event.tool_used === true" in helper_source
    assert "event.need_external_search === true" not in helper_source
    assert "event.search_used === true" not in helper_source
    assert "search_invoked: '本轮已联网搜索'" in format_source
    assert "need_external_search: '联网路由标记'" in format_source


def test_selected_persona_avatar_preview_does_not_fallback_to_session_face_preview():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "const rawUrl = selectedPersonaAvatarPreview || '';" in source
    assert "sessionFaceUrl" not in source
    assert "uploadDigitalHumanFace" not in source
    assert "resetDigitalHumanFace" not in source


def test_frontend_can_create_custom_family_persona():
    api_source = API.read_text(encoding="utf-8")
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    assert "export async function createPersona" in api_source
    assert "saveNewPersona" in hook_source
    assert "新增角色" in page_source
    assert "关系类型" in page_source
    assert "儿子" in page_source


def test_frontend_exposes_relation_preset_chat_picker_and_uploads():
    api_source = API.read_text(encoding="utf-8")
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    for label in ["儿子", "女儿", "配偶", "儿媳", "女婿", "孙辈", "侄甥辈", "其他", "未知"]:
        assert label in page_source or label in hook_source
    assert "SELF" not in page_source
    assert "relation_presets" in api_source
    assert "materializePresetPersona" in api_source
    assert "selectedRelationCode" in hook_source
    assert "relation_code" in api_source
    assert "ensureSelectedPersonaId" in hook_source
    assert "uploadPersonaVoiceAsset(\n        personaId," in hook_source
    assert "uploadPersonaAvatarAsset(\n        personaId," in hook_source


def test_persona_asset_controls_match_direct_clone_flow():
    hook_source = USE_CHAT_ROBOT.read_text(encoding="utf-8")
    page_source = CHAT_PAGE.read_text(encoding="utf-8")

    assert "克隆家属语音" in page_source
    assert "头像源" not in page_source
    assert "FaceControls" not in page_source
    assert "personaAvatarExpanded" in page_source
    assert "personaAssetsExpanded" in page_source
    assert "setPersonaAvatarExpanded(false)" in page_source
    assert "setPersonaAssetsExpanded(false)" in page_source
    assert "我已确认获得亲属授权" not in page_source
    assert "uploadPersonaAvatarAsset(\n        personaId,\n        file,\n        true," in hook_source
