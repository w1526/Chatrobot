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


def test_selected_persona_avatar_preview_overrides_session_face_preview():
    source = USE_CHAT_ROBOT.read_text(encoding="utf-8")

    assert "const rawUrl = selectedPersonaAvatarPreview || sessionFaceUrl || '';" in source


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
