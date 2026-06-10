from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
COMPOSER = ROOT / "frontend" / "src" / "components" / "Composer.tsx"
USE_CHAT_ROBOT = ROOT / "frontend" / "src" / "hooks" / "useChatRobot.ts"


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
