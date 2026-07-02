from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AVATAR_QUEUE = ROOT / "frontend" / "src" / "hooks" / "useAvatarQueue.ts"
FRONTEND_NGINX = ROOT / "frontend" / "nginx.conf"


def test_avatar_queue_latches_browser_playback_permission_request():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "awaitingPlaybackPermissionRef" in source
    assert "if (!videoRef.current || playingRef.current || awaitingPlaybackPermissionRef.current) return;" in source
    assert "awaitingPlaybackPermissionRef.current = true;" in source
    assert "awaitingPlaybackPermissionRef.current = false;" in source


def test_avatar_video_sets_policy_friendly_muted_attributes_before_play():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "video.defaultMuted = true;" in source
    assert "video.setAttribute('muted', '');" in source
    assert "video.setAttribute('playsinline', '');" in source
    assert "video.preload = 'auto';" in source


def test_avatar_queue_does_not_report_all_play_failures_as_permission_waits():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "const playError = error instanceof Error ? error : new Error(String(error || 'video_play_failed'));" in source
    assert "if (playError.name === 'NotAllowedError')" in source
    assert "status: '播放失败'" in source
    assert "视频片段播放失败" in source


def test_avatar_queue_uses_startup_buffer_and_standby_preload():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "AVATAR_STARTUP_BUFFER_MS" in source
    assert "startupTimerRef" in source
    assert "standbyVideoRef" in source
    assert "preloadSegment" in source
    assert "canplaythrough" in source
    assert "canplay" in source


def test_avatar_queue_forwards_webrtc_relay_policy_to_peer_connection():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "event.ice_transport_policy" in source
    assert "iceTransportPolicy" in source
    assert "new RTCPeerConnection(peerConfig)" in source


def test_avatar_queue_sends_webrtc_interrupt_before_closing_signal_socket():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "type: 'webrtc_interrupt'" in source
    assert "sendWebrtcInterrupt();" in source
    assert source.index("sendWebrtcInterrupt();") < source.index("closePeerConnection();", source.index("const resetQueue"))


def test_avatar_queue_tracks_final_video_without_restarting_from_beginning():
    source = AVATAR_QUEUE.read_text(encoding="utf-8")

    assert "finalVideoUrl" in source
    assert "finalPlaybackOffsetRef" in source
    assert "maybeUseFinalVideoFallback" in source
    assert "const offset = finalPlaybackOffsetRef.current" in source
    assert "video.currentTime" in source
    assert "final_video_url" in source


def test_frontend_nginx_proxies_digital_human_outputs_to_vision_service():
    source = FRONTEND_NGINX.read_text(encoding="utf-8")

    assert "location /outputs/" in source
    assert "proxy_pass http://vision_service:8003/outputs/;" in source
    assert "location /vision/" in source
    assert "proxy_pass http://vision_service:8003/vision/;" in source
