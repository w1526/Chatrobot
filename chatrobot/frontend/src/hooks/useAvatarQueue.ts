import { useCallback, useMemo, useRef, useState, type RefObject } from 'react';
import type { AvatarSegment, DigitalHumanState, StreamEvent } from '../types';
import { buildWsUrl } from '../config';
import { digitalHumanEngineLabel, isFlashHeadMode, publicUrl } from '../services/format';
import { pollVisionTask, postAvatarOffer } from '../services/api';

const AVATAR_STARTUP_BUFFER_MS = 450;
const AVATAR_NEAR_END_SWITCH_SECONDS = 0.12;

type VideoSlot = 'primary' | 'standby';

interface PreloadedSegment {
  segment_index: number;
  url: string;
  slot: VideoSlot;
}

const initialState: DigitalHumanState = {
  mode: 'flashhead_2d',
  status: '待命',
  detail: 'FlashHead 会话式分段数字人待命；语音片段会按顺序驱动视频生成。',
  faceUrl: '',
  videoUrl: '',
  streamConnected: false,
  webrtcConnected: false,
  segmentMode: false,
  expectedIndex: 0,
  playing: false,
  queueSize: 0,
  activeVideoSlot: 'primary',
};

function configureVideo(video: HTMLVideoElement, controls: boolean): void {
  video.autoplay = true;
  video.muted = true;
  video.defaultMuted = true;
  video.playsInline = true;
  video.setAttribute('muted', '');
  video.setAttribute('playsinline', '');
  video.preload = 'auto';
  video.controls = controls;
}

function clearVideo(video: HTMLVideoElement | null): void {
  if (!video) return;
  video.pause();
  video.onplay = null;
  video.onended = null;
  video.onerror = null;
  video.ontimeupdate = null;
  video.oncanplay = null;
  video.oncanplaythrough = null;
  video.onloadedmetadata = null;
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
}

function waitForIceGatheringComplete(peer: RTCPeerConnection): Promise<void> {
  if (peer.iceGatheringState === 'complete') return Promise.resolve();
  return new Promise((resolve) => {
    const timeout = window.setTimeout(() => {
      peer.removeEventListener('icegatheringstatechange', onStateChange);
      resolve();
    }, 1500);
    function onStateChange() {
      if (peer.iceGatheringState !== 'complete') return;
      window.clearTimeout(timeout);
      peer.removeEventListener('icegatheringstatechange', onStateChange);
      resolve();
    }
    peer.addEventListener('icegatheringstatechange', onStateChange);
  });
}

function segmentDurationSeconds(segment: AvatarSegment | null, video: HTMLVideoElement): number {
  const videoDuration = Number(video.duration);
  if (Number.isFinite(videoDuration) && videoDuration > 0) return videoDuration;
  const audioDurationMs = Number(segment?.audio_duration_ms || 0);
  return audioDurationMs > 0 ? audioDurationMs / 1000 : 0;
}

export function useAvatarQueue(
  videoRef: RefObject<HTMLVideoElement | null>,
  standbyVideoRef?: RefObject<HTMLVideoElement | null>,
) {
  const [state, setState] = useState<DigitalHumanState>(initialState);
  const queueRef = useRef<AvatarSegment[]>([]);
  const mapRef = useRef(new Map<number, AvatarSegment>());
  const playingRef = useRef(false);
  const currentSegmentRef = useRef<AvatarSegment | null>(null);
  const awaitingPlaybackPermissionRef = useRef(false);
  const expectedRef = useRef(0);
  const socketRef = useRef<WebSocket | null>(null);
  const peerRef = useRef<RTCPeerConnection | null>(null);
  const remoteStreamRef = useRef<MediaStream | null>(null);
  const startupTimerRef = useRef<number | null>(null);
  const activeSlotRef = useRef<VideoSlot>('primary');
  const preloadedRef = useRef<PreloadedSegment | null>(null);
  const switchingRef = useRef(false);
  const finalVideoUrlRef = useRef('');
  const finalPlaybackOffsetRef = useRef(0);
  const usingFinalVideoRef = useRef(false);

  const getVideo = useCallback((slot: VideoSlot) => {
    return slot === 'primary' ? videoRef.current : (standbyVideoRef?.current || null);
  }, [standbyVideoRef, videoRef]);

  const inactiveSlot = useCallback((): VideoSlot => (
    activeSlotRef.current === 'primary' ? 'standby' : 'primary'
  ), []);

  const clearStartupTimer = useCallback(() => {
    if (startupTimerRef.current !== null) {
      window.clearTimeout(startupTimerRef.current);
      startupTimerRef.current = null;
    }
  }, []);

  const closeWebrtc = useCallback(() => {
    if (peerRef.current) {
      peerRef.current.ontrack = null;
      peerRef.current.onconnectionstatechange = null;
      peerRef.current.close();
      peerRef.current = null;
    }
    if (remoteStreamRef.current) {
      remoteStreamRef.current.getTracks().forEach((track) => track.stop());
      remoteStreamRef.current = null;
    }
    if (videoRef.current?.srcObject) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    setState((prev) => ({ ...prev, webrtcConnected: false }));
  }, [videoRef]);

  const flush = useCallback(() => {
    while (mapRef.current.has(expectedRef.current)) {
      queueRef.current.push(mapRef.current.get(expectedRef.current)!);
      mapRef.current.delete(expectedRef.current);
      expectedRef.current += 1;
    }
  }, []);

  const preloadSegment = useCallback((segment?: AvatarSegment) => {
    const standby = standbyVideoRef?.current;
    if (!segment || !standby) {
      setState((prev) => ({ ...prev, preloadingSegment: undefined }));
      return;
    }
    const url = publicUrl(segment.video_url);
    if (!url) return;
    const slot = inactiveSlot();
    const video = getVideo(slot);
    if (!video) return;
    configureVideo(video, false);
    const markReady = () => {
      preloadedRef.current = { segment_index: segment.segment_index, url, slot };
      setState((prev) => ({
        ...prev,
        preloadingSegment: segment.segment_index,
        queueSize: queueRef.current.length + mapRef.current.size,
      }));
    };
    video.oncanplay = markReady;
    video.oncanplaythrough = markReady;
    if (video.getAttribute('src') !== url) {
      video.src = url;
      video.currentTime = 0;
      video.load();
    } else if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      markReady();
    }
  }, [getVideo, inactiveSlot, standbyVideoRef]);

  const maybeUseFinalVideoFallback = useCallback(async () => {
    const finalVideoUrl = finalVideoUrlRef.current;
    if (!finalVideoUrl || usingFinalVideoRef.current || playingRef.current || awaitingPlaybackPermissionRef.current) return false;
    const video = getVideo(activeSlotRef.current) || videoRef.current;
    if (!video) return false;
    usingFinalVideoRef.current = true;
    configureVideo(video, true);
    if (video.getAttribute('src') !== finalVideoUrl) {
      video.src = finalVideoUrl;
      video.load();
    }
    await new Promise<void>((resolve) => {
      if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
        resolve();
        return;
      }
      video.onloadedmetadata = () => resolve();
    });
    const duration = Number(video.duration);
    const offset = finalPlaybackOffsetRef.current;
    if (offset > 0) {
      video.currentTime = Number.isFinite(duration) && duration > 0
        ? Math.min(offset, Math.max(0, duration - 0.2))
        : offset;
    }
    playingRef.current = true;
    setState((prev) => ({
      ...prev,
      videoUrl: finalVideoUrl,
      finalVideoUrl,
      playing: true,
      status: '播放中',
      detail: `分片队列暂空，已从合并视频 ${finalPlaybackOffsetRef.current.toFixed(1)}s 处接管播放。`,
    }));
    await video.play().catch(() => {
      playingRef.current = false;
      usingFinalVideoRef.current = false;
    });
    return true;
  }, [getVideo, videoRef]);

  const resetQueue = useCallback((keepVideo = false) => {
    clearStartupTimer();
    closeWebrtc();
    queueRef.current = [];
    mapRef.current = new Map();
    playingRef.current = false;
    currentSegmentRef.current = null;
    awaitingPlaybackPermissionRef.current = false;
    expectedRef.current = 0;
    preloadedRef.current = null;
    switchingRef.current = false;
    finalVideoUrlRef.current = '';
    finalPlaybackOffsetRef.current = 0;
    usingFinalVideoRef.current = false;
    activeSlotRef.current = 'primary';
    if (socketRef.current) {
      socketRef.current.onopen = null;
      socketRef.current.onmessage = null;
      socketRef.current.onclose = null;
      socketRef.current.close();
      socketRef.current = null;
    }
    if (!keepVideo) {
      clearVideo(videoRef.current);
      clearVideo(standbyVideoRef?.current || null);
    }
    setState((prev) => ({
      ...prev,
      videoUrl: keepVideo ? prev.videoUrl : '',
      finalVideoUrl: '',
      streamConnected: false,
      webrtcConnected: false,
      segmentMode: false,
      expectedIndex: 0,
      playing: false,
      queueSize: 0,
      currentSegment: undefined,
      preloadingSegment: undefined,
      activeVideoSlot: 'primary',
    }));
  }, [clearStartupTimer, closeWebrtc, standbyVideoRef, videoRef]);

  const playNext = useCallback(async () => {
    if (!videoRef.current || playingRef.current || awaitingPlaybackPermissionRef.current) return;
    clearStartupTimer();
    flush();
    const next = currentSegmentRef.current || queueRef.current.shift();
    if (!next) {
      setState((prev) => ({
        ...prev,
        playing: false,
        queueSize: queueRef.current.length + mapRef.current.size,
        detail: prev.segmentMode ? '等待下一个 FlashHead 视频片段生成。' : prev.detail,
      }));
      void maybeUseFinalVideoFallback();
      return;
    }

    currentSegmentRef.current = next;
    playingRef.current = true;
    usingFinalVideoRef.current = false;
    const url = publicUrl(next.video_url);
    const preloaded = preloadedRef.current;
    const slot: VideoSlot = preloaded?.segment_index === next.segment_index && preloaded.url === url
      ? preloaded.slot
      : activeSlotRef.current;
    const video = getVideo(slot) || videoRef.current;
    activeSlotRef.current = slot;
    preloadedRef.current = null;
    configureVideo(video, true);
    if (video.getAttribute('src') !== url) {
      video.src = url;
      video.currentTime = 0;
      video.load();
    }

    const finishCurrent = () => {
      const segment = currentSegmentRef.current;
      if (switchingRef.current || !segment) return;
      switchingRef.current = true;
      finalPlaybackOffsetRef.current += segmentDurationSeconds(segment, video);
      currentSegmentRef.current = null;
      playingRef.current = false;
      awaitingPlaybackPermissionRef.current = false;
      void playNext().finally(() => {
        switchingRef.current = false;
      });
    };

    video.onplay = () => {
      awaitingPlaybackPermissionRef.current = false;
      playingRef.current = true;
      setState((prev) => ({ ...prev, playing: true, status: '播放中' }));
    };
    video.ontimeupdate = () => {
      const duration = Number(video.duration);
      if (!Number.isFinite(duration) || duration <= 0) return;
      if (duration - video.currentTime <= AVATAR_NEAR_END_SWITCH_SECONDS) finishCurrent();
    };
    video.onended = finishCurrent;
    video.onerror = () => {
      currentSegmentRef.current = null;
      playingRef.current = false;
      awaitingPlaybackPermissionRef.current = false;
      void playNext();
    };

    preloadSegment(queueRef.current[0]);
    setState((prev) => ({
      ...prev,
      mode: next.mode || prev.mode,
      videoUrl: url,
      playing: true,
      segmentMode: true,
      currentSegment: next.segment_index,
      queueSize: queueRef.current.length + mapRef.current.size,
      status: '播放中',
      activeVideoSlot: slot,
      detail: `${digitalHumanEngineLabel(next.mode)}正在播放第 ${next.segment_index + 1} 段`,
    }));

    await video.play().catch((error) => {
      const playError = error instanceof Error ? error : new Error(String(error || 'video_play_failed'));
      playingRef.current = false;
      if (playError.name === 'NotAllowedError') {
        awaitingPlaybackPermissionRef.current = true;
        setState((prev) => ({
          ...prev,
          playing: false,
          status: '等待播放',
          queueSize: queueRef.current.length + mapRef.current.size,
          detail: `视频片段第 ${next.segment_index + 1} 段已就绪，正在等待浏览器播放许可。`,
        }));
        return;
      }
      currentSegmentRef.current = null;
      awaitingPlaybackPermissionRef.current = false;
      setState((prev) => ({
        ...prev,
        playing: false,
        status: '播放失败',
        queueSize: queueRef.current.length + mapRef.current.size,
        detail: `视频片段播放失败：${playError.name || 'Error'} ${playError.message || ''}`.trim(),
      }));
      void playNext();
    });
  }, [clearStartupTimer, flush, getVideo, maybeUseFinalVideoFallback, preloadSegment, videoRef]);

  const schedulePlayback = useCallback(() => {
    if (playingRef.current || awaitingPlaybackPermissionRef.current) return;
    flush();
    if (!queueRef.current.length) return;
    if (queueRef.current[0]?.segment_index === 0 && queueRef.current.length < 2 && startupTimerRef.current === null) {
      startupTimerRef.current = window.setTimeout(() => {
        startupTimerRef.current = null;
        void playNext();
      }, AVATAR_STARTUP_BUFFER_MS);
      return;
    }
    void playNext();
  }, [flush, playNext]);

  const enqueueSegment = useCallback((event: StreamEvent) => {
    const segmentIndex = Number.isFinite(Number(event.segment_index)) ? Number(event.segment_index) : 0;
    const videoUrl = publicUrl(event.video_url || event.digital_human_video_url);
    if (!videoUrl) return;
    mapRef.current.set(segmentIndex, {
      ...event,
      segment_index: segmentIndex,
      video_url: videoUrl,
      mode: String(event.mode || 'flashhead_2d'),
    });
    flush();
    preloadSegment(queueRef.current[0]);
    setState((prev) => ({
      ...prev,
      mode: String(event.mode || prev.mode || 'flashhead_2d'),
      flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
      segmentMode: true,
      status: '片段就绪',
      detail: `${isFlashHeadMode(event.mode) ? 'FlashHead' : digitalHumanEngineLabel(event.mode)} 视频片段第 ${segmentIndex + 1} 段已就绪。`,
      queueSize: queueRef.current.length + mapRef.current.size,
    }));
    schedulePlayback();
  }, [flush, preloadSegment, schedulePlayback]);

  const startWebrtc = useCallback(async (event: StreamEvent) => {
    const webrtc = event.webrtc && typeof event.webrtc === 'object' ? event.webrtc as Record<string, unknown> : {};
    const offerUrl = String(event.offer_url || webrtc.offer_url || '');
    if (!offerUrl || !videoRef.current) {
      setState((prev) => ({
        ...prev,
        streamConnected: false,
        webrtcConnected: false,
        status: '实时流不可用',
        detail: 'LiveTalking WebRTC 缺少 offer_url 或视频容器，等待 fallback。',
      }));
      return;
    }

    closeWebrtc();
    const video = videoRef.current;
    configureVideo(video, true);
    video.muted = false;
    video.defaultMuted = false;

    const peer = new RTCPeerConnection();
    const remoteStream = new MediaStream();
    peerRef.current = peer;
    remoteStreamRef.current = remoteStream;
    peer.addTransceiver('video', { direction: 'recvonly' });
    peer.addTransceiver('audio', { direction: 'recvonly' });
    peer.ontrack = (trackEvent) => {
      const incoming = trackEvent.streams[0];
      if (incoming) {
        incoming.getTracks().forEach((track) => {
          if (!remoteStream.getTracks().some((item) => item.id === track.id)) remoteStream.addTrack(track);
        });
      } else if (!remoteStream.getTracks().some((item) => item.id === trackEvent.track.id)) {
        remoteStream.addTrack(trackEvent.track);
      }
      video.srcObject = remoteStream;
      void video.play().catch(() => {
        setState((prev) => ({
          ...prev,
          status: '等待播放',
          detail: 'LiveTalking WebRTC 媒体流已连接，等待浏览器播放许可。',
        }));
      });
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || 'livetalking_musetalk'),
        streamConnected: true,
        webrtcConnected: true,
        videoUrl: '',
        segmentMode: false,
        status: '实时播放中',
        detail: 'LiveTalking WebRTC 远端媒体流已接入。',
      }));
    };
    peer.onconnectionstatechange = () => {
      if (peer.connectionState === 'failed' || peer.connectionState === 'closed' || peer.connectionState === 'disconnected') {
        setState((prev) => ({
          ...prev,
          streamConnected: false,
          webrtcConnected: false,
          status: '实时流断开',
          detail: `LiveTalking WebRTC 连接状态：${peer.connectionState}`,
        }));
      }
    };

    setState((prev) => ({
      ...prev,
      mode: String(event.mode || 'livetalking_musetalk'),
      streamConnected: true,
      webrtcConnected: false,
      segmentMode: false,
      status: '实时流连接中',
      detail: '正在和 LiveTalking 建立 WebRTC 连接。',
    }));

    try {
      const offer = await peer.createOffer();
      await peer.setLocalDescription(offer);
      await waitForIceGatheringComplete(peer);
      const local = peer.localDescription || offer;
      const answerPayload = await postAvatarOffer(offerUrl, {
        type: local.type,
        sdp: local.sdp,
        session_id: event.session_id || webrtc.session_id || '',
        task_id: event.task_id || '',
      });
      const answer = answerPayload.answer && typeof answerPayload.answer === 'object'
        ? answerPayload.answer as Record<string, unknown>
        : answerPayload;
      const sdp = String(answer.sdp || '');
      const type = String(answer.type || 'answer') as RTCSdpType;
      if (!sdp) throw new Error(String(answerPayload.message || 'missing_webrtc_answer_sdp'));
      await peer.setRemoteDescription({ type, sdp });
    } catch (error) {
      closeWebrtc();
      const message = error instanceof Error ? error.message : String(error || 'webrtc_failed');
      setState((prev) => ({
        ...prev,
        streamConnected: false,
        webrtcConnected: false,
        status: '实时流失败',
        detail: `LiveTalking WebRTC 建立失败：${message}`,
      }));
    }
  }, [closeWebrtc, videoRef]);

  const startStream = useCallback((event: StreamEvent) => {
    if (String(event.stream_mode || '').toLowerCase() === 'webrtc' || event.offer_url || event.webrtc?.offer_url) {
      void startWebrtc(event);
      return;
    }
    const streamUrl = publicUrl(event.stream_url);
    if (!streamUrl) return;
    if (socketRef.current) socketRef.current.close();
    const socket = new WebSocket(buildWsUrl(streamUrl));
    socketRef.current = socket;
    socket.onopen = () => {
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || 'livetalking_musetalk'),
        streamConnected: true,
        status: '实时流连接中',
        detail: 'MuseTalk 实时连接已建立，等待实时帧或最终视频。',
      }));
    };
    socket.onmessage = (message) => {
      try {
        const data = JSON.parse(message.data || '{}') as StreamEvent;
        if (data.type === 'done' && data.video_url) enqueueSegment(data);
        if (data.type === 'frame') {
          setState((prev) => ({ ...prev, status: '实时帧', detail: 'MuseTalk 实时视频帧接收中。' }));
        }
      } catch {
        // Ignore non-JSON websocket messages.
      }
    };
    socket.onclose = () => setState((prev) => ({ ...prev, streamConnected: false }));
  }, [enqueueSegment, startWebrtc]);

  const handleDigitalHumanEvent = useCallback((event: StreamEvent) => {
    if (event.type === 'digital_human_start') {
      resetQueue(false);
      if (event.stream_url) startStream(event);
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || prev.mode),
        flashheadSessionId: String(event.flashhead_session_id || ''),
        segmentMode: !!event.segment_mode,
        status: '生成中',
        detail: String(event.message || (isFlashHeadMode(event.mode) ? 'FlashHead 会话已启动，等待音频片段。' : '数字人链路已启动。')),
      }));
    }
    if (event.type === 'digital_human_stream') {
      startStream(event);
      if (event.task_id) void pollVisionTask(String(event.task_id), String(event.poll_url || '')).then((data) => {
        if (data.video_url) enqueueSegment(data as StreamEvent);
      });
    }
    if (event.type === 'digital_human_segment_queued') {
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || prev.mode),
        flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
        segmentMode: true,
        status: '片段提交',
        detail: String(event.message || '语音片段已提交给数字人服务。'),
      }));
    }
    if (event.type === 'digital_human_segment') enqueueSegment(event);
    if (event.type === 'digital_human_segment_error') {
      setState((prev) => ({
        ...prev,
        status: '片段失败',
        detail: String(event.error || event.message || '视频片段生成失败，继续等待后续片段。'),
      }));
    }
    if (event.type === 'digital_human_segment_done') {
      const finish = (event.finish && typeof event.finish === 'object' ? event.finish as Record<string, unknown> : {}) || {};
      const finalVideoUrl = publicUrl(event.final_video_url || finish.final_video_url);
      if (finalVideoUrl) finalVideoUrlRef.current = finalVideoUrl;
      if (!playingRef.current && !awaitingPlaybackPermissionRef.current) void playNext();
      const doneDetail = `数字人片段完成：成功 ${event.success_segments || 0}，失败 ${event.failed_segments || 0}`;
      setState((prev) => ({
        ...prev,
        finalVideoUrl: finalVideoUrl || prev.finalVideoUrl,
        status: awaitingPlaybackPermissionRef.current ? '等待播放' : (playingRef.current || prev.playing ? '播放中' : '片段完成'),
        detail: awaitingPlaybackPermissionRef.current
          ? `${doneDetail}，当前视频片段已就绪，等待一次播放许可后继续播放后续片段。`
          : (playingRef.current || prev.playing ? `${doneDetail}，继续播放剩余片段。` : doneDetail),
      }));
    }
    if (event.type === 'digital_human_done' || (event.digital_human && typeof event.digital_human === 'object')) {
      const payload = (event.digital_human as StreamEvent) || event;
      const videoUrl = publicUrl(payload.video_url || payload.digital_human_video_url);
      if (payload.stream_url) startStream(payload);
      if (payload.segment_mode_active) {
        setState((prev) => ({ ...prev, segmentMode: true, detail: String(payload.message || '数字人分段模式已启动。') }));
      } else if (videoUrl) {
        enqueueSegment({ ...payload, type: 'digital_human_segment', segment_index: Number(payload.segment_index || 0), video_url: videoUrl });
      }
    }
  }, [enqueueSegment, playNext, resetQueue, startStream]);

  const setFace = useCallback((url: string) => {
    const nextStatus = url ? '头像已启用' : '默认形象';
    const nextDetail = url ? '真人参考照片已启用；FlashHead 将使用该头像初始化会话。' : '已切回默认数字人形象。';
    setState((prev) => {
      if (prev.faceUrl === url && prev.status === nextStatus && prev.detail === nextDetail) return prev;
      return {
        ...prev,
        faceUrl: url,
        status: nextStatus,
        detail: nextDetail,
      };
    });
  }, []);

  return useMemo(
    () => ({ state, resetQueue, handleDigitalHumanEvent, setFace }),
    [handleDigitalHumanEvent, resetQueue, setFace, state],
  );
}
