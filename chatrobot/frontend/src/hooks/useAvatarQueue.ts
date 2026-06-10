import { useCallback, useMemo, useRef, useState, type RefObject } from 'react';
import type { AvatarSegment, DigitalHumanState, StreamEvent } from '../types';
import { buildWsUrl } from '../config';
import { digitalHumanEngineLabel, isFlashHeadMode, publicUrl } from '../services/format';
import { pollVisionTask } from '../services/api';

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
  frameStreamActive: false,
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

function segmentDurationSeconds(segment: AvatarSegment | null, video: HTMLVideoElement): number {
  const videoDuration = Number(video.duration);
  if (Number.isFinite(videoDuration) && videoDuration > 0) return videoDuration;
  const audioDurationMs = Number(segment?.audio_duration_ms || 0);
  return audioDurationMs > 0 ? audioDurationMs / 1000 : 0;
}

export function useAvatarQueue(
  videoRef: RefObject<HTMLVideoElement | null>,
  standbyVideoRef?: RefObject<HTMLVideoElement | null>,
  canvasRef?: RefObject<HTMLCanvasElement | null>,
) {
  const [state, setState] = useState<DigitalHumanState>(initialState);
  const queueRef = useRef<AvatarSegment[]>([]);
  const mapRef = useRef(new Map<number, AvatarSegment>());
  const playingRef = useRef(false);
  const currentSegmentRef = useRef<AvatarSegment | null>(null);
  const awaitingPlaybackPermissionRef = useRef(false);
  const expectedRef = useRef(0);
  const socketRef = useRef<WebSocket | null>(null);
  const frameStreamPrimaryRef = useRef(false);
  const frameStreamActiveRef = useRef(false);
  const frameCountRef = useRef(0);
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
    frameStreamPrimaryRef.current = false;
    frameStreamActiveRef.current = false;
    frameCountRef.current = 0;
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
      const canvas = canvasRef?.current;
      const context = canvas?.getContext('2d');
      if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height);
    }
    setState((prev) => ({
      ...prev,
      videoUrl: keepVideo ? prev.videoUrl : '',
      finalVideoUrl: '',
      streamConnected: false,
      frameStreamActive: false,
      segmentMode: false,
      expectedIndex: 0,
      playing: false,
      queueSize: 0,
      currentSegment: undefined,
      preloadingSegment: undefined,
      activeVideoSlot: 'primary',
    }));
  }, [canvasRef, clearStartupTimer, standbyVideoRef, videoRef]);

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
    if (frameStreamActiveRef.current) return;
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

  const drawAvatarFrame = useCallback(async (data: StreamEvent) => {
    const encoded = typeof data.data === 'string' ? data.data : '';
    const canvas = canvasRef?.current;
    if (!encoded || !canvas) return;
    try {
      const mime = typeof data.mime === 'string' ? data.mime : 'image/jpeg';
      const response = await fetch(`data:${mime};base64,${encoded}`);
      const blob = await response.blob();
      const bitmap = await createImageBitmap(blob);
      const width = bitmap.width || canvas.width || 512;
      const height = bitmap.height || canvas.height || 512;
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      const context = canvas.getContext('2d');
      if (!context) {
        bitmap.close();
        return;
      }
      context.clearRect(0, 0, width, height);
      context.drawImage(bitmap, 0, 0, width, height);
      bitmap.close();
      frameStreamActiveRef.current = true;
      frameCountRef.current += 1;
      finalPlaybackOffsetRef.current = Number(data.frame_index || frameCountRef.current) / Math.max(1, Number(data.fps || 25));
      setState((prev) => ({
        ...prev,
        mode: String(data.mode || prev.mode || 'flashhead_2d'),
        streamConnected: true,
        frameStreamActive: true,
        videoUrl: '',
        segmentMode: true,
        playing: true,
        status: '实时帧',
        detail: `FlashHead WebSocket 帧流接收中：第 ${frameCountRef.current} 帧。`,
      }));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error || 'frame_decode_failed');
      setState((prev) => ({
        ...prev,
        status: '帧解码失败',
        detail: `FlashHead 帧解码失败，等待 mp4 fallback：${message}`,
      }));
    }
  }, [canvasRef]);

  const enqueueSegment = useCallback((event: StreamEvent) => {
    const segmentIndex = Number.isFinite(Number(event.segment_index)) ? Number(event.segment_index) : 0;
    const videoUrl = publicUrl(event.video_url || event.digital_human_video_url);
    if (!videoUrl) return;
    const frameStreamPrimary = event.frame_stream_primary === true || String(event.stream_mode || '').toLowerCase() === 'flashhead_frames';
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
      status: frameStreamPrimary ? '帧流备份就绪' : '片段就绪',
      detail: frameStreamPrimary
        ? `FlashHead mp4 分片第 ${segmentIndex + 1} 段已保存为 fallback。`
        : `${isFlashHeadMode(event.mode) ? 'FlashHead' : digitalHumanEngineLabel(event.mode)} 视频片段第 ${segmentIndex + 1} 段已就绪。`,
      queueSize: queueRef.current.length + mapRef.current.size,
    }));
    if (frameStreamPrimary && (frameStreamActiveRef.current || socketRef.current?.readyState === WebSocket.OPEN)) return;
    schedulePlayback();
  }, [flush, preloadSegment, schedulePlayback]);

  const startStream = useCallback((event: StreamEvent) => {
    const streamUrl = publicUrl(event.stream_url);
    if (!streamUrl) return;
    frameStreamPrimaryRef.current = String(event.stream_mode || '').toLowerCase() === 'flashhead_frames';
    frameStreamActiveRef.current = false;
    frameCountRef.current = 0;
    if (socketRef.current) socketRef.current.close();
    const socket = new WebSocket(buildWsUrl(streamUrl));
    socketRef.current = socket;
    socket.onopen = () => {
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || 'flashhead_2d'),
        streamConnected: true,
        frameStreamActive: false,
        status: frameStreamPrimaryRef.current ? '帧流连接中' : '实时流连接中',
        detail: frameStreamPrimaryRef.current
          ? 'FlashHead WebSocket 已连接，等待第一个推理 chunk 的 JPEG 帧。'
          : '实时连接已建立，等待视频帧或最终视频。',
      }));
    };
    socket.onmessage = (message) => {
      try {
        const data = JSON.parse(message.data || '{}') as StreamEvent;
        if (data.type === 'done' && data.video_url) enqueueSegment(data);
        if (data.type === 'frame') {
          void drawAvatarFrame(data);
        }
        if (data.type === 'warning') {
          setState((prev) => ({
            ...prev,
            status: '帧流告警',
            detail: String(data.message || data.detail || 'FlashHead 帧流出现告警，保留 mp4 fallback。'),
          }));
        }
      } catch {
        // Ignore non-JSON websocket messages.
      }
    };
    socket.onclose = () => {
      const hadFrames = frameCountRef.current > 0;
      frameStreamActiveRef.current = false;
      setState((prev) => ({
        ...prev,
        streamConnected: false,
        frameStreamActive: false,
        status: frameStreamPrimaryRef.current ? (hadFrames ? '帧流断开' : '等待 FlashHead 帧') : '实时流断开',
        detail: frameStreamPrimaryRef.current
          ? (hadFrames ? 'FlashHead WebSocket 已断开，尝试切换 mp4 fallback。' : '尚未收到 FlashHead 帧，尝试切换 mp4 fallback。')
          : prev.detail,
      }));
      schedulePlayback();
    };
  }, [drawAvatarFrame, enqueueSegment, schedulePlayback]);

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
      if (!frameStreamActiveRef.current && !playingRef.current && !awaitingPlaybackPermissionRef.current) void playNext();
      const doneDetail = `数字人片段完成：成功 ${event.success_segments || 0}，失败 ${event.failed_segments || 0}`;
      setState((prev) => ({
        ...prev,
        finalVideoUrl: finalVideoUrl || prev.finalVideoUrl,
        status: frameStreamActiveRef.current ? '实时帧' : (awaitingPlaybackPermissionRef.current ? '等待播放' : (playingRef.current || prev.playing ? '播放中' : '片段完成')),
        detail: awaitingPlaybackPermissionRef.current
          ? `${doneDetail}，当前视频片段已就绪，等待一次播放许可后继续播放后续片段。`
          : (frameStreamActiveRef.current ? `${doneDetail}，当前以 FlashHead 帧流为主显示。` : (playingRef.current || prev.playing ? `${doneDetail}，继续播放剩余片段。` : doneDetail)),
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
