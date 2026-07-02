import { useCallback, useMemo, useRef, useState, type RefObject } from 'react';
import type { AvatarSegment, DigitalHumanState, StreamEvent } from '../types';
import { buildWsUrl } from '../config';
import { digitalHumanEngineLabel, isFlashHeadMode, publicUrl } from '../services/format';
import { pollVisionTask } from '../services/api';

const AVATAR_STARTUP_BUFFER_MS = 450;
const AVATAR_NEAR_END_SWITCH_SECONDS = 0.12;
const AV_WS_HEADER_BYTES = 24;
const AV_WS_KIND_AUDIO = 1;
const AV_WS_KIND_VIDEO = 2;
const AV_WS_DEFAULT_SAMPLE_RATE = 24000;
const AV_WS_DEFAULT_FPS = 25;

type VideoSlot = 'primary' | 'standby';

interface PreloadedSegment {
  segment_index: number;
  url: string;
  slot: VideoSlot;
}

interface AvatarStreamContext {
  person_id?: string;
  client_turn_id?: number;
  turn_id?: number;
  stream_id?: string;
  input_stream_id?: string;
}

interface AvMediaHeader {
  version: number;
  kind: number;
  channels: number;
  sequence: number;
  ptsMs: number;
  sampleRate: number;
  frameIndex: number;
  payloadSize: number;
}

interface PendingAvAudioChunk {
  payload: ArrayBuffer;
  header: AvMediaHeader;
}

const initialState: DigitalHumanState = {
  mode: 'flashhead_2d',
  status: '待命',
  detail: 'FlashHead 会话式分段数字人待命；语音片段会按顺序驱动视频生成。',
  faceUrl: '',
  videoUrl: '',
  streamConnected: false,
  webrtcConnected: false,
  webrtcPending: false,
  frameStreamActive: false,
  segmentMode: false,
  expectedIndex: 0,
  playing: false,
  queueSize: 0,
  activeVideoSlot: 'primary',
};

function parseAvMediaHeader(buffer: ArrayBuffer): AvMediaHeader | null {
  if (buffer.byteLength < AV_WS_HEADER_BYTES) return null;
  const view = new DataView(buffer, 0, AV_WS_HEADER_BYTES);
  return {
    version: view.getUint8(0),
    kind: view.getUint8(1),
    channels: view.getUint16(2, false),
    sequence: view.getUint32(4, false),
    ptsMs: view.getUint32(8, false),
    sampleRate: view.getUint32(12, false),
    frameIndex: view.getUint32(16, false),
    payloadSize: view.getUint32(20, false),
  };
}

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

function configureWebrtcVideo(video: HTMLVideoElement): void {
  video.autoplay = true;
  video.muted = false;
  video.defaultMuted = false;
  video.removeAttribute('muted');
  video.playsInline = true;
  video.setAttribute('playsinline', '');
  video.preload = 'auto';
  video.controls = true;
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
  const peerRef = useRef<RTCPeerConnection | null>(null);
  const remoteStreamRef = useRef<MediaStream | null>(null);
  const currentStreamUrlRef = useRef('');
  const webrtcStartedRef = useRef(false);
  const webrtcConnectedRef = useRef(false);
  const avWsPrimaryRef = useRef(false);
  const avAudioContextRef = useRef<AudioContext | null>(null);
  const avNextAudioTimeRef = useRef(0);
  const avAudioClockStartTimeRef = useRef<number | null>(null);
  const avScheduledSamplesRef = useRef(0);
  const avSampleRateRef = useRef(AV_WS_DEFAULT_SAMPLE_RATE);
  const avChannelsRef = useRef(1);
  const avFpsRef = useRef(AV_WS_DEFAULT_FPS);
  const avVideoFrameBufferRef = useRef(new Map<number, ImageBitmap>());
  const pendingAvAudioRef = useRef<PendingAvAudioChunk[]>([]);
  const avLastRenderedFrameIndexRef = useRef(-1);
  const avDroppedFramesRef = useRef(0);
  const avRenderLoopRef = useRef<number | null>(null);
  const avLastStatusAtRef = useRef(0);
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
  const activeContextRef = useRef<AvatarStreamContext>({});

  const setActiveContext = useCallback((context: AvatarStreamContext) => {
    activeContextRef.current = { ...activeContextRef.current, ...context };
  }, []);

  const isActiveEvent = useCallback((event: StreamEvent) => {
    const active = activeContextRef.current;
    const eventPersonId = String(event.person_id || '');
    if (active.person_id && eventPersonId && eventPersonId !== active.person_id) return false;
    const eventClientTurnId = Number(event.client_turn_id || 0);
    if (active.client_turn_id && eventClientTurnId && eventClientTurnId !== active.client_turn_id) return false;
    const eventTurnId = Number(event.turn_id || 0);
    if (active.turn_id && eventTurnId && eventTurnId !== active.turn_id) return false;
    const eventStreamId = String(event.stream_id || '');
    if (active.stream_id && eventStreamId && eventStreamId !== active.stream_id) return false;
    const eventInputStreamId = String(event.input_stream_id || '');
    if (active.input_stream_id && eventInputStreamId && eventInputStreamId !== active.input_stream_id) return false;
    return true;
  }, []);

  const getVideo = useCallback((slot: VideoSlot) => {
    return slot === 'primary' ? videoRef.current : (standbyVideoRef?.current || null);
  }, [standbyVideoRef, videoRef]);

  const sendWebrtcInterrupt = useCallback(() => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    if (!webrtcStartedRef.current && !webrtcConnectedRef.current) return;
    try {
      socket.send(JSON.stringify({ type: 'webrtc_interrupt' }));
    } catch {
      // Best-effort cleanup signal before closing the local connection.
    }
  }, []);

  const closePeerConnection = useCallback(() => {
    peerRef.current?.close();
    peerRef.current = null;
    remoteStreamRef.current?.getTracks().forEach((track) => track.stop());
    remoteStreamRef.current = null;
    webrtcStartedRef.current = false;
    webrtcConnectedRef.current = false;
  }, []);

  const clearAvVideoFrames = useCallback(() => {
    avVideoFrameBufferRef.current.forEach((bitmap) => {
      try {
        bitmap.close();
      } catch {
        // Some browsers may already have released the bitmap.
      }
    });
    avVideoFrameBufferRef.current.clear();
  }, []);

  const closeAvPlayback = useCallback(() => {
    avWsPrimaryRef.current = false;
    if (avRenderLoopRef.current !== null) {
      window.cancelAnimationFrame(avRenderLoopRef.current);
      avRenderLoopRef.current = null;
    }
    const audioContext = avAudioContextRef.current;
    avAudioContextRef.current = null;
    if (audioContext && audioContext.state !== 'closed') {
      void audioContext.close().catch(() => undefined);
    }
    avNextAudioTimeRef.current = 0;
    avAudioClockStartTimeRef.current = null;
    avScheduledSamplesRef.current = 0;
    avSampleRateRef.current = AV_WS_DEFAULT_SAMPLE_RATE;
    avChannelsRef.current = 1;
    avFpsRef.current = AV_WS_DEFAULT_FPS;
    avLastRenderedFrameIndexRef.current = -1;
    avDroppedFramesRef.current = 0;
    avLastStatusAtRef.current = 0;
    pendingAvAudioRef.current = [];
    clearAvVideoFrames();
  }, [clearAvVideoFrames]);

  const renderAvFrame = useCallback(() => {
    if (!avWsPrimaryRef.current) {
      avRenderLoopRef.current = null;
      return;
    }
    const audioContext = avAudioContextRef.current;
    const audioStartTime = avAudioClockStartTimeRef.current;
    const playedSamples = audioContext && audioStartTime !== null
      ? Math.min(
        avScheduledSamplesRef.current,
        Math.max(0, Math.floor((audioContext.currentTime - audioStartTime) * avSampleRateRef.current)),
      )
      : 0;
    const targetFrameIndex = Math.round((playedSamples / Math.max(1, avSampleRateRef.current)) * avFpsRef.current);
    let chosenIndex = -1;
    avVideoFrameBufferRef.current.forEach((_bitmap, frameIndex) => {
      if (frameIndex <= targetFrameIndex && frameIndex > chosenIndex) chosenIndex = frameIndex;
    });

    if (chosenIndex >= 0 && chosenIndex !== avLastRenderedFrameIndexRef.current) {
      const bitmap = avVideoFrameBufferRef.current.get(chosenIndex);
      const canvas = canvasRef?.current;
      const context = canvas?.getContext('2d');
      if (bitmap && canvas && context) {
        const width = bitmap.width || canvas.width || 512;
        const height = bitmap.height || canvas.height || 512;
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
        context.clearRect(0, 0, width, height);
        context.drawImage(bitmap, 0, 0, width, height);
        frameStreamActiveRef.current = true;
        avLastRenderedFrameIndexRef.current = chosenIndex;
        finalPlaybackOffsetRef.current = playedSamples / Math.max(1, avSampleRateRef.current);
      }
    }

    avVideoFrameBufferRef.current.forEach((bitmap, frameIndex) => {
      if (frameIndex < avLastRenderedFrameIndexRef.current) {
        try {
          bitmap.close();
        } catch {
          // Bitmap already released.
        }
        avVideoFrameBufferRef.current.delete(frameIndex);
        avDroppedFramesRef.current += 1;
      }
    });

    const now = performance.now();
    if (now - avLastStatusAtRef.current > 250) {
      avLastStatusAtRef.current = now;
      setState((prev) => ({
        ...prev,
        streamConnected: true,
        frameStreamActive: true,
        segmentMode: true,
        playing: avScheduledSamplesRef.current > 0,
        status: 'A/V WebSocket',
        detail: `A/V WebSocket 音频主时钟：目标帧 ${targetFrameIndex}，已渲染 ${avLastRenderedFrameIndexRef.current >= 0 ? avLastRenderedFrameIndexRef.current : '-'}，丢帧 ${avDroppedFramesRef.current}。`,
        avPlayedSamples: playedSamples,
        avTargetFrameIndex: targetFrameIndex,
        avRenderedFrameIndex: avLastRenderedFrameIndexRef.current,
        avDroppedFrames: avDroppedFramesRef.current,
      }));
    }
    avRenderLoopRef.current = window.requestAnimationFrame(renderAvFrame);
  }, [canvasRef]);

  const ensureAvRenderLoop = useCallback(() => {
    if (avRenderLoopRef.current === null) {
      avRenderLoopRef.current = window.requestAnimationFrame(renderAvFrame);
    }
  }, [renderAvFrame]);

  const scheduleAvAudio = useCallback(async (payload: ArrayBuffer, header: AvMediaHeader) => {
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) {
      setState((prev) => ({ ...prev, status: 'A/V 音频不可用', detail: '当前浏览器不支持 AudioContext，无法播放 ws_av_clocked PCM。' }));
      return;
    }
    const sampleRate = Math.max(1, Number(header.sampleRate || avSampleRateRef.current || AV_WS_DEFAULT_SAMPLE_RATE));
    const channels = Math.max(1, Number(header.channels || avChannelsRef.current || 1));
    if (!avAudioContextRef.current || avAudioContextRef.current.state === 'closed' || avSampleRateRef.current !== sampleRate) {
      const oldContext = avAudioContextRef.current;
      if (oldContext && oldContext.state !== 'closed') await oldContext.close().catch(() => undefined);
      avAudioContextRef.current = new AudioContextCtor({ sampleRate });
      avNextAudioTimeRef.current = 0;
      avAudioClockStartTimeRef.current = null;
      avScheduledSamplesRef.current = 0;
    }
    const audioContext = avAudioContextRef.current;
    avSampleRateRef.current = sampleRate;
    avChannelsRef.current = channels;
    if (audioContext.state === 'suspended') await audioContext.resume().catch(() => undefined);
    const frameCount = Math.floor(payload.byteLength / 2 / channels);
    if (frameCount <= 0) return;
    const pcmView = new DataView(payload);
    const audioBuffer = audioContext.createBuffer(channels, frameCount, sampleRate);
    for (let channel = 0; channel < channels; channel += 1) {
      const output = audioBuffer.getChannelData(channel);
      for (let frame = 0; frame < frameCount; frame += 1) {
        const sampleOffset = (frame * channels + channel) * 2;
        output[frame] = pcmView.getInt16(sampleOffset, true) / 32768;
      }
    }
    const source = audioContext.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioContext.destination);
    const startAt = Math.max(audioContext.currentTime + 0.04, avNextAudioTimeRef.current || 0);
    if (avAudioClockStartTimeRef.current === null) avAudioClockStartTimeRef.current = startAt;
    source.start(startAt);
    avNextAudioTimeRef.current = startAt + frameCount / sampleRate;
    avScheduledSamplesRef.current += frameCount;
    ensureAvRenderLoop();
  }, [ensureAvRenderLoop]);

  const hasUsableAvVideoFrame = useCallback(() => avVideoFrameBufferRef.current.size > 0, []);

  const flushPendingAvAudio = useCallback(async () => {
    if (!hasUsableAvVideoFrame()) return;
    const pending = pendingAvAudioRef.current.splice(0);
    for (const item of pending) {
      await scheduleAvAudio(item.payload, item.header);
    }
  }, [hasUsableAvVideoFrame, scheduleAvAudio]);

  const storeAvVideoFrame = useCallback(async (payload: ArrayBuffer, header: AvMediaHeader) => {
    if (header.frameIndex < avLastRenderedFrameIndexRef.current) {
      avDroppedFramesRef.current += 1;
      return;
    }
    try {
      const blob = new Blob([payload], { type: 'image/jpeg' });
      const bitmap = await createImageBitmap(blob);
      const old = avVideoFrameBufferRef.current.get(header.frameIndex);
      if (old) old.close();
      avVideoFrameBufferRef.current.set(header.frameIndex, bitmap);
      frameCountRef.current += 1;
      ensureAvRenderLoop();
      void flushPendingAvAudio();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error || 'jpeg_decode_failed');
      setState((prev) => ({ ...prev, status: 'A/V 视频解码失败', detail: `ws_av_clocked JPEG 解码失败：${message}` }));
    }
  }, [ensureAvRenderLoop, flushPendingAvAudio]);

  const handleAvMediaMessage = useCallback(async (buffer: ArrayBuffer) => {
    const header = parseAvMediaHeader(buffer);
    if (!header || header.version !== 1) return;
    const payload = buffer.slice(AV_WS_HEADER_BYTES);
    if (payload.byteLength !== header.payloadSize) {
      setState((prev) => ({ ...prev, status: 'A/V 包长度异常', detail: `payload_size=${header.payloadSize} actual=${payload.byteLength}` }));
      return;
    }
    const kind = header.kind;
    if (kind === AV_WS_KIND_AUDIO) {
      pendingAvAudioRef.current.push({ payload, header });
      await flushPendingAvAudio();
      return;
    }
    if (kind === AV_WS_KIND_VIDEO) {
      await storeAvVideoFrame(payload, header);
    }
  }, [scheduleAvAudio, storeAvVideoFrame]);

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
    currentStreamUrlRef.current = '';
    closeAvPlayback();
    frameStreamPrimaryRef.current = false;
    frameStreamActiveRef.current = false;
    frameCountRef.current = 0;
    sendWebrtcInterrupt();
    closePeerConnection();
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
      webrtcConnected: false,
      webrtcPending: false,
      frameStreamActive: false,
      segmentMode: false,
      expectedIndex: 0,
      playing: false,
      queueSize: 0,
      currentSegment: undefined,
      preloadingSegment: undefined,
      activeVideoSlot: 'primary',
      avPlayedSamples: 0,
      avTargetFrameIndex: 0,
      avRenderedFrameIndex: -1,
      avDroppedFrames: 0,
    }));
  }, [canvasRef, clearStartupTimer, closeAvPlayback, closePeerConnection, sendWebrtcInterrupt, standbyVideoRef, videoRef]);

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

  const startWebrtc = useCallback(async (socket: WebSocket, event: StreamEvent) => {
    if (!window.RTCPeerConnection) {
      setState((prev) => ({
        ...prev,
        webrtcPending: false,
        webrtcConnected: false,
        status: 'WebRTC 不可用',
        detail: '当前浏览器不支持 WebRTC，等待 FlashHead frame fallback。',
      }));
      return;
    }
    closePeerConnection();
    webrtcStartedRef.current = true;
    const iceServers = Array.isArray(event.ice_servers) ? event.ice_servers : [];
    const iceTransportPolicy = event.ice_transport_policy === 'relay' || event.ice_transport_policy === 'all' ? event.ice_transport_policy : undefined;
    const peerConfig: RTCConfiguration = iceTransportPolicy ? { iceServers, iceTransportPolicy } : { iceServers };
    const peer = new RTCPeerConnection(peerConfig);
    peerRef.current = peer;
    const remoteStream = new MediaStream();
    remoteStreamRef.current = remoteStream;

    peer.ontrack = (trackEvent) => {
      const video = videoRef.current;
      if (!video) return;
      trackEvent.streams[0]?.getTracks().forEach((track) => {
        if (!remoteStream.getTracks().some((item) => item.id === track.id)) remoteStream.addTrack(track);
      });
      if (!trackEvent.streams.length && !remoteStream.getTracks().some((item) => item.id === trackEvent.track.id)) {
        remoteStream.addTrack(trackEvent.track);
      }
      configureWebrtcVideo(video);
      if (video.srcObject !== remoteStream) video.srcObject = remoteStream;
      void video.play().catch(() => undefined);
      webrtcConnectedRef.current = true;
      setState((prev) => ({
        ...prev,
        streamConnected: true,
        webrtcPending: false,
        webrtcConnected: true,
        frameStreamActive: false,
        segmentMode: true,
        playing: true,
        status: 'WebRTC',
        detail: 'FlashHead WebRTC 连续音视频流播放中。',
      }));
    };

    peer.onicecandidate = (candidateEvent) => {
      if (socket.readyState !== WebSocket.OPEN) return;
      socket.send(JSON.stringify({
        type: 'webrtc_ice',
        candidate: candidateEvent.candidate ? candidateEvent.candidate.toJSON() : null,
      }));
    };

    peer.onconnectionstatechange = () => {
      const state = peer.connectionState;
      if (state === 'connected') {
        webrtcConnectedRef.current = true;
        setState((prev) => ({
          ...prev,
          streamConnected: true,
          webrtcPending: false,
          webrtcConnected: true,
          status: 'WebRTC',
          detail: 'FlashHead WebRTC 连续音视频流已连接。',
        }));
      }
      if (state === 'failed' || state === 'closed' || state === 'disconnected') {
        webrtcConnectedRef.current = false;
        setState((prev) => ({
          ...prev,
          webrtcPending: false,
          webrtcConnected: false,
          status: 'WebRTC 断开',
          detail: 'WebRTC 已断开，等待 FlashHead frame/mp4 fallback。',
        }));
        schedulePlayback();
      }
    };

    peer.addTransceiver('video', { direction: 'recvonly' });
    peer.addTransceiver('audio', { direction: 'recvonly' });
    const offer = await peer.createOffer();
    await peer.setLocalDescription(offer);
    socket.send(JSON.stringify({
      type: 'webrtc_offer',
      sdp: offer.sdp,
      sdp_type: offer.type,
      flashhead_session_id: event.flashhead_session_id || '',
    }));
    setState((prev) => ({
      ...prev,
      streamConnected: true,
      webrtcPending: true,
      webrtcConnected: false,
      status: 'WebRTC 连接中',
      detail: 'WebRTC offer 已发送，等待 FlashHead answer。',
    }));
  }, [closePeerConnection, schedulePlayback, videoRef]);

  const startStream = useCallback((event: StreamEvent) => {
    const streamUrl = publicUrl(event.stream_url);
    if (!streamUrl) return;
    const streamMode = String(event.stream_mode || '').toLowerCase();
    const webrtcPrimary = event.webrtc_primary === true || streamMode === 'webrtc';
    const avWsPrimary = streamMode === 'ws_av_clocked';
    const frameStreamPrimary = streamMode === 'flashhead_frames';
    const existingSocket = socketRef.current;
    const sameStreamSocketReusable = (
      currentStreamUrlRef.current === streamUrl
      && !!existingSocket
      && (
        existingSocket.readyState === WebSocket.OPEN
        || existingSocket.readyState === WebSocket.CONNECTING
      )
    );
    if (sameStreamSocketReusable && frameStreamPrimary) {
      frameStreamPrimaryRef.current = true;
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || prev.mode || 'flashhead_2d'),
        flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
        streamConnected: existingSocket.readyState === WebSocket.OPEN,
        segmentMode: true,
        status: frameStreamActiveRef.current ? '实时帧' : (existingSocket.readyState === WebSocket.OPEN ? prev.status : '帧流连接中'),
      }));
      return;
    }
    if (sameStreamSocketReusable && webrtcPrimary && (webrtcStartedRef.current || existingSocket.readyState === WebSocket.CONNECTING)) {
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || prev.mode || 'flashhead_2d'),
        flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
        segmentMode: true,
        webrtcPending: !webrtcConnectedRef.current,
        status: webrtcConnectedRef.current ? 'WebRTC' : prev.status,
      }));
      return;
    }
    if (sameStreamSocketReusable && avWsPrimary) {
      avWsPrimaryRef.current = true;
      ensureAvRenderLoop();
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || prev.mode || 'flashhead_2d'),
        flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
        streamConnected: existingSocket.readyState === WebSocket.OPEN,
        segmentMode: true,
        status: 'A/V WebSocket',
        detail: '统一 A/V WebSocket 已连接，使用音频主时钟渲染 JPEG 帧。',
      }));
      return;
    }
    if (!avWsPrimary) closeAvPlayback();
    avWsPrimaryRef.current = avWsPrimary;
    frameStreamPrimaryRef.current = frameStreamPrimary;
    frameStreamActiveRef.current = false;
    frameCountRef.current = 0;
    currentStreamUrlRef.current = streamUrl;
    if (socketRef.current) socketRef.current.close();
    const socket = new WebSocket(buildWsUrl(streamUrl));
    if (avWsPrimary) socket.binaryType = 'arraybuffer';
    socketRef.current = socket;
    socket.onopen = () => {
      if (webrtcPrimary) void startWebrtc(socket, event);
      if (avWsPrimary) ensureAvRenderLoop();
      setState((prev) => ({
        ...prev,
        mode: String(event.mode || 'flashhead_2d'),
        streamConnected: true,
        webrtcPending: webrtcPrimary,
        webrtcConnected: false,
        frameStreamActive: false,
        status: webrtcPrimary ? 'WebRTC 连接中' : (avWsPrimary ? 'A/V WebSocket 连接中' : (frameStreamPrimaryRef.current ? '帧流连接中' : '实时流连接中')),
        detail: webrtcPrimary
          ? 'WebRTC 信令通道已连接，正在创建连续音视频流。'
          : (avWsPrimary
          ? '统一 A/V WebSocket 已连接，等待 PCM 音频和 JPEG 视频帧。'
          : (frameStreamPrimaryRef.current
          ? 'FlashHead WebSocket 已连接，等待第一个推理 chunk 的 JPEG 帧。'
          : '实时连接已建立，等待视频帧或最终视频。')),
      }));
    };
    socket.onmessage = (message) => {
      if (avWsPrimary && message.data instanceof ArrayBuffer) {
        void handleAvMediaMessage(message.data);
        return;
      }
      if (avWsPrimary && message.data instanceof Blob) {
        void message.data.arrayBuffer().then(handleAvMediaMessage);
        return;
      }
      if (typeof message.data !== 'string') return;
      try {
        const data = JSON.parse(message.data || '{}') as StreamEvent;
        if (!isActiveEvent(data)) return;
        if (avWsPrimary && data.type === 'hello') {
          avSampleRateRef.current = Number(data.sample_rate || AV_WS_DEFAULT_SAMPLE_RATE);
          avChannelsRef.current = Number(data.channels || 1);
          avFpsRef.current = Number(data.fps || AV_WS_DEFAULT_FPS);
          setState((prev) => ({
            ...prev,
            streamConnected: true,
            frameStreamActive: true,
            segmentMode: true,
            status: 'A/V WebSocket',
            detail: `统一 A/V WebSocket ready：${avSampleRateRef.current}Hz，${avFpsRef.current}fps，audio_master。`,
          }));
          return;
        }
        if (avWsPrimary && data.type === 'heartbeat') return;
        if (data.type === 'webrtc_answer' && peerRef.current) {
          void peerRef.current.setRemoteDescription({
            type: String(data.sdp_type || 'answer') as RTCSdpType,
            sdp: String(data.sdp || ''),
          });
        }
        if (data.type === 'webrtc_ready') {
          webrtcConnectedRef.current = true;
          setState((prev) => ({
            ...prev,
            webrtcPending: false,
            webrtcConnected: true,
            status: 'WebRTC',
            detail: 'FlashHead WebRTC 连续音视频流已就绪。',
          }));
        }
        if (data.type === 'webrtc_error') {
          webrtcConnectedRef.current = false;
          setState((prev) => ({
            ...prev,
            webrtcPending: false,
            webrtcConnected: false,
            status: 'WebRTC 失败',
            detail: String(data.message || data.detail || 'WebRTC 建连失败，等待 FlashHead frame/mp4 fallback。'),
          }));
          schedulePlayback();
        }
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
      webrtcConnectedRef.current = false;
      if (avWsPrimaryRef.current) avWsPrimaryRef.current = false;
      setState((prev) => ({
        ...prev,
        streamConnected: false,
        webrtcConnected: false,
        webrtcPending: false,
        frameStreamActive: false,
        status: webrtcPrimary ? 'WebRTC 断开' : (avWsPrimary ? 'A/V WebSocket 断开' : (frameStreamPrimaryRef.current ? (hadFrames ? '帧流断开' : '等待 FlashHead 帧') : '实时流断开')),
        detail: webrtcPrimary
          ? 'WebRTC 信令已断开，尝试切换 frame/mp4 fallback。'
          : (avWsPrimary
          ? '统一 A/V WebSocket 已断开，保留最后一帧并等待下一轮。'
          : (frameStreamPrimaryRef.current
          ? (hadFrames ? 'FlashHead WebSocket 已断开，尝试切换 mp4 fallback。' : '尚未收到 FlashHead 帧，尝试切换 mp4 fallback。')
          : prev.detail)),
      }));
      schedulePlayback();
    };
  }, [closeAvPlayback, drawAvatarFrame, enqueueSegment, ensureAvRenderLoop, handleAvMediaMessage, isActiveEvent, schedulePlayback, startWebrtc]);

  const handleDigitalHumanEvent = useCallback((event: StreamEvent) => {
    if (!isActiveEvent(event)) return;
    setActiveContext({
      person_id: event.person_id ? String(event.person_id) : undefined,
      client_turn_id: Number(event.client_turn_id || 0) || undefined,
      turn_id: Number(event.turn_id || 0) || undefined,
      stream_id: event.stream_id ? String(event.stream_id) : undefined,
      input_stream_id: event.input_stream_id ? String(event.input_stream_id) : undefined,
    });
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
      if (!isActiveEvent(payload)) return;
      if (payload.stream_url) startStream(payload);
      if (payload.segment_mode_active) {
        setState((prev) => ({ ...prev, segmentMode: true, detail: String(payload.message || '数字人分段模式已启动。') }));
      } else if (videoUrl) {
        enqueueSegment({ ...payload, type: 'digital_human_segment', segment_index: Number(payload.segment_index || 0), video_url: videoUrl });
      }
    }
  }, [enqueueSegment, isActiveEvent, playNext, resetQueue, setActiveContext, startStream]);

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
    () => ({ state, resetQueue, handleDigitalHumanEvent, setFace, setActiveContext }),
    [handleDigitalHumanEvent, resetQueue, setActiveContext, setFace, state],
  );
}
