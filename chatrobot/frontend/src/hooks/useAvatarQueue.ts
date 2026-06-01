import { useCallback, useMemo, useRef, useState, type RefObject } from 'react';
import type { AvatarSegment, DigitalHumanState, StreamEvent } from '../types';
import { buildWsUrl } from '../config';
import { digitalHumanEngineLabel, isFlashHeadMode, publicUrl } from '../services/format';
import { pollVisionTask } from '../services/api';

const initialState: DigitalHumanState = {
  mode: 'flashhead_2d',
  status: '待命',
  detail: 'FlashHead 会话式分段数字人待命；语音片段会按顺序驱动视频生成。',
  faceUrl: '',
  videoUrl: '',
  streamConnected: false,
  segmentMode: false,
  expectedIndex: 0,
  playing: false,
  queueSize: 0,
};

export function useAvatarQueue(videoRef: RefObject<HTMLVideoElement | null>) {
  const [state, setState] = useState<DigitalHumanState>(initialState);
  const queueRef = useRef<AvatarSegment[]>([]);
  const mapRef = useRef(new Map<number, AvatarSegment>());
  const playingRef = useRef(false);
  const currentSegmentRef = useRef<AvatarSegment | null>(null);
  const awaitingPlaybackPermissionRef = useRef(false);
  const expectedRef = useRef(0);
  const socketRef = useRef<WebSocket | null>(null);

  const resetQueue = useCallback((keepVideo = false) => {
    queueRef.current = [];
    mapRef.current = new Map();
    playingRef.current = false;
    currentSegmentRef.current = null;
    awaitingPlaybackPermissionRef.current = false;
    expectedRef.current = 0;
    if (socketRef.current) {
      socketRef.current.onopen = null;
      socketRef.current.onmessage = null;
      socketRef.current.onclose = null;
      socketRef.current.close();
      socketRef.current = null;
    }
    if (!keepVideo && videoRef.current) {
      videoRef.current.pause();
      videoRef.current.onplay = null;
      videoRef.current.onended = null;
      videoRef.current.onerror = null;
      videoRef.current.removeAttribute('src');
      videoRef.current.load();
    }
    setState((prev) => ({
      ...prev,
      videoUrl: keepVideo ? prev.videoUrl : '',
      segmentMode: false,
      expectedIndex: 0,
      playing: false,
      queueSize: 0,
      currentSegment: undefined,
    }));
  }, [videoRef]);

  const flush = useCallback(() => {
    while (mapRef.current.has(expectedRef.current)) {
      queueRef.current.push(mapRef.current.get(expectedRef.current)!);
      mapRef.current.delete(expectedRef.current);
      expectedRef.current += 1;
    }
  }, []);

  const playNext = useCallback(async () => {
    if (!videoRef.current || playingRef.current || awaitingPlaybackPermissionRef.current) return;
    flush();
    const next = currentSegmentRef.current || queueRef.current.shift();
    if (!next) {
      setState((prev) => ({
        ...prev,
        playing: false,
        queueSize: queueRef.current.length + mapRef.current.size,
        detail: prev.segmentMode ? '等待下一个 FlashHead 视频片段生成。' : prev.detail,
      }));
      return;
    }
    currentSegmentRef.current = next;
    playingRef.current = true;
    const video = videoRef.current;
    const url = publicUrl(next.video_url);
    video.autoplay = true;
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    video.setAttribute('muted', '');
    video.setAttribute('playsinline', '');
    video.preload = 'auto';
    video.controls = true;
    if (video.getAttribute('src') !== url) {
      video.src = url;
      video.currentTime = 0;
      video.load();
    }
    video.onplay = () => {
      awaitingPlaybackPermissionRef.current = false;
      playingRef.current = true;
      setState((prev) => ({ ...prev, playing: true, status: '播放中' }));
    };
    video.onended = () => {
      currentSegmentRef.current = null;
      playingRef.current = false;
      awaitingPlaybackPermissionRef.current = false;
      void playNext();
    };
    video.onerror = () => {
      currentSegmentRef.current = null;
      playingRef.current = false;
      awaitingPlaybackPermissionRef.current = false;
      void playNext();
    };
    setState((prev) => ({
      ...prev,
      mode: next.mode || prev.mode,
      videoUrl: url,
      playing: true,
      segmentMode: true,
      currentSegment: next.segment_index,
      queueSize: queueRef.current.length + mapRef.current.size,
      status: '播放中',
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
  }, [flush, videoRef]);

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
    setState((prev) => ({
      ...prev,
      mode: String(event.mode || prev.mode || 'flashhead_2d'),
      flashheadSessionId: String(event.flashhead_session_id || prev.flashheadSessionId || ''),
      segmentMode: true,
      status: '片段就绪',
      detail: `${isFlashHeadMode(event.mode) ? 'FlashHead' : digitalHumanEngineLabel(event.mode)} 视频片段第 ${segmentIndex + 1} 段已就绪。`,
      queueSize: queueRef.current.length + mapRef.current.size,
    }));
    if (!playingRef.current && !awaitingPlaybackPermissionRef.current) void playNext();
  }, [flush, playNext]);

  const startStream = useCallback((event: StreamEvent) => {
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
  }, [enqueueSegment]);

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
      if (!playingRef.current && !awaitingPlaybackPermissionRef.current) void playNext();
      const doneDetail = `数字人片段完成：成功 ${event.success_segments || 0}，失败 ${event.failed_segments || 0}`;
      setState((prev) => ({
        ...prev,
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
