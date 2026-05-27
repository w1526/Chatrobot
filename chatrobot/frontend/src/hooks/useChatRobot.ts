import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { ChatMessage, ReminderItem, StatusCardState, StatusKind, StreamEvent } from '../types';
import { consumeNdjsonStream, getFaceStatus, getMemoryHealth, getReminders, pollReminders, resetFace, sendAudioChunk, sendAudioStream, sendTextStream, uploadFace } from '../services/api';
import { asDisplay, digitalHumanEngineLabel } from '../services/format';
import { getSessionId } from '../config';
import { useTtsPlayer } from './useTtsPlayer';
import { useAvatarQueue } from './useAvatarQueue';

const statusTitles: Record<string, string> = {
  asr: 'ASR 语音识别',
  intent: '意图识别',
  memory: '长期记忆',
  mcp: 'MCP/联网搜索',
  emotion: '情绪识别',
  health: '异常检测',
  tts: 'TTS 合成',
  playback: '音频播放',
  avatar: '2D 数字人',
  trace: '流程耗时',
};

function defaultStatuses(): Record<string, StatusCardState> {
  return Object.fromEntries(
    Object.entries(statusTitles).map(([key, title]) => [
      key,
      { key, title, status: 'waiting' as StatusKind, badge: '等待中', detail: '尚无数据' },
    ]),
  );
}

function uid(prefix: string): string {
  return `${prefix}_${Date.now()}_${Math.random().toString(16).slice(2)}`;
}

function summarizeMemory(event: StreamEvent): unknown {
  if (Array.isArray(event.memory_context) && event.memory_context.length) return event.memory_context.slice(0, 5);
  if (event.memory_retrieved && Object.keys(event.memory_retrieved).length) return event.memory_retrieved;
  return '未命中明显长期记忆';
}

function summarizeMcp(event: StreamEvent): unknown {
  const result = event.mcp_result || {};
  return {
    need_external_search: !!event.need_external_search,
    query: result.query || event.mcp_search_query || '',
    provider: result.provider || 'tavily',
    results: Array.isArray(result.results) ? result.results.slice(0, 5) : [],
    preview: result.preview_text || event.search_preview_text || '',
    error: result.error || '',
  };
}

function supportedMimeType(): string {
  const choices = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
  if (!window.MediaRecorder || !MediaRecorder.isTypeSupported) return '';
  return choices.find((type) => MediaRecorder.isTypeSupported(type)) || '';
}

function isAbortError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const message = error.message.toLowerCase();
  return (
    error.name === 'AbortError' ||
    message.includes('aborted') ||
    message.includes('abort')
  );
}

export function useChatRobot(videoRef: RefObject<HTMLVideoElement | null>, userId?: string) {
  const [sessionId, setSessionId] = useState(() => getSessionId(userId));
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [statuses, setStatuses] = useState<Record<string, StatusCardState>>(defaultStatuses);
  const [debugLog, setDebugLog] = useState<StreamEvent[]>([]);
  const [runtimeState, setRuntimeState] = useState('idle');
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [partialTranscript, setPartialTranscript] = useState('');
  const [voiceStatus, setVoiceStatus] = useState('默认音色');
  const [memoryHealth, setMemoryHealth] = useState<unknown>(null);
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const currentTurnRef = useRef(0);
  const botMessageIdRef = useRef('');
  const micStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const vadBufferRef = useRef<Float32Array | null>(null);
  const vadTimerRef = useRef<number | null>(null);
  const segmentChunksRef = useRef<Blob[]>([]);
  const segmentStartedAtRef = useRef(0);
  const lastVoiceAtRef = useRef(0);
  const lastPartialSentAtRef = useRef(0);
  const chunkIdRef = useRef(0);
  const speakingRef = useRef(false);
  const partialInFlightRef = useRef(false);
  const streamedPcmSegmentIdsRef = useRef(new Set<number>());
  const avatar = useAvatarQueue(videoRef);

  const setStatus = useCallback((key: string, status: StatusKind, badge: string, detail: unknown) => {
    setStatuses((prev) => ({
      ...prev,
      [key]: { key, title: statusTitles[key] || key, status, badge, detail },
    }));
  }, []);

  const appendMessage = useCallback((role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}) => {
    const msg: ChatMessage = { id: uid(role), role, text, createdAt: Date.now(), ...extra };
    setMessages((prev) => [...prev, msg]);
    return msg.id;
  }, []);

  const updateMessage = useCallback((id: string, updater: (msg: ChatMessage) => ChatMessage) => {
    setMessages((prev) => prev.map((msg) => (msg.id === id ? updater(msg) : msg)));
  }, []);

  const onAudioLevel = useCallback((rms: number, playing: boolean) => {
    setStatus('playback', playing ? 'processing' : 'waiting', playing ? '播放中' : '待命', playing ? `RMS ${rms.toFixed(4)}` : '音频播放队列空闲');
  }, [setStatus]);

  const tts = useTtsPlayer(onAudioLevel);

  const resetPanels = useCallback(() => {
    setStatuses(defaultStatuses());
    setDebugLog([]);
    setPartialTranscript('');
    setStatus('avatar', 'waiting', 'FlashHead 待命', 'FlashHead 会话式分段数字人待命。');
  }, [setStatus]);

  const beginTurn = useCallback(async () => {
    currentTurnRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    botMessageIdRef.current = '';
    streamedPcmSegmentIdsRef.current.clear();
    await tts.reset();
    avatar.resetQueue(false);
    return currentTurnRef.current;
  }, [avatar, tts]);

  const refreshReminders = useCallback(async () => {
    const data = await getReminders(sessionId).catch(() => ({ items: [] }));
    const items = Array.isArray(data.items) ? data.items as ReminderItem[] : [];
    setReminders(items);
  }, [sessionId]);

  const applyDone = useCallback((event: StreamEvent) => {
    setStatus('intent', 'success', '完成', event.intent || 'chat');
    setStatus('memory', 'success', '完成', summarizeMemory(event));
    setStatus('mcp', event.need_external_search ? 'success' : 'waiting', event.need_external_search ? '已调用' : '未触发', summarizeMcp(event));
    setStatus('emotion', 'success', '完成', event.emotion || 'neutral');
    const risk = String(event.risk_level || 'low');
    setStatus('health', risk !== 'low' ? 'error' : 'success', risk !== 'low' ? '需关注' : '正常', {
      risk_level: risk,
      units_alerts: event.units_alerts || [],
      action_result: event.action_result || '',
      action_plan: event.action_plan || {},
    });
    setStatus('tts', event.tts_audio_urls?.length ? 'success' : 'waiting', event.tts_audio_urls?.length ? '完成' : '无音频', {
      mode: event.tts_mode || 'preset',
      segments: event.tts_segments || [],
      audio_urls: event.tts_audio_urls || [],
    });
    setStatus('trace', event.node_timings?.length ? 'success' : 'waiting', '完成', event.node_timings || []);
    if (event.digital_human) {
      avatar.handleDigitalHumanEvent({ type: 'digital_human_done', digital_human: event.digital_human });
    }
  }, [avatar, setStatus]);

  const handleEvent = useCallback(async (event: StreamEvent) => {
    setDebugLog((prev) => [...prev.slice(-160), event]);
    if (event.type === 'state') {
      setRuntimeState(String(event.state || 'processing'));
      return;
    }
    if (event.type?.startsWith('digital_human')) {
      avatar.handleDigitalHumanEvent(event);
      setStatus('avatar', event.type === 'digital_human_segment_error' ? 'error' : 'processing', digitalHumanEngineLabel(event.mode), event);
      return;
    }
    if (event.type === 'audio_meta') {
      setStatus('tts', 'processing', '准备播放', event);
      await tts.ensurePlayer(Number(event.sample_rate || 24000));
      return;
    }
    if (event.type === 'audio_chunk' && event.pcm_b64) {
      streamedPcmSegmentIdsRef.current.add(Number(event.segment_id ?? -1));
      await tts.pushPcm(String(event.pcm_b64), Number(event.sample_rate || 24000));
      return;
    }
    if (event.type === 'tts_segment_queued') setStatus('tts', 'processing', '排队中', `#${event.segment_id}: ${event.text || ''}`);
    if (event.type === 'tts_segment_start') setStatus('tts', 'processing', '合成中', `#${event.segment_id}: ${event.text || ''}`);
    if (event.type === 'tts_segment_end') {
      setStatus('tts', 'success', '片段完成', event);
      const segmentId = Number(event.segment_id ?? -1);
      if (event.audio_url && !streamedPcmSegmentIdsRef.current.has(segmentId)) {
        tts.playFallbackUrl(String(event.audio_url));
      }
    }
    if (event.type === 'transcript' && event.user_text) {
      setPartialTranscript('');
      setStatus('asr', 'success', '识别完成', event.user_text);
      appendMessage('user', String(event.user_text));
    }
    if (event.type === 'partial_transcript' && event.user_text) {
      setPartialTranscript(String(event.user_text));
      setStatus('asr', 'processing', '部分识别', event.user_text);
    }
    if (event.type === 'token' && event.text) {
      const id = botMessageIdRef.current || appendMessage('assistant', '', { streaming: true });
      botMessageIdRef.current = id;
      updateMessage(id, (msg) => ({ ...msg, text: msg.text + String(event.text), streaming: true }));
    }
    if (event.type === 'done') {
      const id = botMessageIdRef.current || appendMessage('assistant', '', { streaming: true });
      botMessageIdRef.current = '';
      updateMessage(id, (msg) => ({
        ...msg,
        text: String(event.response ?? msg.text),
        streaming: false,
        audioUrls: event.tts_audio_urls || (event.tts_audio_url ? [String(event.tts_audio_url)] : []),
      }));
      if (Array.isArray(event.reminders)) setReminders(event.reminders as ReminderItem[]);
      void refreshReminders();
      applyDone(event);
    }
    if (event.type === 'tts_error' || event.type === 'error') {
      setStatus('tts', 'error', '失败', event.error || event.message || event);
    }
  }, [appendMessage, applyDone, avatar, refreshReminders, setStatus, tts, updateMessage]);

  const sendText = useCallback(async (text: string) => {
    const clean = text.trim();
    if (!clean) return;
    const turnId = await beginTurn();
    resetPanels();
    setStatus('asr', 'success', '文本输入', '本轮为文本输入，ASR 跳过');
    setStatus('intent', 'processing', '处理中', '正在执行意图识别与槽位提取');
    appendMessage('user', clean);
    botMessageIdRef.current = appendMessage('assistant', '', { streaming: true });
    setBusy(true);
    setRuntimeState('thinking');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await sendTextStream(sessionId, clean, controller.signal);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      await consumeNdjsonStream(resp, async (event) => {
        if (currentTurnRef.current !== turnId) return;
        await handleEvent(event);
      });
    } catch (error) {
      if (currentTurnRef.current === turnId && !isAbortError(error)) {
        appendMessage('assistant', `请求异常：${error instanceof Error ? error.message : String(error)}`, { error: true });
        setRuntimeState('error');
      }
    } finally {
      if (currentTurnRef.current === turnId) {
        abortRef.current = null;
        setBusy(false);
        setRuntimeState('idle');
      }
    }
  }, [appendMessage, beginTurn, handleEvent, resetPanels, sessionId, setStatus]);

  const sendAudioBlob = useCallback(async (blob: Blob) => {
    const turnId = await beginTurn();
    resetPanels();
    setStatus('asr', 'processing', '识别中', '正在上传音频并等待 ASR 转录');
    botMessageIdRef.current = appendMessage('assistant', '', { streaming: true });
    setBusy(true);
    setRuntimeState('thinking');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await sendAudioStream(sessionId, blob, controller.signal);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      await consumeNdjsonStream(resp, async (event) => {
        if (currentTurnRef.current !== turnId) return;
        await handleEvent(event);
      });
    } catch (error) {
      if (currentTurnRef.current === turnId && !isAbortError(error)) {
        appendMessage('assistant', `语音请求异常：${error instanceof Error ? error.message : String(error)}`, { error: true });
        setRuntimeState('error');
      }
    } finally {
      if (currentTurnRef.current === turnId) {
        abortRef.current = null;
        setBusy(false);
        setRuntimeState('idle');
      }
    }
  }, [appendMessage, beginTurn, handleEvent, resetPanels, sessionId, setStatus]);

  const currentRms = useCallback(() => {
    const analyser = analyserRef.current;
    const buffer = vadBufferRef.current;
    if (!analyser || !buffer) return 0;
    analyser.getFloatTimeDomainData(buffer as Float32Array<ArrayBuffer>);
    let sum = 0;
    for (let i = 0; i < buffer.length; i += 1) sum += buffer[i] * buffer[i];
    return Math.sqrt(sum / buffer.length);
  }, []);

  const buildSegmentBlob = useCallback(() => {
    if (!segmentChunksRef.current.length) return null;
    return new Blob(segmentChunksRef.current, { type: mediaRecorderRef.current?.mimeType || supportedMimeType() || 'audio/webm' });
  }, []);

  const uploadVadChunk = useCallback(async (blob: Blob, chunkId: number, isFinal: boolean) => {
    let turnId: number | null = null;
    let controller: AbortController | null = null;
    if (isFinal) {
      turnId = await beginTurn();
      controller = new AbortController();
      abortRef.current = controller;
      setBusy(true);
      setRuntimeState('thinking');
      setStatus('asr', 'processing', '识别中', '正在处理最终语音片段');
      botMessageIdRef.current = appendMessage('assistant', '', { streaming: true });
    }
    try {
      const resp = await sendAudioChunk(sessionId, blob, chunkId, isFinal, true, isFinal ? controller?.signal : undefined);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      if (isFinal) {
        await consumeNdjsonStream(resp, async (event) => {
          if (turnId !== null && currentTurnRef.current !== turnId) return;
          await handleEvent(event);
        });
      } else {
        const data = await resp.json().catch(() => ({}));
        if (data.user_text) {
          setPartialTranscript(String(data.user_text));
          setStatus('asr', 'processing', '部分识别', data.user_text);
        }
      }
    } finally {
      if (isFinal && turnId !== null && currentTurnRef.current === turnId) {
        abortRef.current = null;
        setBusy(false);
        setRuntimeState('idle');
      }
    }
  }, [appendMessage, beginTurn, handleEvent, sessionId, setStatus]);

  const stopSpeechSegment = useCallback(() => {
    const recorder = mediaRecorderRef.current;
    if (!recorder || recorder.state !== 'recording') return;
    speakingRef.current = false;
    recorder.requestData();
    recorder.stop();
  }, []);

  const startSpeechSegment = useCallback((now: number) => {
    const stream = micStreamRef.current;
    if (!stream || speakingRef.current) return;
    segmentChunksRef.current = [];
    segmentStartedAtRef.current = now;
    lastVoiceAtRef.current = now;
    const options = supportedMimeType() ? { mimeType: supportedMimeType() } : undefined;
    const recorder = new MediaRecorder(stream, options);
    mediaRecorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) segmentChunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      const blob = buildSegmentBlob();
      const duration = Date.now() - segmentStartedAtRef.current;
      const id = chunkIdRef.current;
      chunkIdRef.current += 1;
      mediaRecorderRef.current = null;
      if (blob && blob.size >= 800 && duration >= 500) void uploadVadChunk(blob, id, true).catch((error) => {
        if (!isAbortError(error)) setStatus('asr', 'error', '失败', error instanceof Error ? error.message : String(error));
      });
      segmentChunksRef.current = [];
    };
    speakingRef.current = true;
    recorder.start(250);
    setStatus('asr', 'processing', '录音中', '检测到说话，正在采集语音片段');
  }, [buildSegmentBlob, setStatus, uploadVadChunk]);

  const sendPartialSnapshot = useCallback((now: number) => {
    if (partialInFlightRef.current || !segmentChunksRef.current.length) return;
    if (now - segmentStartedAtRef.current < 900 || now - lastPartialSentAtRef.current < 1200) return;
    const blob = buildSegmentBlob();
    if (!blob || blob.size < 800) return;
    partialInFlightRef.current = true;
    lastPartialSentAtRef.current = now;
    const id = chunkIdRef.current;
    chunkIdRef.current += 1;
    uploadVadChunk(blob, id, false).finally(() => {
      partialInFlightRef.current = false;
    });
  }, [buildSegmentBlob, uploadVadChunk]);

  const stopRecording = useCallback(() => {
    if (vadTimerRef.current) window.clearInterval(vadTimerRef.current);
    vadTimerRef.current = null;
    if (speakingRef.current) stopSpeechSegment();
    micStreamRef.current?.getTracks().forEach((track) => track.stop());
    micStreamRef.current = null;
    audioContextRef.current?.close().catch(() => undefined);
    audioContextRef.current = null;
    analyserRef.current = null;
    vadBufferRef.current = null;
    speakingRef.current = false;
    setRecording(false);
    setStatus('asr', 'waiting', '待命', '录音已停止');
  }, [setStatus, stopSpeechSegment]);

  const startRecording = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      appendMessage('assistant', '当前浏览器不支持网页录音或 MediaRecorder。', { error: true });
      return;
    }
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) {
      appendMessage('assistant', '当前浏览器不支持 Web Audio，无法进行 VAD 检测。', { error: true });
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 } });
    const context = new AudioContextCtor();
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);
    micStreamRef.current = stream;
    audioContextRef.current = context;
    analyserRef.current = analyser;
    vadBufferRef.current = new Float32Array(analyser.fftSize);
    chunkIdRef.current = 0;
    setRecording(true);
    setStatus('asr', 'processing', '录音中', 'VAD 已启动，等待检测到说话');
    vadTimerRef.current = window.setInterval(() => {
      const now = Date.now();
      const rms = currentRms();
      if (rms >= 0.018) {
        lastVoiceAtRef.current = now;
        if (!speakingRef.current) startSpeechSegment(now);
      }
      if (speakingRef.current) sendPartialSnapshot(now);
      if (speakingRef.current && now - lastVoiceAtRef.current >= 900) stopSpeechSegment();
    }, 90);
  }, [appendMessage, currentRms, sendPartialSnapshot, setStatus, startSpeechSegment, stopSpeechSegment]);

  const toggleRecording = useCallback(async () => {
    if (recording) stopRecording();
    else await startRecording().catch((error) => {
      setStatus('asr', 'error', '录音失败', error instanceof Error ? error.message : String(error));
      stopRecording();
    });
  }, [recording, setStatus, startRecording, stopRecording]);

  const uploadDigitalHumanFace = useCallback(async (file: File) => {
    const data = await uploadFace(sessionId, file);
    const imageUrl = String(data.image_url || (data.profile as Record<string, unknown> | undefined)?.image_url || '');
    avatar.setFace(imageUrl ? `${imageUrl}${imageUrl.includes('?') ? '&' : '?'}t=${Date.now()}` : '');
    setStatus('avatar', 'success', '头像已启用', '下一轮 FlashHead session 会使用该参考照片。');
  }, [avatar, sessionId, setStatus]);

  const resetDigitalHumanFace = useCallback(async () => {
    await resetFace(sessionId);
    avatar.setFace('');
  }, [avatar, sessionId]);

  const refreshFace = useCallback(async () => {
    const data = await getFaceStatus(sessionId).catch(() => ({}));
    const faceData = data as Record<string, unknown>;
    const profile = faceData.custom_face_enabled ? faceData.profile as Record<string, unknown> : null;
    avatar.setFace(String(profile?.image_url || ''));
  }, [avatar, sessionId]);

  const refreshMemoryHealth = useCallback(async () => {
    const data = await getMemoryHealth().catch((error) => ({ error: error instanceof Error ? error.message : String(error) }));
    setMemoryHealth(data);
  }, []);

  const interrupt = useCallback(() => {
    currentTurnRef.current += 1;
    abortRef.current?.abort();
    abortRef.current = null;
    botMessageIdRef.current = '';
    streamedPcmSegmentIdsRef.current.clear();
    void tts.reset();
    avatar.resetQueue(false);
    setStatus('tts', 'waiting', '已中断', '已停止当前语音合成和播放队列');
    setStatus('playback', 'waiting', '已停止', '音频播放队列已清空');
    setStatus('avatar', 'waiting', '已停止', '数字人播放队列已清空');
    setRuntimeState('interrupted');
    setBusy(false);
  }, [avatar, setStatus, tts]);

  useEffect(() => {
    const nextSessionId = getSessionId(userId);
    setSessionId((prev) => (prev === nextSessionId ? prev : nextSessionId));
  }, [userId]);

  useEffect(() => {
    void refreshFace();
    void refreshMemoryHealth();
    void refreshReminders();
    return () => stopRecording();
  }, [refreshFace, refreshMemoryHealth, refreshReminders, stopRecording]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void pollReminders(sessionId).then((data) => {
        const items = Array.isArray(data.reminders) ? data.reminders as ReminderItem[] : [];
        if (items.length) setReminders(items);
        if (data.should_speak && data.message_hint) {
          appendMessage('assistant', String(data.message_hint));
          setStatus('mcp', 'success', '到期提醒', data);
          void refreshReminders();
        }
      }).catch(() => undefined);
    }, 15000);
    return () => window.clearInterval(timer);
  }, [appendMessage, refreshReminders, sessionId, setStatus]);

  const statusList = useMemo(() => Object.values(statuses), [statuses]);
  const canInterrupt = busy || tts.status === 'playing' || avatar.state.playing || avatar.state.queueSize > 0;

  return {
    sessionId,
    messages,
    statusList,
    statuses,
    debugLog,
    runtimeState,
    busy,
    canInterrupt,
    recording,
    partialTranscript,
    voiceStatus,
    memoryHealth,
    reminders,
    avatarState: avatar.state,
    sendText,
    sendAudioBlob,
    toggleRecording,
    interrupt,
    uploadDigitalHumanFace,
    resetDigitalHumanFace,
    setVoiceStatus,
    asDisplay,
  };
}
