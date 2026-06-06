import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { ChatMessage, Persona, PersonaAvatarAsset, PersonaVoiceAsset, ReminderItem, StatusCardState, StatusKind, StreamEvent } from '../types';
import { bindPersonaAvatar, bindPersonaVoice, clearPersonaAvatar, clearPersonaVoice, consumeNdjsonStream, fetchAuthenticatedObjectUrl, getFaceStatus, getMemoryHealth, getPersonaAssets, getPersonas, getReminders, getVoiceStatus, pollReminders, resetFace, resetVoiceReference, sendAudioChunk, sendAudioStream, sendTextStream, uploadFace, uploadPersonaAvatarAsset, uploadPersonaVoiceAsset, uploadVoiceReference } from '../services/api';
import { asDisplay, assetStatusLabel, digitalHumanEngineLabel, publicUrl } from '../services/format';
import { getSessionId } from '../config';
import { useTtsPlayer } from './useTtsPlayer';
import { useAvatarQueue } from './useAvatarQueue';

const statusTitles: Record<string, string> = {
  asr: '语音识别',
  intent: '意图识别',
  memory: '长期记忆',
  mcp: '联网搜索',
  emotion: '情绪识别',
  health: '异常检测',
  tts: '语音合成',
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

export function useChatRobot(
  videoRef: RefObject<HTMLVideoElement | null>,
  userId?: string,
  standbyVideoRef?: RefObject<HTMLVideoElement | null>,
) {
  const [sessionId, setSessionId] = useState(() => getSessionId(userId));
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [statuses, setStatuses] = useState<Record<string, StatusCardState>>(defaultStatuses);
  const [debugLog, setDebugLog] = useState<StreamEvent[]>([]);
  const [runtimeState, setRuntimeState] = useState('idle');
  const [busy, setBusy] = useState(false);
  const [recording, setRecording] = useState(false);
  const [partialTranscript, setPartialTranscript] = useState('');
  const [voiceStatus, setVoiceStatus] = useState('默认音色');
  const [voiceCloneEnabled, setVoiceCloneEnabled] = useState(false);
  const [memoryHealth, setMemoryHealth] = useState<unknown>(null);
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const [personas, setPersonas] = useState<Persona[]>([]);
  const [fallbackPersona, setFallbackPersona] = useState<Persona | null>(null);
  const [sessionFaceUrl, setSessionFaceUrl] = useState('');
  const [selectedPersonaId, setSelectedPersonaId] = useState('');
  const [personaVoiceDraft, setPersonaVoiceDraft] = useState('');
  const [personaVoiceBusy, setPersonaVoiceBusy] = useState(false);
  const [personaAvatarDraft, setPersonaAvatarDraft] = useState('');
  const [personaAvatarPreviewDraft, setPersonaAvatarPreviewDraft] = useState('');
  const [personaAvatarBusy, setPersonaAvatarBusy] = useState(false);
  const [personaAssets, setPersonaAssets] = useState<{ voices: PersonaVoiceAsset[]; avatars: PersonaAvatarAsset[] }>({ voices: [], avatars: [] });
  const [personaAssetConsentConfirmed, setPersonaAssetConsentConfirmed] = useState(false);
  const [personaVoiceUploadBusy, setPersonaVoiceUploadBusy] = useState(false);
  const [personaAvatarUploadBusy, setPersonaAvatarUploadBusy] = useState(false);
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
  const avatar = useAvatarQueue(videoRef, standbyVideoRef);
  const avatarFaceObjectUrlRef = useRef('');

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
    setStatus('playback', playing ? 'processing' : 'waiting', playing ? '播放中' : '待命', playing ? `音量 ${rms.toFixed(4)}` : '音频播放队列空闲');
  }, [setStatus]);

  const tts = useTtsPlayer(onAudioLevel);

  const resetPanels = useCallback(() => {
    setStatuses(defaultStatuses());
    setDebugLog([]);
    setPartialTranscript('');
    setStatus('avatar', 'waiting', '数字人待命', 'FlashHead 会话式分段数字人待命。');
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

  const refreshPersonas = useCallback(async () => {
    const data = await getPersonas(false).catch(() => null);
    if (!data) {
      setPersonas([]);
      setFallbackPersona(null);
      setSelectedPersonaId('');
      return;
    }
    const items = Array.isArray(data.items) ? data.items.filter((item) => item?.is_active) : [];
    const nextFallback = data.fallback_persona || null;
    setPersonas(items);
    setFallbackPersona(nextFallback);
    setSelectedPersonaId((prev) => {
      if (prev && items.some((item) => item.id === prev)) return prev;
      const activeId = String(data.active_persona?.id || data.default_persona_id || '');
      return items.some((item) => item.id === activeId) ? activeId : '';
    });
  }, []);

  const applyDone = useCallback((event: StreamEvent) => {
    setStatus('intent', 'success', '完成', event.intent || '对话');
    setStatus('memory', 'success', '完成', summarizeMemory(event));
    setStatus('mcp', event.need_external_search ? 'success' : 'waiting', event.need_external_search ? '已调用' : '未触发', summarizeMcp(event));
    setStatus('emotion', 'success', '完成', event.emotion || '平稳');
    const risk = String(event.risk_level || 'low');
    setStatus('health', risk !== 'low' ? 'error' : 'success', risk !== 'low' ? '需关注' : '正常', {
      risk_level: risk,
      units_alerts: event.units_alerts || [],
      action_result: event.action_result || '',
      action_plan: event.action_plan || {},
    });
    setStatus('tts', event.tts_audio_urls?.length ? 'success' : 'waiting', event.tts_audio_urls?.length ? '完成' : '无音频', {
      mode: event.tts_mode || 'preset',
      voice_id: event.tts_voice_id || event.voice_id || '',
      voice_provider: event.tts_voice_provider || event.voice_provider || 'default',
      voice_fallback: !!event.voice_fallback,
      voice_fallback_reason: event.voice_fallback_reason || '',
      segments: event.tts_segments || [],
      audio_urls: event.tts_audio_urls || [],
    });
    const digitalHuman = event.digital_human || {};
    const avatarId = String(event.digital_human_avatar_id || event.avatar_id || (digitalHuman as Record<string, unknown>).avatar_id || '');
    const avatarProvider = String(event.digital_human_avatar_provider || event.avatar_provider || (digitalHuman as Record<string, unknown>).avatar_provider || 'default');
    setStatus('avatar', digitalHuman && Object.keys(digitalHuman).length ? 'success' : 'waiting', digitalHuman && Object.keys(digitalHuman).length ? '完成' : '默认', {
      mode: (digitalHuman as Record<string, unknown>).mode || event.mode || '',
      avatar_id: avatarId,
      avatar_provider: avatarProvider,
      avatar_fallback: !!event.avatar_fallback || !!(digitalHuman as Record<string, unknown>).avatar_fallback,
      avatar_fallback_reason: event.avatar_fallback_reason || (digitalHuman as Record<string, unknown>).avatar_fallback_reason || '',
      digital_human: digitalHuman,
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
    if (event.type === 'tts_segment_queued') setStatus('tts', 'processing', '排队中', `第 ${event.segment_id} 段：${event.text || ''}`);
    if (event.type === 'tts_segment_start') setStatus('tts', 'processing', '合成中', `第 ${event.segment_id} 段：${event.text || ''}`);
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
    setStatus('asr', 'success', '文本输入', '本轮为文本输入，已跳过语音识别');
    setStatus('intent', 'processing', '处理中', '正在执行意图识别与槽位提取');
    appendMessage('user', clean);
    botMessageIdRef.current = appendMessage('assistant', '', { streaming: true });
    setBusy(true);
    setRuntimeState('thinking');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await sendTextStream(sessionId, clean, controller.signal, selectedPersonaId || undefined);
      if (!resp.ok) throw new Error(`服务状态码 ${resp.status}`);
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
  }, [appendMessage, beginTurn, handleEvent, resetPanels, selectedPersonaId, sessionId, setStatus]);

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
      const resp = await sendAudioStream(sessionId, blob, controller.signal, selectedPersonaId || undefined);
      if (!resp.ok) throw new Error(`服务状态码 ${resp.status}`);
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
  }, [appendMessage, beginTurn, handleEvent, resetPanels, selectedPersonaId, sessionId, setStatus]);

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
      const resp = await sendAudioChunk(
        sessionId,
        blob,
        chunkId,
        isFinal,
        true,
        isFinal ? controller?.signal : undefined,
        selectedPersonaId || undefined,
      );
      if (!resp.ok) throw new Error(`服务状态码 ${resp.status}`);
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
  }, [appendMessage, beginTurn, handleEvent, selectedPersonaId, sessionId, setStatus]);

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
      appendMessage('assistant', '当前浏览器不支持网页录音组件，无法开始录音。', { error: true });
      return;
    }
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) {
      appendMessage('assistant', '当前浏览器不支持网页音频能力，无法进行语音活动检测。', { error: true });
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
    setStatus('asr', 'processing', '录音中', '语音活动检测已启动，等待检测到说话');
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
    setSessionFaceUrl(imageUrl);
    setStatus('avatar', 'success', '头像已启用', '下一轮 FlashHead 会话会使用该参考照片。');
  }, [sessionId, setStatus]);

  const resetDigitalHumanFace = useCallback(async () => {
    await resetFace(sessionId);
    setSessionFaceUrl('');
  }, [sessionId]);

  const refreshVoiceStatus = useCallback(async () => {
    const data = await getVoiceStatus(sessionId).catch(() => null);
    if (!data) {
      setVoiceCloneEnabled(false);
      setVoiceStatus('状态未知');
      return;
    }
    const enabled = !!data.voice_clone_enabled;
    setVoiceCloneEnabled(enabled);
    setVoiceStatus(enabled ? '克隆音色已启用' : '默认音色');
  }, [sessionId]);

  const uploadVoiceCloneReference = useCallback(async (file: Blob, filename: string, refText: string) => {
    try {
      const data = await uploadVoiceReference(sessionId, file, refText, filename);
      const voiceId = data.voice_id || String(data.profile?.voice_id || '');
      setVoiceCloneEnabled(true);
      setVoiceStatus('克隆音色已启用');
      setStatus('tts', 'success', '克隆音色已启用', `参考音频已上传，下一轮语音合成将使用 ${voiceId || '当前克隆音色'}。`);
      await refreshVoiceStatus();
    } catch (error) {
      setStatus('tts', 'error', '语音克隆失败', error instanceof Error ? error.message : String(error));
      throw error;
    }
  }, [refreshVoiceStatus, sessionId, setStatus]);

  const resetVoiceCloneReference = useCallback(async () => {
    try {
      await resetVoiceReference(sessionId);
      setVoiceCloneEnabled(false);
      setVoiceStatus('默认音色');
      setStatus('tts', 'success', '已恢复默认音色', '当前会话已切回系统默认音色。');
      await refreshVoiceStatus();
    } catch (error) {
      setStatus('tts', 'error', '恢复默认音色失败', error instanceof Error ? error.message : String(error));
      throw error;
    }
  }, [refreshVoiceStatus, sessionId, setStatus]);

  const refreshFace = useCallback(async () => {
    const data = await getFaceStatus(sessionId).catch(() => ({}));
    const faceData = data as Record<string, unknown>;
    const profile = faceData.custom_face_enabled ? faceData.profile as Record<string, unknown> : null;
    setSessionFaceUrl(String(profile?.image_url || ''));
  }, [sessionId]);

  const refreshMemoryHealth = useCallback(async () => {
    const data = await getMemoryHealth().catch((error) => ({ error: error instanceof Error ? error.message : String(error) }));
    setMemoryHealth(data);
  }, []);

  const updateSelectedPersonaVoice = useCallback(async () => {
    if (!selectedPersonaId) return;
    const voiceId = personaVoiceDraft.trim();
    if (!voiceId) {
      await clearPersonaVoice(selectedPersonaId);
    } else {
      await bindPersonaVoice(selectedPersonaId, {
        voice_id: voiceId,
        voice_name: voiceId,
        voice_provider: 'qwen3_tts',
        voice_config: {},
      });
    }
    await refreshPersonas();
  }, [personaVoiceDraft, refreshPersonas, selectedPersonaId]);

  const clearSelectedPersonaVoice = useCallback(async () => {
    if (!selectedPersonaId) return;
    await clearPersonaVoice(selectedPersonaId);
    await refreshPersonas();
  }, [refreshPersonas, selectedPersonaId]);

  const updateSelectedPersonaAvatar = useCallback(async () => {
    if (!selectedPersonaId) return;
    const avatarId = personaAvatarDraft.trim();
    const currentAvatarProvider = personas.find((item) => item.id === selectedPersonaId)?.avatar_provider || 'flashhead';
    if (!avatarId) {
      await clearPersonaAvatar(selectedPersonaId);
    } else {
      await bindPersonaAvatar(selectedPersonaId, {
        avatar_id: avatarId,
        avatar_name: avatarId,
        avatar_provider: currentAvatarProvider,
        avatar_config: {},
        avatar_preview_url: personaAvatarPreviewDraft.trim(),
      });
    }
    await refreshPersonas();
  }, [personaAvatarDraft, personaAvatarPreviewDraft, personas, refreshPersonas, selectedPersonaId]);

  const clearSelectedPersonaAvatar = useCallback(async () => {
    if (!selectedPersonaId) return;
    await clearPersonaAvatar(selectedPersonaId);
    await refreshPersonas();
  }, [refreshPersonas, selectedPersonaId]);

  const refreshPersonaAssets = useCallback(async () => {
    if (!selectedPersonaId) {
      setPersonaAssets({ voices: [], avatars: [] });
      return;
    }
    const data = await getPersonaAssets(selectedPersonaId).catch(() => ({ voices: [], avatars: [] }));
    setPersonaAssets({
      voices: Array.isArray(data.voices) ? data.voices : [],
      avatars: Array.isArray(data.avatars) ? data.avatars : [],
    });
  }, [selectedPersonaId]);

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

  const selectedPersona = useMemo(
    () => personas.find((item) => item.id === selectedPersonaId) || (selectedPersonaId ? null : fallbackPersona),
    [fallbackPersona, personas, selectedPersonaId],
  );
  const selectedPersonaAvatarPreview = selectedPersona?.avatar_preview_url || '';

  useEffect(() => {
    let cancelled = false;
    const rawUrl = sessionFaceUrl || selectedPersonaAvatarPreview || '';
    const previousObjectUrl = avatarFaceObjectUrlRef.current;
    avatarFaceObjectUrlRef.current = '';
    if (previousObjectUrl) URL.revokeObjectURL(previousObjectUrl);

    if (!rawUrl) {
      avatar.setFace('');
      return () => {
        cancelled = true;
      };
    }

    avatar.setFace(publicUrl(rawUrl));
    void fetchAuthenticatedObjectUrl(rawUrl)
      .then((objectUrl) => {
        if (cancelled) {
          if (objectUrl.startsWith('blob:')) URL.revokeObjectURL(objectUrl);
          return;
        }
        if (objectUrl.startsWith('blob:')) avatarFaceObjectUrlRef.current = objectUrl;
        avatar.setFace(objectUrl || publicUrl(rawUrl));
      })
      .catch(() => {
        if (!cancelled) avatar.setFace(publicUrl(rawUrl));
      });

    return () => {
      cancelled = true;
    };
  }, [avatar.setFace, selectedPersonaAvatarPreview, sessionFaceUrl]);

  useEffect(() => () => {
    if (avatarFaceObjectUrlRef.current) {
      URL.revokeObjectURL(avatarFaceObjectUrlRef.current);
      avatarFaceObjectUrlRef.current = '';
    }
  }, []);

  useEffect(() => {
    setPersonaVoiceDraft(String(selectedPersona?.voice_id || ''));
  }, [selectedPersona?.id, selectedPersona?.voice_id]);

  useEffect(() => {
    setPersonaAvatarDraft(String(selectedPersona?.avatar_id || ''));
    setPersonaAvatarPreviewDraft(String(selectedPersona?.avatar_preview_url || ''));
  }, [selectedPersona?.avatar_id, selectedPersona?.avatar_preview_url, selectedPersona?.id]);

  useEffect(() => {
    void refreshMemoryHealth();
    void refreshReminders();
    void refreshPersonas();
    return () => stopRecording();
  }, [refreshMemoryHealth, refreshPersonas, refreshReminders, stopRecording]);

  useEffect(() => {
    void refreshFace();
  }, [refreshFace]);

  useEffect(() => {
    void refreshVoiceStatus();
  }, [refreshVoiceStatus]);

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

  useEffect(() => {
    if (!selectedPersonaId) {
      setPersonaAssets({ voices: [], avatars: [] });
      return undefined;
    }
    void refreshPersonaAssets();
    const timer = window.setInterval(() => {
      void refreshPersonaAssets();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshPersonaAssets, selectedPersonaId]);

  const saveSelectedPersonaVoice = useCallback(async () => {
    try {
      setPersonaVoiceBusy(true);
      await updateSelectedPersonaVoice();
      setStatus('tts', 'success', '音色已更新', selectedPersonaId ? `角色音色绑定已保存：${personaVoiceDraft.trim() || '默认音色'}` : '未选择角色');
    } catch (error) {
      setStatus('tts', 'error', '音色保存失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaVoiceBusy(false);
    }
  }, [personaVoiceDraft, selectedPersonaId, setStatus, updateSelectedPersonaVoice]);

  const resetSelectedPersonaVoice = useCallback(async () => {
    try {
      setPersonaVoiceBusy(true);
      await clearSelectedPersonaVoice();
      setPersonaVoiceDraft('');
      setStatus('tts', 'success', '已恢复默认', '当前角色已恢复系统默认音色');
    } catch (error) {
      setStatus('tts', 'error', '恢复默认失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaVoiceBusy(false);
    }
  }, [clearSelectedPersonaVoice, setStatus]);

  const saveSelectedPersonaAvatar = useCallback(async () => {
    try {
      setPersonaAvatarBusy(true);
      await updateSelectedPersonaAvatar();
      setStatus('avatar', 'success', '形象已更新', selectedPersonaId ? `角色形象绑定已保存：${personaAvatarDraft.trim() || '默认形象'}` : '未选择角色');
    } catch (error) {
      setStatus('avatar', 'error', '形象保存失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaAvatarBusy(false);
    }
  }, [personaAvatarDraft, selectedPersonaId, setStatus, updateSelectedPersonaAvatar]);

  const resetSelectedPersonaAvatar = useCallback(async () => {
    try {
      setPersonaAvatarBusy(true);
      await clearSelectedPersonaAvatar();
      setPersonaAvatarDraft('');
      setPersonaAvatarPreviewDraft('');
      setStatus('avatar', 'success', '已恢复默认', '当前角色已恢复系统默认数字人形象');
    } catch (error) {
      setStatus('avatar', 'error', '恢复默认失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaAvatarBusy(false);
    }
  }, [clearSelectedPersonaAvatar, setStatus]);

  const uploadSelectedPersonaVoiceSample = useCallback(async (file: File) => {
    if (!selectedPersonaId) return;
    try {
      setPersonaVoiceUploadBusy(true);
      const result = await uploadPersonaVoiceAsset(
        selectedPersonaId,
        file,
        personaAssetConsentConfirmed,
        file.name.replace(/\.[^.]+$/, ''),
        selectedPersona?.voice_provider || 'qwen3_tts',
      );
      await refreshPersonaAssets();
      await refreshPersonas();
      setStatus('tts', 'success', '素材已上传', `音色任务已创建：${result.voice_id}（${assetStatusLabel(result.status)}）`);
    } catch (error) {
      setStatus('tts', 'error', '音色上传失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaVoiceUploadBusy(false);
    }
  }, [personaAssetConsentConfirmed, refreshPersonaAssets, refreshPersonas, selectedPersona?.voice_provider, selectedPersonaId, setStatus]);

  const uploadSelectedPersonaAvatarImage = useCallback(async (file: File) => {
    if (!selectedPersonaId) return;
    try {
      setPersonaAvatarUploadBusy(true);
      const result = await uploadPersonaAvatarAsset(
        selectedPersonaId,
        file,
        personaAssetConsentConfirmed,
        file.name.replace(/\.[^.]+$/, ''),
        selectedPersona?.avatar_provider || 'flashhead',
      );
      await refreshPersonaAssets();
      await refreshPersonas();
      setStatus('avatar', 'success', '素材已上传', `形象任务已创建：${result.avatar_id}（${assetStatusLabel(result.status)}）`);
    } catch (error) {
      setStatus('avatar', 'error', '形象上传失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaAvatarUploadBusy(false);
    }
  }, [personaAssetConsentConfirmed, refreshPersonaAssets, refreshPersonas, selectedPersona?.avatar_provider, selectedPersonaId, setStatus]);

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
    voiceCloneEnabled,
    memoryHealth,
    reminders,
    personas,
    fallbackPersona,
    selectedPersona,
    selectedPersonaId,
    personaVoiceDraft,
    personaVoiceBusy,
    personaAvatarDraft,
    personaAvatarPreviewDraft,
    personaAvatarBusy,
    personaAssets,
    personaAssetConsentConfirmed,
    personaVoiceUploadBusy,
    personaAvatarUploadBusy,
    avatarState: avatar.state,
    sendText,
    sendAudioBlob,
    setSelectedPersonaId,
    setPersonaVoiceDraft,
    saveSelectedPersonaVoice,
    clearSelectedPersonaVoice: resetSelectedPersonaVoice,
    setPersonaAvatarDraft,
    setPersonaAvatarPreviewDraft,
    saveSelectedPersonaAvatar,
    clearSelectedPersonaAvatar: resetSelectedPersonaAvatar,
    setPersonaAssetConsentConfirmed,
    uploadSelectedPersonaVoiceSample,
    uploadSelectedPersonaAvatarImage,
    uploadVoiceCloneReference,
    resetVoiceCloneReference,
    refreshVoiceStatus,
    toggleRecording,
    interrupt,
    uploadDigitalHumanFace,
    resetDigitalHumanFace,
    setVoiceStatus,
    asDisplay,
  };
}
