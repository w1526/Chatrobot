import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from 'react';
import type { ChatMessage, Persona, PersonaAvatarAsset, PersonaVoiceAsset, RelationPreset, ReminderItem, StatusCardState, StatusKind, StreamEvent } from '../types';
import { bindPersonaAvatar, bindPersonaVoice, clearPersonaAvatar, clearPersonaVoice, consumeNdjsonStream, createPersona, fetchAuthenticatedObjectUrl, getMemoryHealth, getPersonaAssets, getPersonas, getReminders, getVoiceStatus, materializePresetPersona, pollReminders, resetVoiceReference, sendAudioChunk, sendAudioStream, sendTextStream, uploadPersonaAvatarAsset, uploadPersonaVoiceAsset, uploadVoiceReference } from '../services/api';
import { asDisplay, assetStatusLabel, digitalHumanEngineLabel, publicUrl } from '../services/format';
import { getPersonId } from '../config';
import { useTtsPlayer } from './useTtsPlayer';
import { useAvatarQueue } from './useAvatarQueue';

const statusTitles: Record<string, string> = {
  asr: '语音识别',
  intent: 'ReACT 决策',
  memory: '长期记忆',
  mcp: '联网搜索',
  emotion: '情绪识别',
  health: '异常检测',
  tts: '语音合成',
  playback: '音频播放',
  avatar: '2D 数字人',
  trace: '流程耗时',
};

const relationDefaults: Record<string, { name: string; userCall: string }> = {
  son: { name: '儿子', userCall: '爸' },
  daughter: { name: '女儿', userCall: '妈' },
  spouse: { name: '配偶', userCall: '你' },
  daughter_in_law: { name: '儿媳', userCall: '您' },
  son_in_law: { name: '女婿', userCall: '您' },
  grand_child: { name: '孙辈', userCall: '您' },
  nephew_niece: { name: '侄甥辈', userCall: '您' },
  other: { name: '其他', userCall: '您' },
  unknown: { name: '未知', userCall: '您' },
  grandson: { name: '孙子', userCall: '爷爷' },
  granddaughter: { name: '孙女', userCall: '奶奶' },
  family: { name: '家属', userCall: '长辈' },
};

const defaultRelationPresets: RelationPreset[] = [
  { relation_code: 1, symbol: 'SON', relation_type: 'son', label: '儿子', meaning: '儿子', chat_selectable: true },
  { relation_code: 2, symbol: 'DAUGHTER', relation_type: 'daughter', label: '女儿', meaning: '女儿', chat_selectable: true },
  { relation_code: 3, symbol: 'SPOUSE', relation_type: 'spouse', label: '配偶', meaning: '配偶', chat_selectable: true },
  { relation_code: 4, symbol: 'DAUGHTER_IN_LAW', relation_type: 'daughter_in_law', label: '儿媳', meaning: '儿媳', chat_selectable: true },
  { relation_code: 5, symbol: 'SON_IN_LAW', relation_type: 'son_in_law', label: '女婿', meaning: '女婿', chat_selectable: true },
  { relation_code: 6, symbol: 'GRAND_CHILD', relation_type: 'grand_child', label: '孙辈', meaning: '孙辈', chat_selectable: true },
  { relation_code: 7, symbol: 'NEPHEW_NIECE', relation_type: 'nephew_niece', label: '侄甥辈', meaning: '侄甥辈', chat_selectable: true },
  { relation_code: 9, symbol: 'OTHER', relation_type: 'other', label: '其他', meaning: '其他', chat_selectable: true },
  { relation_code: 99, symbol: 'UNKNOWN', relation_type: 'unknown', label: '未知', meaning: '未知', chat_selectable: true },
];

function presetRoleValue(relationCode: number): string {
  return `preset:${relationCode}`;
}

function relationCodeFromRoleValue(value: string): number | undefined {
  const match = /^preset:(\d+)$/.exec(String(value || ''));
  return match ? Number(match[1]) : undefined;
}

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

function personaFromPreset(userId: string, preset?: RelationPreset): Persona | null {
  if (!preset) return null;
  return {
    id: '',
    role_id: '',
    persona_id: '',
    user_id: userId,
    name: preset.label,
    relation_type: preset.relation_type,
    relation_code: preset.relation_code,
    relation_symbol: preset.symbol,
    relation_label: preset.label,
    display_name: preset.label,
    self_call: '我',
    user_call: relationDefaults[preset.relation_type]?.userCall || '您',
    prompt_style: `预设聊天角色：${preset.label}`,
    voice_id: '',
    voice_name: '',
    voice_provider: 'default',
    voice_config: {},
    avatar_id: '',
    avatar_name: '',
    avatar_provider: 'default',
    avatar_config: {},
    avatar_preview_url: '',
    is_default: false,
    is_active: true,
    created_at: '',
    updated_at: '',
    is_builtin: false,
    persona_source: 'relation_preset_pending',
  };
}

function summarizeMemory(event: StreamEvent): unknown {
  if (Array.isArray(event.memory_context) && event.memory_context.length) return event.memory_context.slice(0, 5);
  if (event.memory_retrieved && Object.keys(event.memory_retrieved).length) return event.memory_retrieved;
  return '未命中明显长期记忆';
}

function hasMcpSearchEvidence(event: StreamEvent): boolean {
  const result = event.mcp_result || {};
  const provider = String(result.provider || '').toLowerCase();
  const toolType = String(event.tool_type || result.tool_type || event.mcp_tool_name || result.tool_name || '').toLowerCase();
  const results = Array.isArray(result.results) ? result.results : [];
  const toolRounds = Number(event.tool_rounds || 0);
  const hasResultPayload = Boolean(
    results.length > 0 ||
    result.query ||
    result.answer ||
    result.preview_text ||
    result.error ||
    result.http_status ||
    result.elapsed_ms ||
    event.search_preview_text,
  );
  const hasExecutionEvidence = event.tool_used === true || toolRounds > 0 || hasResultPayload;
  const isSearchTool = provider === 'tavily' || toolType === 'tavily_search' || toolType.includes('search') || Boolean(result.query || event.mcp_search_query);
  return Boolean(
    hasExecutionEvidence &&
    isSearchTool
  );
}

function summarizeMcp(event: StreamEvent): unknown {
  const result = event.mcp_result || {};
  return {
    search_invoked: hasMcpSearchEvidence(event),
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
  canvasRef?: RefObject<HTMLCanvasElement | null>,
) {
  const [personId, setPersonId] = useState(() => getPersonId(userId));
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
  const [relationPresets, setRelationPresets] = useState<RelationPreset[]>(defaultRelationPresets);
  const [fallbackPersona, setFallbackPersona] = useState<Persona | null>(null);
  const [selectedRoleId, setSelectedRoleId] = useState('');
  const [personaVoiceDraft, setPersonaVoiceDraft] = useState('');
  const [personaVoiceBusy, setPersonaVoiceBusy] = useState(false);
  const [personaAvatarDraft, setPersonaAvatarDraft] = useState('');
  const [personaAvatarPreviewDraft, setPersonaAvatarPreviewDraft] = useState('');
  const [personaAvatarBusy, setPersonaAvatarBusy] = useState(false);
  const [personaAssets, setPersonaAssets] = useState<{ voices: PersonaVoiceAsset[]; avatars: PersonaAvatarAsset[] }>({ voices: [], avatars: [] });
  const [personaVoiceUploadBusy, setPersonaVoiceUploadBusy] = useState(false);
  const [personaAvatarUploadBusy, setPersonaAvatarUploadBusy] = useState(false);
  const [newPersonaDraft, setNewPersonaDraft] = useState({ relation_type: 'son', name: '儿子', user_call: '爸' });
  const [newPersonaBusy, setNewPersonaBusy] = useState(false);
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
  const avatar = useAvatarQueue(videoRef, standbyVideoRef, canvasRef);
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
    const data = await getReminders(personId).catch(() => ({ items: [] }));
    const items = Array.isArray(data.items) ? data.items as ReminderItem[] : [];
    setReminders(items);
  }, [personId]);

  const refreshPersonas = useCallback(async () => {
    const data = await getPersonas(false).catch(() => null);
    if (!data) {
      setPersonas([]);
      setRelationPresets(defaultRelationPresets);
      setFallbackPersona(null);
      setSelectedRoleId('');
      return;
    }
    const items = Array.isArray(data.items) ? data.items.filter((item) => item?.is_active) : [];
    const presets = Array.isArray(data.relation_presets) && data.relation_presets.length ? data.relation_presets.filter((item) => item.chat_selectable) : defaultRelationPresets;
    const nextFallback = data.fallback_persona || null;
    setPersonas(items);
    setRelationPresets(presets);
    setFallbackPersona(nextFallback);
    setSelectedRoleId((prev) => {
      if (prev && items.some((item) => item.id === prev)) return prev;
      const prevRelationCode = relationCodeFromRoleValue(prev);
      if (prevRelationCode && presets.some((item) => item.relation_code === prevRelationCode)) return prev;
      const activeId = String(data.active_persona?.role_id || data.active_persona?.id || data.default_role_id || data.default_persona_id || '');
      return items.some((item) => item.id === activeId) ? activeId : '';
    });
  }, []);

  const selectedRelationCode = useMemo(() => relationCodeFromRoleValue(selectedRoleId), [selectedRoleId]);
  const selectedPersonaId = selectedRelationCode ? '' : selectedRoleId;
  const selectedRelationPreset = useMemo(
    () => relationPresets.find((item) => item.relation_code === selectedRelationCode) || null,
    [relationPresets, selectedRelationCode],
  );
  const materializedPresetPersona = useMemo(
    () => selectedRelationCode ? personas.find((item) => Number(item.relation_code || 0) === selectedRelationCode) || null : null,
    [personas, selectedRelationCode],
  );
  const selectedPersona = useMemo(
    () => {
      if (selectedRelationCode) return materializedPresetPersona || personaFromPreset(personId, selectedRelationPreset || undefined);
      return personas.find((item) => item.id === selectedRoleId) || (selectedRoleId ? null : fallbackPersona);
    },
    [fallbackPersona, materializedPresetPersona, personId, personas, selectedRelationCode, selectedRelationPreset, selectedRoleId],
  );

  const ensureSelectedPersonaId = useCallback(async () => {
    if (!selectedRelationCode) return selectedRoleId;
    if (materializedPresetPersona?.id) return materializedPresetPersona.id;
    const persona = await materializePresetPersona(selectedRelationCode);
    await refreshPersonas();
    setSelectedRoleId(presetRoleValue(selectedRelationCode));
    return persona.id;
  }, [materializedPresetPersona?.id, refreshPersonas, selectedRelationCode, selectedRoleId]);

  const applyDone = useCallback((event: StreamEvent) => {
    const decision = (event.decision_result || {}) as Record<string, unknown>;
    setStatus('intent', event.react_error && Object.keys(event.react_error as Record<string, unknown>).length ? 'error' : 'success', '完成', {
      decision_status: event.decision_status || decision.decision_status || 'ok',
      action: decision.action || decision.next_action || 'respond',
      reason: decision.reason || '',
      error: event.react_error || {},
    });
    setStatus('memory', 'success', '完成', summarizeMemory(event));
    const mcpSearchInvoked = hasMcpSearchEvidence(event);
    setStatus('mcp', mcpSearchInvoked ? 'success' : 'waiting', mcpSearchInvoked ? '已调用' : '未触发', summarizeMcp(event));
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
      const phase = String(event.phase || '');
      const target = phase.startsWith('react.decision') ? 'intent' : (phase.startsWith('react.tool') ? 'mcp' : 'tts');
      setStatus(target, 'error', '失败', event.error || event.message || event.error_message || event);
      setRuntimeState('error');
    }
  }, [appendMessage, applyDone, avatar, refreshReminders, setStatus, tts, updateMessage]);

  const sendText = useCallback(async (text: string) => {
    const clean = text.trim();
    if (busy) return;
    if (!clean) return;
    const turnId = await beginTurn();
    resetPanels();
    setStatus('asr', 'success', '文本输入', '本轮为文本输入，已跳过语音识别');
    setStatus('intent', 'processing', '处理中', '正在由 ReACT 判断下一步');
    appendMessage('user', clean);
    botMessageIdRef.current = appendMessage('assistant', '', { streaming: true });
    setBusy(true);
    setRuntimeState('thinking');
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const resp = await sendTextStream(personId, clean, controller.signal, selectedPersonaId || undefined, selectedRelationCode);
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
  }, [appendMessage, beginTurn, busy, handleEvent, resetPanels, selectedPersonaId, selectedRelationCode, personId, setStatus]);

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
      const resp = await sendAudioStream(personId, blob, controller.signal, selectedPersonaId || undefined, selectedRelationCode);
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
  }, [appendMessage, beginTurn, handleEvent, resetPanels, selectedPersonaId, selectedRelationCode, personId, setStatus]);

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
        personId,
        blob,
        chunkId,
        isFinal,
        true,
        isFinal ? controller?.signal : undefined,
        selectedPersonaId || undefined,
        selectedRelationCode,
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
  }, [appendMessage, beginTurn, handleEvent, selectedPersonaId, selectedRelationCode, personId, setStatus]);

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

  const refreshVoiceStatus = useCallback(async () => {
    const data = await getVoiceStatus(personId).catch(() => null);
    if (!data) {
      setVoiceCloneEnabled(false);
      setVoiceStatus('状态未知');
      return;
    }
    const enabled = !!data.voice_clone_enabled;
    setVoiceCloneEnabled(enabled);
    setVoiceStatus(enabled ? '克隆音色已启用' : '默认音色');
  }, [personId]);

  const uploadVoiceCloneReference = useCallback(async (file: Blob, filename: string, refText: string) => {
    try {
      const data = await uploadVoiceReference(personId, file, refText, filename);
      const voiceId = data.voice_id || String(data.profile?.voice_id || '');
      setVoiceCloneEnabled(true);
      setVoiceStatus('克隆音色已启用');
      setStatus('tts', 'success', '克隆音色已启用', `参考音频已上传，下一轮语音合成将使用 ${voiceId || '当前克隆音色'}。`);
      await refreshVoiceStatus();
    } catch (error) {
      setStatus('tts', 'error', '语音克隆失败', error instanceof Error ? error.message : String(error));
      throw error;
    }
  }, [refreshVoiceStatus, personId, setStatus]);

  const resetVoiceCloneReference = useCallback(async () => {
    try {
      await resetVoiceReference(personId);
      setVoiceCloneEnabled(false);
      setVoiceStatus('默认音色');
      setStatus('tts', 'success', '已恢复默认音色', '当前会话已切回系统默认音色。');
      await refreshVoiceStatus();
    } catch (error) {
      setStatus('tts', 'error', '恢复默认音色失败', error instanceof Error ? error.message : String(error));
      throw error;
    }
  }, [refreshVoiceStatus, personId, setStatus]);

  const refreshMemoryHealth = useCallback(async () => {
    const data = await getMemoryHealth().catch((error) => ({ error: error instanceof Error ? error.message : String(error) }));
    setMemoryHealth(data);
  }, []);

  const updateNewPersonaDraft = useCallback((patch: Partial<typeof newPersonaDraft>) => {
    setNewPersonaDraft((prev) => {
      const next = { ...prev, ...patch };
      if (patch.relation_type) {
        const defaults = relationDefaults[patch.relation_type] || relationDefaults.family;
        next.name = defaults.name;
        next.user_call = defaults.userCall;
      }
      return next;
    });
  }, []);

  const saveNewPersona = useCallback(async () => {
    const relationType = newPersonaDraft.relation_type || 'family';
    const defaults = relationDefaults[relationType] || relationDefaults.family;
    const relationCode = relationPresets.find((item) => item.relation_type === relationType)?.relation_code;
    const name = newPersonaDraft.name.trim() || defaults.name;
    const userCall = newPersonaDraft.user_call.trim() || defaults.userCall;
    try {
      setNewPersonaBusy(true);
      const persona = await createPersona({
        name,
        relation_type: relationType,
        relation_code: relationCode,
        display_name: name,
        self_call: '我',
        user_call: userCall,
        is_active: true,
        is_default: false,
      });
      await refreshPersonas();
      setSelectedRoleId(persona.id);
      setStatus('avatar', 'success', '角色已创建', `${name} 已创建，可继续绑定形象和音色。`);
      return persona;
    } catch (error) {
      setStatus('avatar', 'error', '角色创建失败', error instanceof Error ? error.message : String(error));
      throw error;
    } finally {
      setNewPersonaBusy(false);
    }
  }, [newPersonaDraft.name, newPersonaDraft.relation_type, newPersonaDraft.user_call, refreshPersonas, relationPresets, setStatus]);

  const updateSelectedPersonaVoice = useCallback(async () => {
    if (!selectedRoleId) return;
    const personaId = await ensureSelectedPersonaId();
    if (!personaId) return;
    const voiceId = personaVoiceDraft.trim();
    if (!voiceId) {
      await clearPersonaVoice(personaId);
    } else {
      await bindPersonaVoice(personaId, {
        voice_id: voiceId,
        voice_name: voiceId,
        voice_provider: 'qwen3_tts',
        voice_config: {},
      });
    }
    await refreshPersonas();
  }, [ensureSelectedPersonaId, personaVoiceDraft, refreshPersonas, selectedRoleId]);

  const clearSelectedPersonaVoice = useCallback(async () => {
    if (!selectedRoleId) return;
    const personaId = await ensureSelectedPersonaId();
    if (!personaId) return;
    await clearPersonaVoice(personaId);
    await refreshPersonas();
  }, [ensureSelectedPersonaId, refreshPersonas, selectedRoleId]);

  const updateSelectedPersonaAvatar = useCallback(async () => {
    if (!selectedRoleId) return;
    const personaId = await ensureSelectedPersonaId();
    if (!personaId) return;
    const avatarId = personaAvatarDraft.trim();
    const currentAvatarProvider = personas.find((item) => item.id === personaId)?.avatar_provider || 'flashhead';
    if (!avatarId) {
      await clearPersonaAvatar(personaId);
    } else {
      await bindPersonaAvatar(personaId, {
        avatar_id: avatarId,
        avatar_name: avatarId,
        avatar_provider: currentAvatarProvider,
        avatar_config: {},
        avatar_preview_url: personaAvatarPreviewDraft.trim(),
      });
    }
    await refreshPersonas();
  }, [ensureSelectedPersonaId, personaAvatarDraft, personaAvatarPreviewDraft, personas, refreshPersonas, selectedRoleId]);

  const clearSelectedPersonaAvatar = useCallback(async () => {
    if (!selectedRoleId) return;
    const personaId = await ensureSelectedPersonaId();
    if (!personaId) return;
    await clearPersonaAvatar(personaId);
    await refreshPersonas();
  }, [ensureSelectedPersonaId, refreshPersonas, selectedRoleId]);

  const refreshPersonaAssets = useCallback(async () => {
    const assetPersonaId = selectedRelationCode ? materializedPresetPersona?.id || '' : selectedRoleId;
    if (!assetPersonaId) {
      setPersonaAssets({ voices: [], avatars: [] });
      return;
    }
    const data = await getPersonaAssets(assetPersonaId).catch(() => ({ voices: [], avatars: [] }));
    setPersonaAssets({
      voices: Array.isArray(data.voices) ? data.voices : [],
      avatars: Array.isArray(data.avatars) ? data.avatars : [],
    });
  }, [materializedPresetPersona?.id, selectedRelationCode, selectedRoleId]);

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
    const nextPersonId = getPersonId(userId);
    setPersonId((prev) => (prev === nextPersonId ? prev : nextPersonId));
  }, [userId]);

  const selectedPersonaAvatarPreview = selectedPersona?.avatar_preview_url || '';

  useEffect(() => {
    let cancelled = false;
    const rawUrl = selectedPersonaAvatarPreview || '';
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
  }, [avatar.setFace, selectedPersonaAvatarPreview]);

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
    void refreshVoiceStatus();
  }, [refreshVoiceStatus]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      void pollReminders(personId).then((data) => {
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
  }, [appendMessage, refreshReminders, personId, setStatus]);

  useEffect(() => {
    if (!selectedRoleId) {
      setPersonaAssets({ voices: [], avatars: [] });
      return undefined;
    }
    void refreshPersonaAssets();
    void refreshPersonas();
    const timer = window.setInterval(() => {
      void refreshPersonaAssets();
      void refreshPersonas();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [refreshPersonaAssets, refreshPersonas, selectedRoleId]);

  const saveSelectedPersonaVoice = useCallback(async () => {
    try {
      setPersonaVoiceBusy(true);
      await updateSelectedPersonaVoice();
      setStatus('tts', 'success', '音色已更新', selectedRoleId ? `家属音色绑定已保存：${personaVoiceDraft.trim() || '默认音色'}` : '未选择家属角色');
    } catch (error) {
      setStatus('tts', 'error', '音色保存失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaVoiceBusy(false);
    }
  }, [personaVoiceDraft, selectedRoleId, setStatus, updateSelectedPersonaVoice]);

  const resetSelectedPersonaVoice = useCallback(async () => {
    try {
      setPersonaVoiceBusy(true);
      await clearSelectedPersonaVoice();
      setPersonaVoiceDraft('');
      setStatus('tts', 'success', '已恢复默认', '当前家属角色已恢复系统默认音色');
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
      setStatus('avatar', 'success', '形象已更新', selectedRoleId ? `家属形象绑定已保存：${personaAvatarDraft.trim() || '默认形象'}` : '未选择家属角色');
    } catch (error) {
      setStatus('avatar', 'error', '形象保存失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaAvatarBusy(false);
    }
  }, [personaAvatarDraft, selectedRoleId, setStatus, updateSelectedPersonaAvatar]);

  const resetSelectedPersonaAvatar = useCallback(async () => {
    try {
      setPersonaAvatarBusy(true);
      await clearSelectedPersonaAvatar();
      setPersonaAvatarDraft('');
      setPersonaAvatarPreviewDraft('');
      setStatus('avatar', 'success', '已恢复默认', '当前家属角色已恢复系统默认数字人形象');
    } catch (error) {
      setStatus('avatar', 'error', '恢复默认失败', error instanceof Error ? error.message : String(error));
    } finally {
      setPersonaAvatarBusy(false);
    }
  }, [clearSelectedPersonaAvatar, setStatus]);

  const uploadSelectedPersonaVoiceSample = useCallback(async (file: File) => {
    if (!selectedRoleId) return;
    try {
      setPersonaVoiceUploadBusy(true);
      const personaId = await ensureSelectedPersonaId();
      if (!personaId) return;
      const result = await uploadPersonaVoiceAsset(
        personaId,
        file,
        true,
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
  }, [ensureSelectedPersonaId, refreshPersonaAssets, refreshPersonas, selectedPersona?.voice_provider, selectedRoleId, setStatus]);

  const uploadSelectedPersonaAvatarImage = useCallback(async (file: File) => {
    if (!selectedRoleId) return;
    try {
      setPersonaAvatarUploadBusy(true);
      const personaId = await ensureSelectedPersonaId();
      if (!personaId) return;
      const result = await uploadPersonaAvatarAsset(
        personaId,
        file,
        true,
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
  }, [ensureSelectedPersonaId, refreshPersonaAssets, refreshPersonas, selectedPersona?.avatar_provider, selectedRoleId, setStatus]);

  const statusList = useMemo(() => Object.values(statuses), [statuses]);
  const canInterrupt = busy || tts.status === 'playing' || avatar.state.playing || avatar.state.queueSize > 0;

  return {
    personId,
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
    relationPresets,
    fallbackPersona,
    selectedPersona,
    selectedRoleId,
    selectedRelationCode,
    personaVoiceDraft,
    personaVoiceBusy,
    personaAvatarDraft,
    personaAvatarPreviewDraft,
    personaAvatarBusy,
    personaAssets,
    personaVoiceUploadBusy,
    personaAvatarUploadBusy,
    newPersonaDraft,
    newPersonaBusy,
    avatarState: avatar.state,
    sendText,
    sendAudioBlob,
    setSelectedRoleId,
    updateNewPersonaDraft,
    saveNewPersona,
    setPersonaVoiceDraft,
    saveSelectedPersonaVoice,
    clearSelectedPersonaVoice: resetSelectedPersonaVoice,
    setPersonaAvatarDraft,
    setPersonaAvatarPreviewDraft,
    saveSelectedPersonaAvatar,
    clearSelectedPersonaAvatar: resetSelectedPersonaAvatar,
    uploadSelectedPersonaVoiceSample,
    uploadSelectedPersonaAvatarImage,
    uploadVoiceCloneReference,
    resetVoiceCloneReference,
    refreshVoiceStatus,
    toggleRecording,
    interrupt,
    setVoiceStatus,
    asDisplay,
  };
}
