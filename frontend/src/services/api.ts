import type { Persona, PersonaAvatarAsset, PersonaVoiceAsset, StreamEvent } from '../types';
import { config, getDeviceSnPreference, getDigitalHumanTransportPreference } from '../config';

export function apiUrl(path: string): string {
  const base = config.apiBaseUrl.trim().replace(/\/$/, '');
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

function requestUrl(pathOrUrl: string): string {
  const clean = String(pathOrUrl || '').trim();
  if (/^https?:\/\//i.test(clean)) return clean;
  return apiUrl(clean);
}

export function getAuthToken(): string {
  return window.localStorage.getItem(config.authTokenKey) || '';
}

export function setAuthSession(token: string, userId: string): void {
  window.localStorage.setItem(config.authTokenKey, token);
  if (userId) {
    window.localStorage.setItem(config.personKey, userId);
    window.localStorage.setItem(config.memoryUserKey, userId);
  }
}

export function clearAuthSession(): void {
  window.localStorage.removeItem(config.authTokenKey);
  window.localStorage.removeItem(config.personKey);
  window.localStorage.removeItem(config.memoryUserKey);
}

function authHeaders(extra?: Record<string, string>): HeadersInit {
  const token = getAuthToken();
  return token ? { ...(extra || {}), Authorization: `Bearer ${token}` } : { ...(extra || {}) };
}

function digitalHumanClientOptions(): { deviceSn: string; digital_human_transport: string } {
  return {
    deviceSn: getDeviceSnPreference(),
    digital_human_transport: getDigitalHumanTransportPreference(),
  };
}

function appendDigitalHumanClientOptions(form: FormData): void {
  const options = digitalHumanClientOptions();
  if (options.deviceSn) form.append('deviceSn', options.deviceSn);
  if (options.digital_human_transport) form.append('digital_human_transport', options.digital_human_transport);
}

export async function consumeNdjsonStream(
  response: Response,
  onEvent: (event: StreamEvent) => Promise<void> | void,
): Promise<void> {
  const reader = response.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      const text = line.trim();
      if (!text) continue;
      try {
        await onEvent(JSON.parse(text));
      } catch {
        // Ignore malformed keepalive chunks.
      }
    }
  }
  const tail = buffer.trim();
  if (tail) {
    try {
      await onEvent(JSON.parse(tail));
    } catch {
      // Ignore trailing malformed chunks.
    }
  }
}

export async function sendTextStream(personId: string, text: string, signal?: AbortSignal, roleId?: string, clientTurnId?: number): Promise<Response> {
  const digitalHuman = digitalHumanClientOptions();
  return fetch(apiUrl('/api/chat/text/stream'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      person_id: personId,
      text,
      role_id: roleId || '',
      client_turn_id: clientTurnId || 0,
      ...(digitalHuman.deviceSn ? { deviceSn: digitalHuman.deviceSn } : {}),
      ...(digitalHuman.digital_human_transport ? { digital_human_transport: digitalHuman.digital_human_transport } : {}),
    }),
    signal,
  });
}

export async function sendAudioStream(personId: string, blob: Blob, signal?: AbortSignal, roleId?: string, clientTurnId?: number): Promise<Response> {
  const form = new FormData();
  form.append('file', blob, 'record.webm');
  form.append('person_id', personId);
  if (clientTurnId) form.append('client_turn_id', String(clientTurnId));
  if (roleId) form.append('role_id', roleId);
  appendDigitalHumanClientOptions(form);
  return fetch(apiUrl('/api/chat/audio/stream'), { method: 'POST', headers: authHeaders(), body: form, signal });
}

export async function sendAudioChunk(
  personId: string,
  blob: Blob,
  chunkId: number,
  isFinal: boolean,
  isCumulative: boolean,
  signal?: AbortSignal,
  roleId?: string,
  clientTurnId?: number,
  inputStreamId?: string,
): Promise<Response> {
  const form = new FormData();
  form.append('file', blob, `chunk_${chunkId}.webm`);
  form.append('person_id', personId);
  form.append('chunk_id', String(chunkId));
  form.append('is_final', String(isFinal));
  form.append('is_cumulative', String(isCumulative));
  if (clientTurnId) form.append('client_turn_id', String(clientTurnId));
  if (inputStreamId) form.append('input_stream_id', inputStreamId);
  if (roleId) form.append('role_id', roleId);
  appendDigitalHumanClientOptions(form);
  return fetch(apiUrl('/api/chat/audio/chunk'), { method: 'POST', headers: authHeaders(), body: form, signal });
}

export async function getMemoryHealth(): Promise<unknown> {
  const resp = await fetch(apiUrl('/api/memory/health'), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function getReminders(personId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/list?person_id=${encodeURIComponent(personId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function pollReminders(personId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/poll?person_id=${encodeURIComponent(personId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function getFaceStatus(personId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/digital-human/face/status?person_id=${encodeURIComponent(personId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export interface VoiceReferenceStatus {
  ok: boolean;
  person_id: string;
  voice_clone_enabled: boolean;
  voice_id: string;
  resource_id: string;
  clone_available: boolean;
  profile?: Record<string, unknown>;
}

export async function getVoiceStatus(personId: string): Promise<VoiceReferenceStatus> {
  const resp = await fetch(apiUrl(`/api/tts/voice/status?person_id=${encodeURIComponent(personId)}`), { headers: authHeaders() });
  return readJson<VoiceReferenceStatus>(resp);
}

export async function uploadVoiceReference(
  personId: string,
  file: Blob,
  refText: string,
  filename = 'voice-clone-reference.webm',
): Promise<VoiceReferenceStatus> {
  const form = new FormData();
  form.append('file', file, filename);
  form.append('person_id', personId);
  form.append('ref_text', refText);
  const resp = await fetch(apiUrl('/api/tts/voice/upload'), { method: 'POST', headers: authHeaders(), body: form });
  return readJson<VoiceReferenceStatus>(resp);
}

export async function resetVoiceReference(personId: string): Promise<VoiceReferenceStatus> {
  const resp = await fetch(apiUrl('/api/tts/voice/reset'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ person_id: personId }),
  });
  return readJson<VoiceReferenceStatus>(resp);
}

export async function uploadFace(personId: string, file: File): Promise<Record<string, unknown>> {
  const form = new FormData();
  form.append('file', file);
  form.append('person_id', personId);
  const resp = await fetch(apiUrl('/api/digital-human/face/upload'), { method: 'POST', headers: authHeaders(), body: form });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) throw new Error(String(data.detail || data.message || `服务状态码 ${resp.status}`));
  return data;
}

export async function fetchAuthenticatedObjectUrl(pathOrUrl: string): Promise<string> {
  const clean = String(pathOrUrl || '').trim();
  if (!clean) return '';
  if (/^(blob|data):/i.test(clean)) return clean;
  const resp = await fetch(requestUrl(clean), { headers: authHeaders() });
  if (!resp.ok) throw new Error(`资源加载失败：${resp.status}`);
  const blob = await resp.blob();
  return URL.createObjectURL(blob);
}

export async function resetFace(personId: string): Promise<void> {
  await fetch(apiUrl('/api/digital-human/face/reset'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ person_id: personId }),
  });
}

export async function pollVisionTask(taskId: string, pollUrl?: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(pollUrl || `/vision/tasks/${taskId}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export interface AuthUser {
  id: string;
  username: string;
  display_name: string;
  status: string;
}

export interface AuthConfig {
  ok: boolean;
  auth_enabled: boolean;
  allow_anonymous: boolean;
  password_min_length: number;
  person_id_login_enabled?: boolean;
}

export interface AuthResult {
  ok: boolean;
  access_token: string;
  token_type: string;
  expires_at: number;
  user: AuthUser;
}

export interface PersonaListResult {
  ok: boolean;
  items: Persona[];
  count: number;
  default_role_id: string;
  default_persona_id: string;
  active_persona?: Persona | null;
  fallback_persona?: Persona | null;
}

async function readJson<T>(resp: Response): Promise<T> {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || data.ok === false) {
    throw new Error(String(data.detail || data.error || `服务状态码 ${resp.status}`));
  }
  return data as T;
}

export async function getAuthConfig(): Promise<AuthConfig> {
  const resp = await fetch(apiUrl('/api/auth/config'));
  return readJson<AuthConfig>(resp);
}

export async function getCurrentUser(): Promise<AuthUser | null> {
  const resp = await fetch(apiUrl('/api/auth/me'), { headers: authHeaders() });
  const data = await resp.json().catch(() => ({}));
  const user = data?.user || null;
  if (user?.id) {
    window.localStorage.setItem(config.personKey, String(user.id));
    window.localStorage.setItem(config.memoryUserKey, String(user.id));
  } else {
    clearAuthSession();
  }
  return user;
}

export async function registerUser(username: string, password: string, displayName: string): Promise<AuthResult> {
  const resp = await fetch(apiUrl('/api/auth/register'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password, display_name: displayName }),
  });
  const data = await readJson<AuthResult>(resp);
  setAuthSession(data.access_token, data.user.id);
  return data;
}

export async function loginUser(username: string, password: string): Promise<AuthResult> {
  const resp = await fetch(apiUrl('/api/auth/login'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  const data = await readJson<AuthResult>(resp);
  setAuthSession(data.access_token, data.user.id);
  return data;
}

export async function loginPerson(personId: string): Promise<AuthResult> {
  const resp = await fetch(apiUrl('/api/auth/person-login'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ person_id: personId }),
  });
  const data = await readJson<AuthResult>(resp);
  setAuthSession(data.access_token, data.user.id);
  return data;
}

export async function logoutUser(): Promise<void> {
  await fetch(apiUrl('/api/auth/logout'), { method: 'POST', headers: authHeaders() }).catch(() => undefined);
  clearAuthSession();
}

export async function getPersonas(includeInactive = true): Promise<PersonaListResult> {
  const resp = await fetch(apiUrl(`/api/personas?include_inactive=${includeInactive ? 'true' : 'false'}`), {
    headers: authHeaders(),
  });
  return readJson<PersonaListResult>(resp);
}

export async function createPersona(payload: {
  name: string;
  relation_type: string;
  display_name?: string;
  self_call?: string;
  user_call?: string;
  prompt_style?: string;
  is_default?: boolean;
  is_active?: boolean;
}): Promise<Persona> {
  const resp = await fetch(apiUrl('/api/personas'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  const data = await readJson<{ ok: boolean; persona: Persona }>(resp);
  return data.persona;
}

export async function bindPersonaVoice(
  personaId: string,
  payload: { voice_id: string; voice_name?: string; voice_provider?: string; voice_config?: Record<string, unknown> },
): Promise<Persona> {
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/voice`), {
    method: 'PUT',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  const data = await readJson<{ ok: boolean; persona: Persona }>(resp);
  return data.persona;
}

export async function clearPersonaVoice(personaId: string): Promise<Persona> {
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/voice`), {
    method: 'DELETE',
    headers: authHeaders(),
  });
  const data = await readJson<{ ok: boolean; persona: Persona }>(resp);
  return data.persona;
}

export async function bindPersonaAvatar(
  personaId: string,
  payload: {
    avatar_id: string;
    avatar_name?: string;
    avatar_provider?: string;
    avatar_config?: Record<string, unknown>;
    avatar_preview_url?: string;
  },
): Promise<Persona> {
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/avatar`), {
    method: 'PUT',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  const data = await readJson<{ ok: boolean; persona: Persona }>(resp);
  return data.persona;
}

export async function clearPersonaAvatar(personaId: string): Promise<Persona> {
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/avatar`), {
    method: 'DELETE',
    headers: authHeaders(),
  });
  const data = await readJson<{ ok: boolean; persona: Persona }>(resp);
  return data.persona;
}

export async function uploadPersonaVoiceAsset(
  personaId: string,
  file: File,
  consentConfirmed: boolean,
  voiceName = '',
  voiceProvider = 'qwen3_tts',
): Promise<{ voice_id: string; status: string; asset: PersonaVoiceAsset }> {
  const form = new FormData();
  form.append('file', file);
  form.append('voice_name', voiceName);
  form.append('voice_provider', voiceProvider);
  form.append('consent_confirmed', String(consentConfirmed));
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/voice/upload`), {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  });
  return readJson<{ voice_id: string; status: string; asset: PersonaVoiceAsset }>(resp);
}

export async function uploadPersonaAvatarAsset(
  personaId: string,
  file: File,
  consentConfirmed: boolean,
  avatarName = '',
  avatarProvider = 'flashhead',
): Promise<{ avatar_id: string; status: string; asset: PersonaAvatarAsset }> {
  const form = new FormData();
  form.append('file', file);
  form.append('avatar_name', avatarName);
  form.append('avatar_provider', avatarProvider);
  form.append('consent_confirmed', String(consentConfirmed));
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/avatar/upload`), {
    method: 'POST',
    headers: authHeaders(),
    body: form,
  });
  return readJson<{ avatar_id: string; status: string; asset: PersonaAvatarAsset }>(resp);
}

export async function getPersonaAssets(personaId: string): Promise<{ ok: boolean; voices: PersonaVoiceAsset[]; avatars: PersonaAvatarAsset[] }> {
  const resp = await fetch(apiUrl(`/api/personas/${encodeURIComponent(personaId)}/assets`), {
    headers: authHeaders(),
  });
  return readJson<{ ok: boolean; voices: PersonaVoiceAsset[]; avatars: PersonaAvatarAsset[] }>(resp);
}
