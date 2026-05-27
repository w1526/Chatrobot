import type { StreamEvent } from '../types';
import { config } from '../config';

export function apiUrl(path: string): string {
  const base = config.apiBaseUrl.trim().replace(/\/$/, '');
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

export function getAuthToken(): string {
  return window.localStorage.getItem(config.authTokenKey) || '';
}

export function setAuthSession(token: string, userId: string): void {
  window.localStorage.setItem(config.authTokenKey, token);
  if (userId) {
    window.localStorage.setItem(config.sessionKey, userId);
    window.localStorage.setItem(config.memoryUserKey, userId);
  }
}

export function clearAuthSession(): void {
  window.localStorage.removeItem(config.authTokenKey);
  window.localStorage.removeItem(config.sessionKey);
  window.localStorage.removeItem(config.memoryUserKey);
}

function authHeaders(extra?: Record<string, string>): HeadersInit {
  const token = getAuthToken();
  return token ? { ...(extra || {}), Authorization: `Bearer ${token}` } : { ...(extra || {}) };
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

export async function sendTextStream(sessionId: string, text: string, signal?: AbortSignal): Promise<Response> {
  return fetch(apiUrl('/api/chat/text/stream'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ session_id: sessionId, text }),
    signal,
  });
}

export async function sendAudioStream(sessionId: string, blob: Blob, signal?: AbortSignal): Promise<Response> {
  const form = new FormData();
  form.append('file', blob, 'record.webm');
  form.append('session_id', sessionId);
  return fetch(apiUrl('/api/chat/audio/stream'), { method: 'POST', headers: authHeaders(), body: form, signal });
}

export async function sendAudioChunk(
  sessionId: string,
  blob: Blob,
  chunkId: number,
  isFinal: boolean,
  isCumulative: boolean,
  signal?: AbortSignal,
): Promise<Response> {
  const form = new FormData();
  form.append('file', blob, `chunk_${chunkId}.webm`);
  form.append('session_id', sessionId);
  form.append('chunk_id', String(chunkId));
  form.append('is_final', String(isFinal));
  form.append('is_cumulative', String(isCumulative));
  return fetch(apiUrl('/api/chat/audio/chunk'), { method: 'POST', headers: authHeaders(), body: form, signal });
}

export async function getMemoryHealth(): Promise<unknown> {
  const resp = await fetch(apiUrl('/api/memory/health'), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function getReminders(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/list?session_id=${encodeURIComponent(sessionId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function pollReminders(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/poll?session_id=${encodeURIComponent(sessionId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function getFaceStatus(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/digital-human/face/status?session_id=${encodeURIComponent(sessionId)}`), { headers: authHeaders() });
  return resp.json().catch(() => ({}));
}

export async function uploadFace(sessionId: string, file: File): Promise<Record<string, unknown>> {
  const form = new FormData();
  form.append('file', file);
  form.append('session_id', sessionId);
  const resp = await fetch(apiUrl('/api/digital-human/face/upload'), { method: 'POST', headers: authHeaders(), body: form });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) throw new Error(String(data.detail || data.message || `HTTP ${resp.status}`));
  return data;
}

export async function resetFace(sessionId: string): Promise<void> {
  await fetch(apiUrl('/api/digital-human/face/reset'), {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ session_id: sessionId }),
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
}

export interface AuthResult {
  ok: boolean;
  access_token: string;
  token_type: string;
  expires_at: number;
  user: AuthUser;
}

async function readJson<T>(resp: Response): Promise<T> {
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || data.ok === false) {
    throw new Error(String(data.detail || data.error || `HTTP ${resp.status}`));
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
    window.localStorage.setItem(config.sessionKey, String(user.id));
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

export async function logoutUser(): Promise<void> {
  await fetch(apiUrl('/api/auth/logout'), { method: 'POST', headers: authHeaders() }).catch(() => undefined);
  clearAuthSession();
}
