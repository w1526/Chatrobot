import type { StreamEvent } from '../types';
import { config } from '../config';

function apiUrl(path: string): string {
  const base = config.apiBaseUrl.trim().replace(/\/$/, '');
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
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
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId, text }),
    signal,
  });
}

export async function sendAudioStream(sessionId: string, blob: Blob, signal?: AbortSignal): Promise<Response> {
  const form = new FormData();
  form.append('file', blob, 'record.webm');
  form.append('session_id', sessionId);
  return fetch(apiUrl('/api/chat/audio/stream'), { method: 'POST', body: form, signal });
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
  return fetch(apiUrl('/api/chat/audio/chunk'), { method: 'POST', body: form, signal });
}

export async function getMemoryHealth(): Promise<unknown> {
  const resp = await fetch(apiUrl('/api/memory/health'));
  return resp.json().catch(() => ({}));
}

export async function getReminders(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/list?session_id=${encodeURIComponent(sessionId)}`));
  return resp.json().catch(() => ({}));
}

export async function pollReminders(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/reminders/poll?session_id=${encodeURIComponent(sessionId)}`));
  return resp.json().catch(() => ({}));
}

export async function getFaceStatus(sessionId: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(`/api/digital-human/face/status?session_id=${encodeURIComponent(sessionId)}`));
  return resp.json().catch(() => ({}));
}

export async function uploadFace(sessionId: string, file: File): Promise<Record<string, unknown>> {
  const form = new FormData();
  form.append('file', file);
  form.append('session_id', sessionId);
  const resp = await fetch(apiUrl('/api/digital-human/face/upload'), { method: 'POST', body: form });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) throw new Error(String(data.detail || data.message || `HTTP ${resp.status}`));
  return data;
}

export async function resetFace(sessionId: string): Promise<void> {
  await fetch(apiUrl('/api/digital-human/face/reset'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export async function pollVisionTask(taskId: string, pollUrl?: string): Promise<Record<string, unknown>> {
  const resp = await fetch(apiUrl(pollUrl || `/vision/tasks/${taskId}`));
  return resp.json().catch(() => ({}));
}
