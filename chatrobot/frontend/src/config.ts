export const config = {
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || '',
  wsBaseUrl: import.meta.env.VITE_WS_BASE_URL || '',
  sessionKey: 'chatrobot_session_id',
  authTokenKey: 'chatrobot_auth_token',
  memoryUserKey: 'chatrobot_memory_user_id',
};

export function getSessionId(userId?: string): string {
  const authenticatedUserId = String(userId || '').trim();
  if (authenticatedUserId) {
    window.localStorage.setItem(config.sessionKey, authenticatedUserId);
    window.localStorage.setItem(config.memoryUserKey, authenticatedUserId);
    return authenticatedUserId;
  }
  const saved = window.localStorage.getItem(config.sessionKey);
  if (saved) {
    return saved;
  }
  const generated = `web-${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`}`;
  window.localStorage.setItem(config.sessionKey, generated);
  return generated;
}

export function buildWsUrl(path: string): string {
  if (path.startsWith('ws://') || path.startsWith('wss://')) return path;
  const base = config.wsBaseUrl.trim();
  if (base) return `${base.replace(/\/$/, '')}${path.startsWith('/') ? path : `/${path}`}`;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path.startsWith('/') ? path : `/${path}`}`;
}
