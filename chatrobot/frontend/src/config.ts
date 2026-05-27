export const config = {
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || '',
  wsBaseUrl: import.meta.env.VITE_WS_BASE_URL || '',
  sessionKey: 'chatrobot_session_id',
  authTokenKey: 'chatrobot_auth_token',
};

export function getSessionId(): string {
  const saved = window.localStorage.getItem(config.sessionKey);
  if (
    saved
    && !/^web-[a-z0-9]+$/i.test(saved)
    && !/^user_[0-9a-f]+$/i.test(saved)
    && !/^[0-9a-f]{32}$/i.test(saved)
  ) {
    return saved;
  }
  window.localStorage.setItem(config.sessionKey, 'wangca');
  return 'wangca';
}

export function buildWsUrl(path: string): string {
  if (path.startsWith('ws://') || path.startsWith('wss://')) return path;
  const base = config.wsBaseUrl.trim();
  if (base) return `${base.replace(/\/$/, '')}${path.startsWith('/') ? path : `/${path}`}`;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path.startsWith('/') ? path : `/${path}`}`;
}
