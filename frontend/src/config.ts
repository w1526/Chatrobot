export const config = {
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || '',
  wsBaseUrl: import.meta.env.VITE_WS_BASE_URL || '',
  personKey: 'chatrobot_person_id',
  authTokenKey: 'chatrobot_auth_token',
  memoryUserKey: 'chatrobot_memory_user_id',
  digitalHumanTransportKey: 'chatrobot_digital_human_transport',
  deviceSnKey: 'chatrobot_device_sn',
};

type DigitalHumanTransportPreference = '' | 'legacy' | 'ws_av_clocked';

function browserStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.localStorage : null;
  } catch {
    return null;
  }
}

function queryValue(names: string[]): string {
  if (typeof window === 'undefined') return '';
  const params = new URLSearchParams(window.location.search || '');
  for (const name of names) {
    const value = params.get(name);
    if (value !== null) return value.trim();
  }
  return '';
}

function normalizeDigitalHumanTransport(value: string): DigitalHumanTransportPreference {
  const clean = String(value || '').trim().toLowerCase();
  return clean === 'legacy' || clean === 'ws_av_clocked' ? clean : '';
}

export function getDigitalHumanTransportPreference(): DigitalHumanTransportPreference {
  const storage = browserStorage();
  const fromUrl = queryValue(['digital_human_transport', 'digitalHumanTransport']);
  const normalizedUrl = normalizeDigitalHumanTransport(fromUrl);
  if (normalizedUrl) {
    storage?.setItem(config.digitalHumanTransportKey, normalizedUrl);
    return normalizedUrl;
  }
  return normalizeDigitalHumanTransport(storage?.getItem(config.digitalHumanTransportKey) || '');
}

export function getDeviceSnPreference(): string {
  const storage = browserStorage();
  const fromUrl = queryValue(['deviceSn', 'device_sn']);
  if (fromUrl) {
    storage?.setItem(config.deviceSnKey, fromUrl);
    return fromUrl;
  }
  return (storage?.getItem(config.deviceSnKey) || '').trim();
}

export function getPersonId(userId?: string): string {
  const authenticatedUserId = String(userId || '').trim();
  if (authenticatedUserId) {
    window.localStorage.setItem(config.personKey, authenticatedUserId);
    window.localStorage.setItem(config.memoryUserKey, authenticatedUserId);
    return authenticatedUserId;
  }
  const saved = window.localStorage.getItem(config.personKey);
  if (saved) {
    return saved;
  }
  const generated = `web-${globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`}`;
  window.localStorage.setItem(config.personKey, generated);
  return generated;
}

export function buildWsUrl(path: string): string {
  if (path.startsWith('ws://') || path.startsWith('wss://')) return path;
  const base = config.wsBaseUrl.trim();
  if (base) return `${base.replace(/\/$/, '')}${path.startsWith('/') ? path : `/${path}`}`;
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}${path.startsWith('/') ? path : `/${path}`}`;
}
