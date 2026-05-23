export function asDisplay(value: unknown, fallback = '暂无数据'): string {
  if (value == null || value === '') return fallback;
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export function publicUrl(url: unknown): string {
  const clean = String(url || '').trim();
  if (!clean) return '';
  if (clean.startsWith('http://') || clean.startsWith('https://')) return clean;
  return clean.startsWith('/') ? clean : `/${clean}`;
}

export function isFlashHeadMode(mode: unknown): boolean {
  return ['flashhead_2d', 'soulx_flashhead', 'soulx_flashhead_2d', '2d_clone'].includes(String(mode || '').toLowerCase());
}

export function isRealtimeMode(mode: unknown): boolean {
  return ['musetalk', 'musetalk_v15', 'livetalking', 'livetalking_musetalk', 'realtime_2d'].includes(String(mode || '').toLowerCase());
}

export function digitalHumanEngineLabel(mode: unknown): string {
  if (isFlashHeadMode(mode)) return 'FlashHead 分段视频';
  if (isRealtimeMode(mode)) return 'MuseTalk 实时流';
  return String(mode || 'FlashHead 分段视频');
}
