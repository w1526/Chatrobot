const runtimeStateLabels: Record<string, string> = {
  idle: '待命',
  listening: '监听中',
  transcribing: '识别中',
  thinking: '思考中',
  tool_calling: '工具调用中',
  speaking: '播报中',
  interrupted: '已中断',
  alerting: '告警中',
  error: '异常',
};

const providerLabels: Record<string, string> = {
  default: '默认',
  qwen3_tts: 'Qwen3-TTS',
  flashhead: 'FlashHead',
  bocha: 'Bocha 搜索',
  bocha_web_search: 'Bocha 搜索',
  'bocha.web_search': 'Bocha 搜索',
  searxng: 'SearXNG 搜索',
};

const reminderPriorityLabels: Record<string, string> = {
  low: '低',
  medium: '中',
  high: '高',
  normal: '普通',
  urgent: '紧急',
};

const assetStatusLabels: Record<string, string> = {
  pending: '等待中',
  queued: '排队中',
  processing: '处理中',
  running: '运行中',
  ready: '就绪',
  completed: '已完成',
  success: '成功',
  failed: '失败',
  error: '失败',
  cancelled: '已取消',
  active: '启用中',
  inactive: '未启用',
};

const eventTypeLabels: Record<string, string> = {
  state: '状态更新',
  transcript: '完整转写',
  utterance_pending: '等待继续说',
  partial_transcript: '部分转写',
  token: '回复增量',
  done: '处理完成',
  error: '异常',
  tts_error: '语音合成异常',
  audio_meta: '音频信息',
  audio_chunk: '音频片段',
  tts_segment_queued: '语音片段排队',
  tts_segment_start: '语音片段开始',
  tts_segment_end: '语音片段完成',
  digital_human_start: '数字人启动',
  digital_human_stream: '数字人流式更新',
  digital_human_segment_queued: '数字人片段排队',
  digital_human_segment: '数字人片段就绪',
  digital_human_segment_error: '数字人片段失败',
  digital_human_segment_done: '数字人片段完成',
  digital_human_done: '数字人完成',
  frame: '实时帧',
};

const modeLabels: Record<string, string> = {
  flashhead_2d: 'FlashHead 2D',
  soulx_flashhead: 'SoulX FlashHead',
  soulx_flashhead_2d: 'SoulX FlashHead 2D',
  '2d_clone': '2D 克隆模式',
  musetalk: 'MuseTalk',
  musetalk_v15: 'MuseTalk V1.5',
  realtime_2d: '2D 实时模式',
};

const displayKeyLabels: Record<string, string> = {
  need_external_search: '是否需要联网',
  query: '查询词',
  provider: '提供方',
  results: '结果列表',
  preview: '摘要预览',
  error: '错误',
  mode: '模式',
  voice_id: '音色编号',
  voice_name: '音色名称',
  voice_provider: '音色提供方',
  voice_fallback: '音色回退',
  voice_fallback_reason: '音色回退原因',
  segments: '片段列表',
  audio_urls: '音频链接',
  audio_url: '音频地址',
  avatar_id: '形象编号',
  avatar_name: '形象名称',
  avatar_provider: '形象提供方',
  avatar_fallback: '形象回退',
  avatar_fallback_reason: '形象回退原因',
  digital_human: '数字人结果',
  risk_level: '风险等级',
  units_alerts: '生命体征告警',
  action_result: '处置结果',
  action_plan: '处置方案',
  status: '状态',
  detail: '详情',
  state: '运行状态',
  type: '事件类型',
  person_id: '人员编号',
  flashhead_session_id: 'FlashHead 会话编号',
  segment_index: '片段序号',
  chunk_index: '分块序号',
  segment_id: '片段编号',
  task_id: '任务编号',
  poll_url: '轮询地址',
  stream_url: '流地址',
  stream_mode: '流模式',
  video_url: '视频地址',
  message: '消息',
  response: '回复',
  user_text: '用户转写',
  text: '文本',
  emotion: '情绪',
  intent: '意图',
  reminders: '提醒事项',
  reminder_precheck: '提醒预检',
  mcp_result: '联网搜索结果',
  search_preview_text: '搜索摘要',
  node_timings: '节点耗时',
  elapsed_ms: '耗时毫秒',
  node: '节点',
  tts_mode: '语音模式',
  tts_voice_id: '音色编号',
  tts_voice_provider: '音色提供方',
  sample_rate: '采样率',
  output_url: '输出地址',
  current_segment: '当前片段',
  queue_size: '队列长度',
  face_id: '头像编号',
  resource_id: '资源编号',
  image_url: '图片地址',
  uploaded_at: '上传时间',
  content_type: '内容类型',
  size_bytes: '文件大小',
  bound_to_persona: '已绑定到角色',
};

const genericValueLabels: Record<string, string> = {
  low: '低',
  medium: '中',
  high: '高',
  normal: '普通',
  neutral: '平稳',
  success: '成功',
  waiting: '等待中',
  processing: '处理中',
  pending: '等待中',
  queued: '排队中',
  running: '运行中',
  completed: '已完成',
  failed: '失败',
  error: '失败',
  default: '默认',
  preset: '预设',
  ready: '就绪',
  playing: '播放中',
  idle: '待命',
  thinking: '思考中',
  speaking: '播报中',
  interrupted: '已中断',
  alerting: '告警中',
  chat: '对话',
};

function translateString(text: string, key?: string): string {
  const raw = String(text || '');
  const normalized = raw.trim().toLowerCase();
  if (!normalized) return raw;
  if (key === 'provider' || key?.endsWith('_provider')) return providerLabel(raw);
  if (key === 'priority') return reminderPriorityLabel(raw);
  if (key === 'type') return streamEventTypeLabel(raw);
  if (key === 'state') return runtimeStateLabel(raw);
  if (key === 'status') return assetStatusLabel(raw);
  if (key === 'mode') return modeLabel(raw);
  return (
    runtimeStateLabels[normalized] ||
    assetStatusLabels[normalized] ||
    eventTypeLabels[normalized] ||
    modeLabels[normalized] ||
    providerLabels[normalized] ||
    reminderPriorityLabels[normalized] ||
    genericValueLabels[normalized] ||
    raw
  );
}

function localizeDisplayValue(value: unknown, key?: string): unknown {
  if (Array.isArray(value)) return value.map((item) => localizeDisplayValue(item, key));
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([entryKey, entryValue]) => [
        displayKeyLabels[entryKey] || entryKey,
        localizeDisplayValue(entryValue, entryKey),
      ]),
    );
  }
  if (typeof value === 'string') return translateString(value, key);
  return value;
}

export function asDisplay(value: unknown, fallback = '暂无数据'): string {
  if (value == null || value === '') return fallback;
  if (typeof value === 'string') return translateString(value);
  try {
    return JSON.stringify(localizeDisplayValue(value), null, 2);
  } catch {
    return String(value);
  }
}

export function publicUrl(url: unknown): string {
  const clean = String(url || '').trim();
  if (!clean) return '';
  if (/^[a-z][a-z0-9+.-]*:/i.test(clean)) return clean;
  return clean.startsWith('/') ? clean : `/${clean}`;
}

export function isFlashHeadMode(mode: unknown): boolean {
  return ['flashhead_2d', 'soulx_flashhead', 'soulx_flashhead_2d', '2d_clone'].includes(String(mode || '').toLowerCase());
}

export function isRealtimeMode(mode: unknown): boolean {
  return ['musetalk', 'musetalk_v15', 'realtime_2d'].includes(String(mode || '').toLowerCase());
}

export function runtimeStateLabel(state: unknown): string {
  const key = String(state || '').trim().toLowerCase();
  return runtimeStateLabels[key] || String(state || '待命');
}

export function providerLabel(provider: unknown): string {
  const key = String(provider || '').trim().toLowerCase();
  return providerLabels[key] || String(provider || '默认');
}

export function reminderPriorityLabel(priority: unknown): string {
  const key = String(priority || '').trim().toLowerCase();
  return reminderPriorityLabels[key] || String(priority || '普通');
}

export function assetStatusLabel(status: unknown): string {
  const key = String(status || '').trim().toLowerCase();
  return assetStatusLabels[key] || String(status || '未知');
}

export function streamEventTypeLabel(type: unknown): string {
  const key = String(type || '').trim().toLowerCase();
  return eventTypeLabels[key] || String(type || '事件');
}

export function modeLabel(mode: unknown): string {
  const raw = String(mode || '').trim();
  const key = raw.toLowerCase();
  return modeLabels[key] || raw || 'FlashHead 2D';
}

export function digitalHumanEngineLabel(mode: unknown): string {
  if (isFlashHeadMode(mode)) return 'FlashHead 2D';
  if (isRealtimeMode(mode)) return 'MuseTalk 实时流';
  return String(mode || 'FlashHead 2D');
}
