export type Role = 'user' | 'assistant' | 'system';

export type StatusKind = 'waiting' | 'processing' | 'success' | 'error';

export interface ChatMessage {
  id: string;
  role: Role;
  text: string;
  streaming?: boolean;
  error?: boolean;
  audioUrls?: string[];
  createdAt: number;
}

export interface StatusCardState {
  key: string;
  title: string;
  status: StatusKind;
  badge: string;
  detail: unknown;
}

export interface ReminderItem {
  id?: string;
  content?: string;
  remind_at?: string;
  priority?: string;
  status?: string;
  confirm_required?: boolean;
  [key: string]: unknown;
}

export interface StreamEvent {
  type?: string;
  state?: string;
  phase?: string;
  detail?: string;
  message?: string;
  error?: string;
  error_message?: string;
  text?: string;
  response?: string;
  user_text?: string;
  pcm_b64?: string;
  sample_rate?: number;
  audio_url?: string;
  tts_audio_url?: string;
  tts_audio_urls?: string[];
  tts_segments?: string[];
  tts_mode?: string;
  segment_id?: number;
  chunk_index?: number;
  segment_index?: number;
  segment_mode?: boolean;
  segment_mode_active?: boolean;
  turn_id?: number;
  session_id?: string;
  flashhead_session_id?: string;
  mode?: string;
  stream_url?: string;
  stream_mode?: string;
  task_id?: string;
  poll_url?: string;
  video_url?: string;
  digital_human_video_url?: string;
  digital_human?: Record<string, unknown>;
  emotion?: string;
  intent?: string;
  slots?: Record<string, unknown>;
  memory_context?: unknown[];
  memory_retrieved?: Record<string, unknown>;
  memory_written?: boolean;
  memory_cleanup?: Record<string, unknown>;
  mcp_result?: Record<string, unknown>;
  reminders?: ReminderItem[];
  reminder_precheck?: Record<string, unknown>;
  need_external_search?: boolean;
  mcp_search_query?: string;
  search_preview_text?: string;
  risk_level?: string;
  units_alerts?: unknown[];
  action_result?: unknown;
  action_plan?: unknown;
  node_timings?: Array<{ node?: string; elapsed_ms?: number }>;
  [key: string]: unknown;
}

export interface AvatarSegment {
  segment_index: number;
  turn_id?: number;
  video_url: string;
  mode?: string;
  message?: string;
  [key: string]: unknown;
}

export interface DigitalHumanState {
  mode: string;
  status: string;
  detail: string;
  faceUrl: string;
  videoUrl: string;
  streamConnected: boolean;
  segmentMode: boolean;
  expectedIndex: number;
  playing: boolean;
  queueSize: number;
  currentSegment?: number;
  flashheadSessionId?: string;
}
