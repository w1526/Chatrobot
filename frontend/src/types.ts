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

export interface Persona {
  id: string;
  role_id: string;
  persona_id: string;
  user_id: string;
  name: string;
  relation_type: string;
  display_name: string;
  self_call: string;
  user_call: string;
  prompt_style: string;
  voice_id: string;
  voice_name: string;
  voice_provider: string;
  voice_config: Record<string, unknown>;
  avatar_id: string;
  avatar_name: string;
  avatar_provider: string;
  avatar_config: Record<string, unknown>;
  avatar_preview_url: string;
  is_default: boolean;
  is_active: boolean;
  created_at: string;
  updated_at: string;
  is_builtin?: boolean;
  persona_source?: string;
}

export interface PersonaVoiceAsset {
  id: string;
  voice_id: string;
  user_id: string;
  persona_id: string;
  voice_name: string;
  voice_provider: string;
  source_audio_path: string;
  generated_voice_path: string;
  voice_config: Record<string, unknown>;
  status: string;
  error_message: string;
  consent_confirmed: boolean;
  created_at: string;
  updated_at: string;
  bound_to_persona: boolean;
}

export interface PersonaAvatarAsset {
  id: string;
  avatar_id: string;
  user_id: string;
  persona_id: string;
  avatar_name: string;
  avatar_provider: string;
  source_image_path: string;
  generated_avatar_path: string;
  avatar_config: Record<string, unknown>;
  avatar_preview_url: string;
  status: string;
  error_message: string;
  consent_confirmed: boolean;
  created_at: string;
  updated_at: string;
  bound_to_persona: boolean;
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
  buffer_text?: string;
  expires_in_ms?: number;
  utterance_aggregation?: Record<string, unknown>;
  pcm_b64?: string;
  sample_rate?: number;
  audio_url?: string;
  tts_audio_url?: string;
  tts_audio_urls?: string[];
  tts_segments?: string[];
  tts_mode?: string;
  tts_voice_id?: string;
  tts_voice_provider?: string;
  tts_persona_voice?: Record<string, unknown>;
  voice_id?: string;
  voice_provider?: string;
  voice_fallback?: boolean;
  voice_fallback_reason?: string;
  persona?: Persona;
  persona_source?: string;
  segment_id?: number;
  chunk_index?: number;
  segment_index?: number;
  segment_mode?: boolean;
  segment_mode_active?: boolean;
  final_video_url?: string;
  merged?: boolean;
  turn_id?: number;
  client_turn_id?: number;
  stream_id?: string;
  input_stream_id?: string;
  person_id?: string;
  flashhead_session_id?: string;
  mode?: string;
  stream_url?: string;
  stream_mode?: string;
  fallback_stream_mode?: string;
  ice_servers?: RTCIceServer[];
  ice_transport_policy?: RTCIceTransportPolicy;
  suppress_local_tts?: boolean;
  webrtc_primary?: boolean;
  frame_stream_primary?: boolean;
  frame_index?: number;
  fps?: number;
  mime?: string;
  data?: string;
  task_id?: string;
  poll_url?: string;
  video_url?: string;
  digital_human_video_url?: string;
  digital_human?: Record<string, unknown>;
  digital_human_avatar_id?: string;
  digital_human_avatar_provider?: string;
  digital_human_persona_avatar?: Record<string, unknown>;
  avatar_id?: string;
  avatar_provider?: string;
  avatar_id_requested?: string;
  avatar_provider_requested?: string;
  avatar_fallback?: boolean;
  avatar_fallback_reason?: string;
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
  webrtcConnected?: boolean;
  webrtcPending?: boolean;
  frameStreamActive?: boolean;
  segmentMode: boolean;
  expectedIndex: number;
  playing: boolean;
  queueSize: number;
  currentSegment?: number;
  flashheadSessionId?: string;
  preloadingSegment?: number;
  finalVideoUrl?: string;
  activeVideoSlot?: 'primary' | 'standby';
  avTargetFrameIndex?: number;
  avRenderedFrameIndex?: number;
  avDroppedFrames?: number;
  avPlayedSamples?: number;
}
