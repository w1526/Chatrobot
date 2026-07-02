import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const files = [
  resolve('src/hooks/useAvatarQueue.ts'),
  resolve('src/components/AvatarPanel.tsx'),
  resolve('src/types.ts'),
];

const source = files.map((path) => readFileSync(path, 'utf8')).join('\n');

const requiredSnippets = [
  'canvasRef',
  'drawAvatarFrame',
  "data.type === 'frame'",
  'createImageBitmap',
  'frameStreamActive',
  'frame_stream_primary',
  'flashhead_frames',
  'RTCPeerConnection',
  'webrtc_offer',
  'webrtcConnected',
  'suppress_local_tts',
  'srcObject',
];

const forbiddenSnippets = [
  'postAvatarOffer',
  'offer_url',
  'speak_url',
];

const missing = requiredSnippets.filter((snippet) => !source.includes(snippet));
if (missing.length) {
  throw new Error(`Missing FlashHead frame avatar UI snippets: ${missing.join(', ')}`);
}

const forbidden = forbiddenSnippets.filter((snippet) => source.includes(snippet));
if (forbidden.length) {
  throw new Error(`Unexpected WebRTC avatar UI snippets remain: ${forbidden.join(', ')}`);
}

console.log('[flashhead-frame-avatar-ui] static checks passed');
