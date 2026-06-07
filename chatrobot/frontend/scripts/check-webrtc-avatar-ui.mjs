import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const hookPath = resolve('src/hooks/useAvatarQueue.ts');
const source = readFileSync(hookPath, 'utf8');

const requiredSnippets = [
  'RTCPeerConnection',
  '.ontrack',
  '.srcObject',
  'offer_url',
  'createOffer',
  'setRemoteDescription',
  'closeWebrtc',
];

const missing = requiredSnippets.filter((snippet) => !source.includes(snippet));

if (missing.length) {
  throw new Error(`Missing WebRTC avatar UI snippets: ${missing.join(', ')}`);
}

console.log('[webrtc-avatar-ui] static checks passed');

