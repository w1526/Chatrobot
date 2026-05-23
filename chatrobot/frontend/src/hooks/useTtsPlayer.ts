import { useCallback, useRef, useState } from 'react';

type PlayerStatus = 'idle' | 'ready' | 'playing' | 'error';

function base64ToArrayBuffer(base64: string): ArrayBuffer {
  const binary = window.atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

export function useTtsPlayer(onLevel: (rms: number, playing: boolean) => void) {
  const audioContextRef = useRef<AudioContext | null>(null);
  const nodeRef = useRef<AudioWorkletNode | null>(null);
  const workletReadyRef = useRef<Promise<void> | null>(null);
  const targetRateRef = useRef(0);
  const fallbackQueueRef = useRef(Promise.resolve());
  const [status, setStatus] = useState<PlayerStatus>('idle');

  const ensurePlayer = useCallback(async (sampleRate: number) => {
    const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextCtor) {
      setStatus('error');
      return false;
    }
    if (!audioContextRef.current || audioContextRef.current.state === 'closed' || targetRateRef.current !== sampleRate) {
      if (audioContextRef.current) await audioContextRef.current.close().catch(() => undefined);
      audioContextRef.current = new AudioContextCtor({ sampleRate });
      targetRateRef.current = sampleRate;
      nodeRef.current = null;
      workletReadyRef.current = null;
    }
    if (!workletReadyRef.current) {
      workletReadyRef.current = audioContextRef.current.audioWorklet.addModule('/audio-worklet/pcm-player-processor.js');
    }
    await workletReadyRef.current;
    if (!nodeRef.current) {
      nodeRef.current = new AudioWorkletNode(audioContextRef.current, 'pcm-player-processor', {
        outputChannelCount: [1],
      });
      nodeRef.current.port.onmessage = (event) => {
        const data = event.data || {};
        if (data.type === 'level') onLevel(Number(data.rms) || 0, !!data.playing);
        if (data.type === 'ended') onLevel(0, false);
      };
      nodeRef.current.connect(audioContextRef.current.destination);
    }
    if (audioContextRef.current.state === 'suspended') await audioContextRef.current.resume();
    setStatus('ready');
    return true;
  }, [onLevel]);

  const pushPcm = useCallback(async (pcmBase64: string, sampleRate = 24000) => {
    const ok = await ensurePlayer(sampleRate);
    if (!ok || !nodeRef.current) return false;
    const buffer = base64ToArrayBuffer(pcmBase64);
    nodeRef.current.port.postMessage({ type: 'pcm', buffer }, [buffer]);
    setStatus('playing');
    return true;
  }, [ensurePlayer]);

  const playFallbackUrl = useCallback((url: string) => {
    if (!url) return fallbackQueueRef.current;
    fallbackQueueRef.current = fallbackQueueRef.current.then(async () => {
      const audio = new Audio(url);
      setStatus('playing');
      const pulse = window.setInterval(() => onLevel(0.08, true), 140);
      await audio.play().catch(() => undefined);
      await new Promise<void>((resolve) => {
        audio.onended = () => resolve();
        audio.onerror = () => resolve();
      });
      window.clearInterval(pulse);
      onLevel(0, false);
      setStatus('idle');
    });
    return fallbackQueueRef.current;
  }, [onLevel]);

  const reset = useCallback(async () => {
    if (nodeRef.current) nodeRef.current.port.postMessage({ type: 'reset' });
    fallbackQueueRef.current = Promise.resolve();
    onLevel(0, false);
    setStatus('idle');
  }, [onLevel]);

  return { status, ensurePlayer, pushPcm, playFallbackUrl, reset };
}
