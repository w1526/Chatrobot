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
  const fallbackGenerationRef = useRef(0);
  const pcmGenerationRef = useRef(0);
  const activeFallbackAudioRef = useRef<HTMLAudioElement | null>(null);
  const activeFallbackPulseRef = useRef<number | null>(null);
  const activeFallbackResolveRef = useRef<(() => void) | null>(null);
  const [status, setStatus] = useState<PlayerStatus>('idle');

  const stopActiveFallback = useCallback(() => {
    if (activeFallbackPulseRef.current !== null) {
      window.clearInterval(activeFallbackPulseRef.current);
      activeFallbackPulseRef.current = null;
    }
    const audio = activeFallbackAudioRef.current;
    if (audio) {
      audio.onended = null;
      audio.onerror = null;
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
      activeFallbackAudioRef.current = null;
    }
    activeFallbackResolveRef.current?.();
    activeFallbackResolveRef.current = null;
  }, []);

  const closePcmPlayer = useCallback(async () => {
    const node = nodeRef.current;
    const context = audioContextRef.current;
    nodeRef.current = null;
    audioContextRef.current = null;
    workletReadyRef.current = null;
    targetRateRef.current = 0;
    if (node) {
      node.port.onmessage = null;
      node.port.postMessage({ type: 'reset' });
      try {
        node.disconnect();
      } catch {
        // Already disconnected.
      }
    }
    if (context && context.state !== 'closed') {
      await context.close().catch(() => undefined);
    }
  }, []);

  const ensurePlayer = useCallback(async (sampleRate: number) => {
    const generation = pcmGenerationRef.current;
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
    if (generation !== pcmGenerationRef.current) return false;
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
    const generation = pcmGenerationRef.current;
    const ok = await ensurePlayer(sampleRate);
    if (generation !== pcmGenerationRef.current) return false;
    if (!ok || !nodeRef.current) return false;
    const buffer = base64ToArrayBuffer(pcmBase64);
    nodeRef.current.port.postMessage({ type: 'pcm', buffer }, [buffer]);
    setStatus('playing');
    return true;
  }, [ensurePlayer]);

  const playFallbackUrl = useCallback((url: string) => {
    if (!url) return fallbackQueueRef.current;
    const generation = fallbackGenerationRef.current;
    fallbackQueueRef.current = fallbackQueueRef.current.then(async () => {
      if (generation !== fallbackGenerationRef.current) return;
      const audio = new Audio(url);
      activeFallbackAudioRef.current = audio;
      setStatus('playing');
      const pulse = window.setInterval(() => onLevel(0.08, true), 140);
      activeFallbackPulseRef.current = pulse;
      const started = await audio.play().then(() => true).catch(() => false);
      if (generation !== fallbackGenerationRef.current) {
        if (activeFallbackPulseRef.current === pulse) activeFallbackPulseRef.current = null;
        if (activeFallbackAudioRef.current === audio) activeFallbackAudioRef.current = null;
        window.clearInterval(pulse);
        onLevel(0, false);
        return;
      }
      if (!started) {
        if (activeFallbackPulseRef.current === pulse) activeFallbackPulseRef.current = null;
        if (activeFallbackAudioRef.current === audio) activeFallbackAudioRef.current = null;
        window.clearInterval(pulse);
        onLevel(0, false);
        setStatus('idle');
        return;
      }
      await new Promise<void>((resolve) => {
        activeFallbackResolveRef.current = resolve;
        audio.onended = () => resolve();
        audio.onerror = () => resolve();
      });
      if (activeFallbackPulseRef.current === pulse) activeFallbackPulseRef.current = null;
      if (activeFallbackAudioRef.current === audio) activeFallbackAudioRef.current = null;
      if (activeFallbackResolveRef.current) activeFallbackResolveRef.current = null;
      window.clearInterval(pulse);
      onLevel(0, false);
      if (generation === fallbackGenerationRef.current) setStatus('idle');
    });
    return fallbackQueueRef.current;
  }, [onLevel]);

  const reset = useCallback(async () => {
    fallbackGenerationRef.current += 1;
    pcmGenerationRef.current += 1;
    stopActiveFallback();
    await closePcmPlayer();
    fallbackQueueRef.current = Promise.resolve();
    onLevel(0, false);
    setStatus('idle');
  }, [closePcmPlayer, onLevel, stopActiveFallback]);

  return { status, ensurePlayer, pushPcm, playFallbackUrl, reset };
}
