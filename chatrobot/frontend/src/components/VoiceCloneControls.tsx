import { AudioLines, Mic, RotateCcw, Square, Upload, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

export const VOICE_CLONE_REFERENCE_TEXT =
  '今天天气很好，我正在和智能助手进行一次语音克隆测试。请保持自然语速，清楚地读完这段文字，让系统学习我的音色、语调、停顿和说话节奏。读完后请停止录音，谢谢。';

interface Props {
  voiceStatus: string;
  voiceCloneEnabled: boolean;
  onUpload: (file: Blob, filename: string, refText: string) => Promise<void>;
  onReset: () => Promise<void>;
}

function supportedVoiceCloneMimeType(): string {
  const choices = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
  if (!window.MediaRecorder || !MediaRecorder.isTypeSupported) return '';
  return choices.find((type) => MediaRecorder.isTypeSupported(type)) || '';
}

export function VoiceCloneControls({ voiceStatus, voiceCloneEnabled, onUpload, onReset }: Props) {
  const [open, setOpen] = useState(false);
  const [recording, setRecording] = useState(false);
  const [referenceBlob, setReferenceBlob] = useState<Blob | null>(null);
  const [referenceFilename, setReferenceFilename] = useState('');
  const [previewUrl, setPreviewUrl] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const fileRef = useRef<HTMLInputElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const stopTimerRef = useRef<number | null>(null);

  const setReferenceAudio = (blob: Blob, filename: string) => {
    setReferenceBlob(blob);
    setReferenceFilename(filename);
    setPreviewUrl((previous) => {
      if (previous) URL.revokeObjectURL(previous);
      return URL.createObjectURL(blob);
    });
  };

  const clearStopTimer = () => {
    if (stopTimerRef.current) window.clearTimeout(stopTimerRef.current);
    stopTimerRef.current = null;
  };

  const cleanupStream = () => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  };

  const stopCapture = () => {
    clearStopTimer();
    const recorder = recorderRef.current;
    if (recorder && recorder.state !== 'inactive') {
      recorder.stop();
      return;
    }
    cleanupStream();
    setRecording(false);
  };

  const startCapture = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('当前浏览器不支持录音，请选择本地音频文件。');
      return;
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 },
    });
    const options = supportedVoiceCloneMimeType() ? { mimeType: supportedVoiceCloneMimeType() } : undefined;
    const recorder = new MediaRecorder(stream, options);
    chunksRef.current = [];
    streamRef.current = stream;
    recorderRef.current = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunksRef.current.push(event.data);
    };
    recorder.onstop = () => {
      const type = recorder.mimeType || supportedVoiceCloneMimeType() || 'audio/webm';
      const blob = new Blob(chunksRef.current, { type });
      chunksRef.current = [];
      recorderRef.current = null;
      cleanupStream();
      setRecording(false);
      if (blob.size > 0) setReferenceAudio(blob, type.includes('mp4') ? 'voice-clone-reference.mp4' : 'voice-clone-reference.webm');
    };
    recorder.start(250);
    setRecording(true);
    stopTimerRef.current = window.setTimeout(stopCapture, 22000);
  };

  const uploadReference = async () => {
    if (!referenceBlob) {
      setError('请先录制或选择音频文件。');
      return;
    }
    try {
      setBusy(true);
      setError('');
      await onUpload(referenceBlob, referenceFilename || 'voice-clone-reference.webm', VOICE_CLONE_REFERENCE_TEXT);
      setOpen(false);
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : String(uploadError));
    } finally {
      setBusy(false);
    }
  };

  const resetReference = async () => {
    try {
      setBusy(true);
      setError('');
      await onReset();
    } catch (resetError) {
      setError(resetError instanceof Error ? resetError.message : String(resetError));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => () => {
    clearStopTimer();
    cleanupStream();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  return (
    <section className="tool-panel voice-clone-panel">
      <div className="section-head compact">
        <h2>语音克隆</h2>
        <span className={`small-pill ${voiceCloneEnabled ? 'live' : ''}`}>{voiceStatus}</span>
      </div>
      <div className="button-row">
        <button className="icon-text-button" type="button" onClick={() => setOpen(true)}>
          <AudioLines size={16} /> 语音克隆
        </button>
        <button className="icon-text-button" type="button" disabled={busy || !voiceCloneEnabled} onClick={resetReference}>
          <RotateCcw size={16} /> 恢复默认音色
        </button>
      </div>

      {open ? (
        <div className="modal-backdrop" role="presentation" onMouseDown={(event) => {
          if (event.target === event.currentTarget && !recording) setOpen(false);
        }}>
          <section className="voice-clone-dialog" role="dialog" aria-modal="true" aria-labelledby="voice-clone-title">
            <header className="modal-head">
              <div>
                <h2 id="voice-clone-title">语音克隆</h2>
                <span>{voiceStatus}</span>
              </div>
              <button className="icon-button" type="button" onClick={() => {
                if (recording) stopCapture();
                setOpen(false);
              }} title="关闭">
                <X size={17} />
              </button>
            </header>

            <div className="reference-script">
              <span>朗读克隆文本</span>
              <p>{VOICE_CLONE_REFERENCE_TEXT}</p>
            </div>

            <input
              ref={fileRef}
              type="file"
              hidden
              accept=".wav,.mp3,.m4a,.flac,.webm,.ogg,audio/*"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) {
                  setError('');
                  setReferenceAudio(file, file.name);
                }
                event.currentTarget.value = '';
              }}
            />

            <div className="voice-clone-actions">
              <button className={`icon-text-button ${recording ? 'danger-action' : ''}`} type="button" disabled={busy} onClick={() => {
                if (recording) stopCapture();
                else void startCapture().catch((recordError) => {
                  cleanupStream();
                  setRecording(false);
                  setError(recordError instanceof Error ? recordError.message : String(recordError));
                });
              }}>
                {recording ? <Square size={16} /> : <Mic size={16} />}
                {recording ? '停止录音' : '开始录音'}
              </button>
              <button className="icon-text-button" type="button" disabled={busy || recording} onClick={() => fileRef.current?.click()}>
                <Upload size={16} /> 选择音频文件
              </button>
            </div>

            {previewUrl ? (
              <div className="voice-reference-preview">
                <audio controls src={previewUrl} />
                <span>{referenceFilename || 'voice-clone-reference.webm'}</span>
              </div>
            ) : null}
            {error ? <div className="voice-clone-error">{error}</div> : null}

            <footer className="modal-actions">
              <button className="icon-text-button" type="button" disabled={busy || recording} onClick={() => setOpen(false)}>
                取消
              </button>
              <button className="send-button" type="button" disabled={busy || recording || !referenceBlob} onClick={uploadReference}>
                <Upload size={16} /> 上传参考音频
              </button>
            </footer>
          </section>
        </div>
      ) : null}
    </section>
  );
}
