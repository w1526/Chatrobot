import { Mic, Square } from 'lucide-react';

interface Props {
  recording: boolean;
  partialTranscript: string;
  onToggle: () => void;
}

export function VoiceRecorder({ recording, partialTranscript, onToggle }: Props) {
  return (
    <section className="tool-panel">
      <div className="section-head compact">
        <h2>语音输入</h2>
        <span className={`small-pill ${recording ? 'live' : ''}`}>{recording ? '录音中' : '待命'}</span>
      </div>
      <button className={`record-button ${recording ? 'recording' : ''}`} type="button" onClick={onToggle}>
        {recording ? <Square size={18} /> : <Mic size={18} />}
        {recording ? '停止 VAD 录音' : '开始 VAD 录音'}
      </button>
      <div className="partial-box">
        <span>ASR partial</span>
        <p>{partialTranscript || '等待语音片段...'}</p>
      </div>
    </section>
  );
}
