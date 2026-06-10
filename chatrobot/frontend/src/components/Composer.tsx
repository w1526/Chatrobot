import { Mic, Send, Upload } from 'lucide-react';
import { useRef, useState } from 'react';

interface Props {
  busy: boolean;
  onSend: (text: string) => void;
  onAudio: (blob: Blob) => void;
}

export function Composer({ busy, onSend, onAudio }: Props) {
  const [text, setText] = useState('');
  const fileRef = useRef<HTMLInputElement | null>(null);

  const submit = () => {
    const clean = text.trim();
    if (busy || !clean) return;
    onSend(clean);
    setText('');
  };

  return (
    <footer className="composer">
      <textarea
        value={text}
        disabled={busy}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            submit();
          }
        }}
        placeholder={busy ? "正在处理上一轮回复..." : "输入问题，按回车发送"}
      />
      <div className="composer-actions">
        <input
          ref={fileRef}
          type="file"
          accept="audio/*"
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onAudio(file);
            event.currentTarget.value = '';
          }}
        />
        <button className="icon-button" type="button" onClick={() => fileRef.current?.click()} title="上传音频">
          <Upload size={18} />
        </button>
        <button className="icon-button" type="button" title="语音录制入口在左侧面板">
          <Mic size={18} />
        </button>
        <button className="send-button" type="button" disabled={busy || !text.trim()} onClick={submit}>
          <Send size={18} /> 发送
        </button>
      </div>
    </footer>
  );
}
