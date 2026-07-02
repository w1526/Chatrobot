import { ImagePlus, RotateCcw } from 'lucide-react';
import { useRef, useState } from 'react';

interface Props {
  onUpload: (file: File) => Promise<void>;
  onReset: () => Promise<void>;
}

export function FaceControls({ onUpload, onReset }: Props) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [busy, setBusy] = useState(false);

  return (
    <section className="tool-panel">
      <div className="section-head compact">
        <h2>头像源</h2>
        <span className="small-pill">FlashHead</span>
      </div>
      <input
        ref={inputRef}
        hidden
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={(event) => {
          const file = event.target.files?.[0];
          if (!file) return;
          setBusy(true);
          onUpload(file).finally(() => setBusy(false));
          event.currentTarget.value = '';
        }}
      />
      <div className="button-row">
        <button className="icon-text-button" type="button" disabled={busy} onClick={() => inputRef.current?.click()}>
          <ImagePlus size={16} /> 上传照片
        </button>
        <button className="icon-text-button" type="button" disabled={busy} onClick={() => {
          setBusy(true);
          onReset().finally(() => setBusy(false));
        }}>
          <RotateCcw size={16} /> 默认头像
        </button>
      </div>
    </section>
  );
}
