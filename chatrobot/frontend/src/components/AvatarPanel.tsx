import { forwardRef } from 'react';
import { Activity, Film, Image as ImageIcon } from 'lucide-react';
import type { DigitalHumanState } from '../types';
import { digitalHumanEngineLabel, modeLabel, publicUrl } from '../services/format';

interface Props {
  state: DigitalHumanState;
}

export const AvatarPanel = forwardRef<HTMLVideoElement, Props>(function AvatarPanel({ state }, ref) {
  const showDefaultFace = !state.faceUrl && !state.videoUrl;
  const facePreviewUrl = publicUrl(state.faceUrl);

  return (
    <section className="avatar-panel">
      <div className="section-head">
        <div>
          <h2>2D 数字人</h2>
          <p>{digitalHumanEngineLabel(state.mode)}</p>
        </div>
        <span className="engine-pill">{modeLabel(state.mode || 'flashhead_2d')}</span>
      </div>
      <div className={`avatar-stage ${state.videoUrl ? 'has-video' : ''}`}>
        {facePreviewUrl && !state.videoUrl ? <img className="face-preview" src={facePreviewUrl} alt="数字人参考头像" /> : null}
        {showDefaultFace ? (
          <div className="synthetic-face" aria-hidden="true">
            <span className="eye left" />
            <span className="eye right" />
            <span className="mouth" />
          </div>
        ) : null}
        <video ref={ref} className="avatar-video" muted playsInline autoPlay controls />
      </div>
      <div className="avatar-metrics">
        <div><Activity size={15} /> {state.status}</div>
        <div><Film size={15} /> 队列 {state.queueSize}</div>
        <div><ImageIcon size={15} /> {state.currentSegment != null ? `第 ${state.currentSegment + 1} 段` : '待命'}</div>
      </div>
      <p className="avatar-detail">{state.detail}</p>
      {state.flashheadSessionId ? <p className="session-note">FlashHead 会话：{state.flashheadSessionId}</p> : null}
    </section>
  );
});
