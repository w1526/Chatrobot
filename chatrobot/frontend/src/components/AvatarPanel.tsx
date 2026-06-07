import { forwardRef, type RefObject } from 'react';
import { Activity, Film, Image as ImageIcon } from 'lucide-react';
import type { DigitalHumanState } from '../types';
import { digitalHumanEngineLabel, modeLabel, publicUrl } from '../services/format';

interface Props {
  state: DigitalHumanState;
  standbyVideoRef?: RefObject<HTMLVideoElement | null>;
}

export const AvatarPanel = forwardRef<HTMLVideoElement, Props>(function AvatarPanel({ state, standbyVideoRef }, ref) {
  const hasLiveVideo = !!state.videoUrl || !!state.webrtcConnected;
  const showDefaultFace = !state.faceUrl && !hasLiveVideo;
  const facePreviewUrl = publicUrl(state.faceUrl);
  const activeSlot = state.activeVideoSlot || 'primary';

  return (
    <section className="avatar-panel">
      <div className="section-head">
        <div>
          <h2>2D 数字人</h2>
          <p>{digitalHumanEngineLabel(state.mode)}</p>
        </div>
        <span className="engine-pill">{modeLabel(state.mode || 'flashhead_2d')}</span>
      </div>
      <div className={`avatar-stage ${hasLiveVideo ? 'has-video' : ''}`}>
        {facePreviewUrl && !state.videoUrl ? <img className="face-preview" src={facePreviewUrl} alt="数字人参考头像" /> : null}
        {showDefaultFace ? (
          <div className="synthetic-face" aria-hidden="true">
            <span className="eye left" />
            <span className="eye right" />
            <span className="mouth" />
          </div>
        ) : null}
        <video
          ref={ref}
          className={`avatar-video ${activeSlot === 'primary' ? 'is-active' : 'is-standby'}`}
          muted
          playsInline
          autoPlay
          controls
          data-avatar-slot="primary"
        />
        <video
          ref={standbyVideoRef}
          className={`avatar-video ${activeSlot === 'standby' ? 'is-active' : 'is-standby'}`}
          muted
          playsInline
          autoPlay
          controls={activeSlot === 'standby'}
          data-avatar-slot="standby"
        />
      </div>
      <div className="avatar-metrics">
        <div><Activity size={15} /> {state.webrtcConnected ? 'WebRTC 实时' : state.status}</div>
        <div><Film size={15} /> 队列 {state.queueSize}</div>
        <div><ImageIcon size={15} /> {state.currentSegment != null ? `第 ${state.currentSegment + 1} 段` : '待命'}</div>
      </div>
      <p className="avatar-detail">{state.detail}</p>
      {state.flashheadSessionId ? <p className="session-note">FlashHead 会话：{state.flashheadSessionId}</p> : null}
    </section>
  );
});
