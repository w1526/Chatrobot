import type { StatusCardState } from '../types';
import { asDisplay } from '../services/format';

interface Props {
  statuses: StatusCardState[];
}

export function SystemStatusPanel({ statuses }: Props) {
  return (
    <section className="status-panel">
      <div className="section-head">
        <div>
          <h2>系统状态</h2>
          <p>ASR · LLM · Memory · TTS · Avatar · MCP</p>
        </div>
      </div>
      <div className="status-grid">
        {statuses.map((item) => (
          <article key={item.key} className={`status-card ${item.status}`}>
            <div className="status-card-head">
              <span>{item.title}</span>
              <strong>{item.badge}</strong>
            </div>
            <pre>{asDisplay(item.detail)}</pre>
          </article>
        ))}
      </div>
    </section>
  );
}
