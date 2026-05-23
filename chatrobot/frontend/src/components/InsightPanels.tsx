import type { StatusCardState } from '../types';
import { asDisplay } from '../services/format';

interface Props {
  statuses: Record<string, StatusCardState>;
  memoryHealth: unknown;
}

export function InsightPanels({ statuses, memoryHealth }: Props) {
  return (
    <section className="insight-panel">
      <div className="mini-panel">
        <h3>情绪与风险</h3>
        <p>{statuses.emotion?.badge || '等待中'} · {statuses.health?.badge || '等待中'}</p>
        <pre>{asDisplay(statuses.health?.detail)}</pre>
      </div>
      <div className="mini-panel">
        <h3>记忆与检索</h3>
        <p>{statuses.memory?.badge || '等待中'}</p>
        <pre>{asDisplay(statuses.memory?.detail)}</pre>
      </div>
      <div className="mini-panel">
        <h3>Memory Health</h3>
        <pre>{asDisplay(memoryHealth)}</pre>
      </div>
    </section>
  );
}
