import type { StreamEvent } from '../types';
import { asDisplay } from '../services/format';

interface Props {
  events: StreamEvent[];
}

export function DebugLogPanel({ events }: Props) {
  return (
    <section className="debug-panel">
      <h2>调试事件流</h2>
      <div className="debug-list">
        {events.length === 0 ? <p>暂无事件</p> : events.slice().reverse().map((event, index) => (
          <details key={`${event.type || 'event'}_${index}`}>
            <summary>{event.type || event.state || 'event'}</summary>
            <pre>{asDisplay(event)}</pre>
          </details>
        ))}
      </div>
    </section>
  );
}
