import type { ReminderItem, StatusCardState } from '../types';
import { asDisplay, reminderPriorityLabel } from '../services/format';

interface Props {
  statuses: Record<string, StatusCardState>;
  memoryHealth: unknown;
  reminders: ReminderItem[];
}

function reminderTime(value?: string): string {
  if (!value) return '时间待定';
  const rawMatch = value.match(/(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
  if (rawMatch) return `${Number(rawMatch[2])}月${Number(rawMatch[3])}日 ${rawMatch[4]}:${rawMatch[5]}`;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat('zh-CN', {
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(date);
}

export function InsightPanels({ statuses, memoryHealth, reminders }: Props) {
  return (
    <section className="insight-panel">
      <div className="mini-panel reminder-panel">
        <h3>当前备忘录</h3>
        {reminders.length ? (
          <div className="reminder-list">
            {reminders.slice(0, 6).map((item) => (
              <div className="reminder-item" key={item.id || `${item.content}-${item.remind_at}`}>
                <div>
                  <strong>{item.content || '未命名提醒'}</strong>
                  <span>{reminderTime(item.remind_at)}</span>
                </div>
                <em className={`reminder-priority ${item.priority || 'normal'}`}>{reminderPriorityLabel(item.priority || 'normal')}</em>
              </div>
            ))}
          </div>
        ) : (
          <p className="empty-reminders">暂无待提醒事项</p>
        )}
      </div>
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
        <h3>记忆库健康状态</h3>
        <pre>{asDisplay(memoryHealth)}</pre>
      </div>
    </section>
  );
}
