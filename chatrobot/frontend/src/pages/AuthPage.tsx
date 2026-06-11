import { useState, type FormEvent } from 'react';
import { Bot, LogIn } from 'lucide-react';
import { loginPerson, type AuthUser } from '../services/api';

interface Props {
  onAuthenticated: (user: AuthUser) => void;
}

export function AuthPage({ onAuthenticated }: Props) {
  const [personId, setPersonId] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      const result = await loginPerson(personId.trim());
      onAuthenticated(result.user);
    } catch (err) {
      setError(messageForError(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-panel">
        <div className="brand-block auth-brand">
          <div className="brand-icon"><Bot size={22} /></div>
          <div>
            <h1>ChatRobot</h1>
            <p>测试入口</p>
          </div>
        </div>

        <form className="auth-form" onSubmit={submit}>
          <label>
            <span>老人 ID</span>
            <input
              value={personId}
              onChange={(event) => setPersonId(event.target.value)}
              autoComplete="username"
              placeholder="例如 10086:elder_001"
              required
            />
          </label>
          {error ? <p className="auth-error">{error}</p> : null}
          <button className="auth-submit" type="submit" disabled={busy}>
            <LogIn size={17} />
            {busy ? '处理中' : '进入'}
          </button>
        </form>
      </section>
    </main>
  );
}

function messageForError(err: unknown): string {
  const text = err instanceof Error ? err.message : String(err || '');
  const map: Record<string, string> = {
    person_id_required: '请输入老人 ID',
    person_id_invalid: '老人 ID 只能包含字母、数字、冒号、下划线、短横线，长度不超过 128',
    person_id_login_disabled: '当前环境未开启老人 ID 测试登录',
  };
  return map[text] || text || '请求失败';
}
