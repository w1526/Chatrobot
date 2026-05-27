import { useState, type FormEvent } from 'react';
import { Bot, LogIn, UserPlus } from 'lucide-react';
import { loginUser, registerUser, type AuthUser } from '../services/api';

interface Props {
  onAuthenticated: (user: AuthUser) => void;
}

type Mode = 'login' | 'register';

export function AuthPage({ onAuthenticated }: Props) {
  const [mode, setMode] = useState<Mode>('login');
  const [username, setUsername] = useState('');
  const [displayName, setDisplayName] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    setBusy(true);
    try {
      const result = mode === 'register'
        ? await registerUser(username.trim(), password, displayName.trim())
        : await loginUser(username.trim(), password);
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
            <p>账号入口</p>
          </div>
        </div>

        <div className="auth-tabs">
          <button className={mode === 'login' ? 'active' : ''} type="button" onClick={() => setMode('login')}>
            <LogIn size={16} />
            登录
          </button>
          <button className={mode === 'register' ? 'active' : ''} type="button" onClick={() => setMode('register')}>
            <UserPlus size={16} />
            注册
          </button>
        </div>

        <form className="auth-form" onSubmit={submit}>
          <label>
            <span>用户名</span>
            <input value={username} onChange={(event) => setUsername(event.target.value)} autoComplete="username" required />
          </label>
          {mode === 'register' ? (
            <label>
              <span>显示名称</span>
              <input value={displayName} onChange={(event) => setDisplayName(event.target.value)} autoComplete="name" />
            </label>
          ) : null}
          <label>
            <span>密码</span>
            <input
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              type="password"
              autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
              minLength={6}
              required
            />
          </label>
          {error ? <p className="auth-error">{error}</p> : null}
          <button className="auth-submit" type="submit" disabled={busy}>
            {mode === 'register' ? <UserPlus size={17} /> : <LogIn size={17} />}
            {busy ? '处理中' : mode === 'register' ? '创建账号' : '进入'}
          </button>
        </form>
      </section>
    </main>
  );
}

function messageForError(err: unknown): string {
  const text = err instanceof Error ? err.message : String(err || '');
  const map: Record<string, string> = {
    username_required: '请输入用户名',
    username_too_long: '用户名过长',
    username_already_exists: '用户名已存在',
    invalid_credentials: '用户名或密码不正确',
    'password_too_short: minimum length is 6': '密码至少 6 位',
  };
  return map[text] || text || '请求失败';
}
