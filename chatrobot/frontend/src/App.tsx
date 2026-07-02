import { useEffect, useRef, useState } from 'react';
import { ChatPage } from './pages/ChatPage';
import { AuthPage } from './pages/AuthPage';
import { getAuthConfig, getCurrentUser, logoutUser, type AuthUser } from './services/api';

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [booting, setBooting] = useState(true);
  const [user, setUser] = useState<AuthUser | null>(null);

  useEffect(() => {
    let alive = true;
    async function boot() {
      try {
        await getAuthConfig();
        if (!alive) return;
        setUser(await getCurrentUser());
      } catch {
        if (alive) setUser(null);
      } finally {
        if (alive) setBooting(false);
      }
    }
    void boot();
    return () => {
      alive = false;
    };
  }, []);

  async function handleLogout() {
    await logoutUser();
    setUser(null);
  }

  if (booting) return <main className="auth-shell"><section className="auth-panel">加载中</section></main>;
  if (!user) return <AuthPage onAuthenticated={setUser} />;
  return <ChatPage videoRef={videoRef} canvasRef={canvasRef} currentUser={user} onLogout={handleLogout} />;
}
