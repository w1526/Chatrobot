import { useRef } from 'react';
import { ChatPage } from './pages/ChatPage';

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  return <ChatPage videoRef={videoRef} />;
}
