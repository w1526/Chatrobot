import type { RefObject } from 'react';
import { Bot, BrainCircuit, Database, LogOut, Square, Send, UserRound, Wifi, WifiOff } from 'lucide-react';
import { useState } from 'react';
import { useChatRobot } from '../hooks/useChatRobot';
import { ChatWindow } from '../components/ChatWindow';
import { Composer } from '../components/Composer';
import { AvatarPanel } from '../components/AvatarPanel';
import { SystemStatusPanel } from '../components/SystemStatusPanel';
import { DebugLogPanel } from '../components/DebugLogPanel';
import { VoiceRecorder } from '../components/VoiceRecorder';
import { FaceControls } from '../components/FaceControls';
import { InsightPanels } from '../components/InsightPanels';

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  currentUser?: { id: string; username: string; display_name?: string } | null;
  onLogout?: () => void;
}

export function ChatPage({ videoRef, currentUser, onLogout }: Props) {
  const robot = useChatRobot(videoRef, currentUser?.id);
  const [logOpen, setLogOpen] = useState(false);

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-icon"><Bot size={22} /></div>
          <div>
            <h1>ChatRobot 多模态交互控制台</h1>
            <p>LangGraph 决策链 · 流式 TTS · FlashHead 会话式数字人</p>
          </div>
        </div>
        <div className="session-strip">
          <span className={`connection-pill ${robot.runtimeState === 'error' ? 'danger' : 'ok'}`}>
            {robot.runtimeState === 'error' ? <WifiOff size={15} /> : <Wifi size={15} />}
            {robot.runtimeState}
          </span>
          <span className="session-id">session: {robot.sessionId}</span>
          {currentUser ? (
            <span className="session-id user-chip">
              <UserRound size={14} />
              {currentUser.display_name || currentUser.username}
            </span>
          ) : null}
          <a className="icon-button" href="/memory.html" target="_blank" rel="noreferrer" title="打开记忆库">
            <Database size={16} />
          </a>
          <button className="icon-button" type="button" onClick={robot.interrupt} disabled={!robot.canInterrupt} title="中断当前回复">
            <Square size={16} />
          </button>
          {onLogout ? (
            <button className="icon-button" type="button" onClick={onLogout} title="退出登录">
              <LogOut size={16} />
            </button>
          ) : null}
        </div>
      </header>

      <section className="workspace-grid">
        <aside className="left-rail">
          <AvatarPanel ref={videoRef} state={robot.avatarState} />
          <FaceControls onUpload={robot.uploadDigitalHumanFace} onReset={robot.resetDigitalHumanFace} />
          <VoiceRecorder recording={robot.recording} partialTranscript={robot.partialTranscript} onToggle={robot.toggleRecording} />
        </aside>

        <section className="conversation-column">
          <div className="mode-banner">
            <BrainCircuit size={18} />
            <span>当前数字人主链路：FlashHead session/start → push_audio_chunk → video chunk 队列播放</span>
          </div>
          <ChatWindow messages={robot.messages} />
          <Composer busy={robot.busy} onSend={robot.sendText} onAudio={robot.sendAudioBlob} />
        </section>

        <aside className="right-rail">
          <SystemStatusPanel statuses={robot.statusList} />
          <InsightPanels statuses={robot.statuses} memoryHealth={robot.memoryHealth} reminders={robot.reminders} />
          <button className="debug-toggle" type="button" onClick={() => setLogOpen((value) => !value)}>
            {logOpen ? <Square size={15} /> : <Send size={15} />}
            {logOpen ? '收起调试日志' : '展开调试日志'}
          </button>
          {logOpen ? <DebugLogPanel events={robot.debugLog} /> : null}
        </aside>
      </section>
    </main>
  );
}
