import type { RefObject } from 'react';
import { Bot, BrainCircuit, Database, LogOut, Square, Send, UserPlus, UserRound, Wifi, WifiOff } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { useChatRobot } from '../hooks/useChatRobot';
import { ChatWindow } from '../components/ChatWindow';
import { Composer } from '../components/Composer';
import { AvatarPanel } from '../components/AvatarPanel';
import { SystemStatusPanel } from '../components/SystemStatusPanel';
import { DebugLogPanel } from '../components/DebugLogPanel';
import { VoiceRecorder } from '../components/VoiceRecorder';
import { InsightPanels } from '../components/InsightPanels';
import { assetStatusLabel, providerLabel, runtimeStateLabel } from '../services/format';

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  currentUser?: { id: string; username: string; display_name?: string } | null;
  onLogout?: () => void;
}

export function ChatPage({ videoRef, canvasRef, currentUser, onLogout }: Props) {
  const standbyVideoRef = useRef<HTMLVideoElement | null>(null);
  const robot = useChatRobot(videoRef, currentUser?.id, standbyVideoRef, canvasRef);
  const [logOpen, setLogOpen] = useState(false);
  const [personaCreateOpen, setPersonaCreateOpen] = useState(false);
  const [personaAvatarExpanded, setPersonaAvatarExpanded] = useState(true);
  const [personaAssetsExpanded, setPersonaAssetsExpanded] = useState(true);
  const voiceUploadRef = useRef<HTMLInputElement | null>(null);
  const avatarUploadRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!robot.selectedPersona || robot.selectedPersona.is_builtin) {
      setPersonaAvatarExpanded(true);
      setPersonaAssetsExpanded(true);
      return;
    }
    if (robot.selectedPersona.avatar_id || robot.selectedPersona.avatar_preview_url) {
      setPersonaAvatarExpanded(false);
      setPersonaAssetsExpanded(false);
      return;
    }
    setPersonaAvatarExpanded(true);
    setPersonaAssetsExpanded(true);
  }, [robot.selectedPersona?.avatar_id, robot.selectedPersona?.avatar_preview_url, robot.selectedPersona?.id, robot.selectedPersona?.is_builtin]);

  const presetRelationCodes = new Set(robot.relationPresets.map((preset) => preset.relation_code));
  const customPersonas = robot.personas.filter((persona) => !presetRelationCodes.has(Number(persona.relation_code || 0)));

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
            {runtimeStateLabel(robot.runtimeState)}
          </span>
          <span className="session-id">人员：{robot.personId}</span>
          {currentUser ? (
            <span className="session-id user-chip">
              <UserRound size={14} />
              {currentUser.display_name || currentUser.username}
            </span>
          ) : null}
          <label className="persona-picker" title={robot.selectedPersona?.prompt_style || '当前家属角色'}>
            <span>聊天角色</span>
            <select value={robot.selectedRoleId} onChange={(event) => robot.setSelectedRoleId(event.target.value)}>
              <option value="">{robot.fallbackPersona?.display_name || '家属陪伴（系统默认）'}</option>
              {robot.relationPresets.map((preset) => (
                <option key={preset.relation_code} value={`preset:${preset.relation_code}`}>
                  {preset.label}
                </option>
              ))}
              {customPersonas.map((persona) => (
                <option key={persona.id} value={persona.id}>
                  {persona.display_name || persona.name}
                  {persona.name && persona.display_name !== persona.name ? ` · ${persona.name}` : ''}
                </option>
              ))}
            </select>
          </label>
          <button className="icon-button" type="button" onClick={() => setPersonaCreateOpen((value) => !value)} title="新增家属角色">
            <UserPlus size={16} />
          </button>
          {personaCreateOpen ? (
            <form
              className="persona-create-form"
              onSubmit={(event) => {
                event.preventDefault();
                void robot.saveNewPersona().then(() => setPersonaCreateOpen(false)).catch(() => undefined);
              }}
            >
              <label>
                <span>关系类型</span>
                <select
                  value={robot.newPersonaDraft.relation_type}
                  onChange={(event) => robot.updateNewPersonaDraft({ relation_type: event.target.value })}
                >
                  {robot.relationPresets.map((preset) => (
                    <option key={preset.relation_code} value={preset.relation_type}>{preset.label}</option>
                  ))}
                </select>
              </label>
              <label>
                <span>显示名</span>
                <input
                  value={robot.newPersonaDraft.name}
                  onChange={(event) => robot.updateNewPersonaDraft({ name: event.target.value })}
                  placeholder="例如 儿子"
                />
              </label>
              <label>
                <span>称呼老人</span>
                <input
                  value={robot.newPersonaDraft.user_call}
                  onChange={(event) => robot.updateNewPersonaDraft({ user_call: event.target.value })}
                  placeholder="例如 爸"
                />
              </label>
              <button className="send-button" type="submit" disabled={robot.newPersonaBusy}>
                新增角色
              </button>
            </form>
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
          <AvatarPanel ref={videoRef} canvasRef={canvasRef} standbyVideoRef={standbyVideoRef} state={robot.avatarState} />
          <VoiceRecorder recording={robot.recording} partialTranscript={robot.partialTranscript} onToggle={robot.toggleRecording} />
        </aside>

        <section className="conversation-column">
          <div className="mode-banner">
            <BrainCircuit size={18} />
            <span>当前数字人主链路：FlashHead 会话启动 → 推送音频片段 → 视频片段按队列播放</span>
          </div>
          <div className="persona-voice-panel">
            <div className="persona-voice-head">
              <strong>家属音色</strong>
              <span>{robot.selectedPersona ? `${robot.selectedPersona.display_name || robot.selectedPersona.name}` : '系统默认家属陪伴'}</span>
            </div>
            {robot.selectedPersona && !robot.selectedPersona.is_builtin ? (
              <div className="persona-voice-body">
                <p>
                  当前绑定：
                  {robot.selectedPersona.voice_name || robot.selectedPersona.voice_id
                    ? `${robot.selectedPersona.voice_name || robot.selectedPersona.voice_id}（${providerLabel(robot.selectedPersona.voice_provider || 'qwen3_tts')}）`
                    : '默认音色'}
                </p>
                <div className="persona-voice-actions">
                  <input
                    value={robot.personaVoiceDraft}
                    onChange={(event) => robot.setPersonaVoiceDraft(event.target.value)}
                    placeholder="输入已有音色编号，例如 son_voice_001"
                  />
                  <button type="button" className="send-button" onClick={robot.saveSelectedPersonaVoice} disabled={robot.personaVoiceBusy}>
                    保存音色
                  </button>
                  <button type="button" className="icon-text-button" onClick={() => voiceUploadRef.current?.click()} disabled={robot.personaVoiceUploadBusy}>
                    克隆家属语音
                  </button>
                  <button type="button" className="icon-text-button" onClick={robot.clearSelectedPersonaVoice} disabled={robot.personaVoiceBusy}>
                    恢复默认
                  </button>
                </div>
              </div>
            ) : (
              <p className="persona-voice-empty">未选择聊天角色，当前将使用系统默认音色。</p>
            )}
          </div>
          <div className="persona-voice-panel">
            <div className="persona-voice-head">
              <strong>家属形象</strong>
              <span>{robot.selectedPersona ? `${robot.selectedPersona.display_name || robot.selectedPersona.name}` : '系统默认数字人'}</span>
              {robot.selectedPersona && !robot.selectedPersona.is_builtin ? (
                <button type="button" className="mini-link-button" onClick={() => setPersonaAvatarExpanded((value) => !value)}>
                  {personaAvatarExpanded ? '收起' : '展开'}
                </button>
              ) : null}
            </div>
            {robot.selectedPersona && !robot.selectedPersona.is_builtin && personaAvatarExpanded ? (
              <div className="persona-voice-body">
                <p>
                  当前绑定：
                  {robot.selectedPersona.avatar_name || robot.selectedPersona.avatar_id
                    ? `${robot.selectedPersona.avatar_name || robot.selectedPersona.avatar_id}（${providerLabel(robot.selectedPersona.avatar_provider || 'flashhead')}）`
                    : '默认形象'}
                </p>
                {robot.selectedPersona.avatar_preview_url ? (
                  <div className="persona-avatar-preview">
                    <img src={robot.selectedPersona.avatar_preview_url} alt={robot.selectedPersona.avatar_name || robot.selectedPersona.avatar_id || '家属形象预览'} />
                  </div>
                ) : null}
                <div className="persona-voice-actions">
                  <input
                    value={robot.personaAvatarDraft}
                    onChange={(event) => robot.setPersonaAvatarDraft(event.target.value)}
                    placeholder="输入已有形象编号，例如 son_avatar_001"
                  />
                  <input
                    value={robot.personaAvatarPreviewDraft}
                    onChange={(event) => robot.setPersonaAvatarPreviewDraft(event.target.value)}
                    placeholder="可选：输入预览图地址"
                  />
                  <button type="button" className="send-button" onClick={robot.saveSelectedPersonaAvatar} disabled={robot.personaAvatarBusy}>
                    保存形象
                  </button>
                  <button type="button" className="icon-text-button" onClick={robot.clearSelectedPersonaAvatar} disabled={robot.personaAvatarBusy}>
                    恢复默认
                  </button>
                </div>
              </div>
            ) : (
              <p className="persona-voice-empty">未选择聊天角色，当前将使用系统默认数字人形象。</p>
            )}
          </div>
          <div className="persona-voice-panel">
            <div className="persona-voice-head">
              <strong>上传素材与任务</strong>
              <span>{robot.selectedPersona ? '支持当前聊天角色' : '请先选择聊天角色'}</span>
              {robot.selectedPersona && !robot.selectedPersona.is_builtin ? (
                <button type="button" className="mini-link-button" onClick={() => setPersonaAssetsExpanded((value) => !value)}>
                  {personaAssetsExpanded ? '收起' : '展开'}
                </button>
              ) : null}
            </div>
            {robot.selectedPersona && !robot.selectedPersona.is_builtin && personaAssetsExpanded ? (
              <div className="persona-voice-body">
                <div className="persona-voice-actions">
                  <input
                    ref={voiceUploadRef}
                    type="file"
                    accept=".wav,.mp3,.m4a,.flac,audio/*"
                    hidden
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) void robot.uploadSelectedPersonaVoiceSample(file);
                      event.currentTarget.value = '';
                    }}
                  />
                  <input
                    ref={avatarUploadRef}
                    type="file"
                    accept=".jpg,.jpeg,.png,.webp,image/*"
                    hidden
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) void robot.uploadSelectedPersonaAvatarImage(file);
                      event.currentTarget.value = '';
                    }}
                  />
                  <button type="button" className="icon-text-button" onClick={() => avatarUploadRef.current?.click()} disabled={robot.personaAvatarUploadBusy}>
                    上传亲属照片
                  </button>
                </div>
                <div className="persona-assets-grid">
                  <section>
                    <strong>音色资源</strong>
                    {robot.personaAssets.voices.length ? (
                      <ul className="persona-asset-list">
                        {robot.personaAssets.voices.slice(0, 4).map((asset) => (
                          <li key={asset.voice_id}>
                            <span>{asset.voice_name || asset.voice_id}</span>
                            <span>{assetStatusLabel(asset.status)}{asset.bound_to_persona ? ' · 已绑定' : ''}</span>
                            {asset.error_message ? <em>{asset.error_message}</em> : null}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="persona-voice-empty">暂无音色资源</p>
                    )}
                  </section>
                  <section>
                    <strong>形象资源</strong>
                    {robot.personaAssets.avatars.length ? (
                      <ul className="persona-asset-list">
                        {robot.personaAssets.avatars.slice(0, 4).map((asset) => (
                          <li key={asset.avatar_id}>
                            <span>{asset.avatar_name || asset.avatar_id}</span>
                            <span>{assetStatusLabel(asset.status)}{asset.bound_to_persona ? ' · 已绑定' : ''}</span>
                            {asset.error_message ? <em>{asset.error_message}</em> : null}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="persona-voice-empty">暂无形象资源</p>
                    )}
                  </section>
                </div>
              </div>
            ) : (
              <p className="persona-voice-empty">请选择聊天角色后再上传素材。</p>
            )}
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
