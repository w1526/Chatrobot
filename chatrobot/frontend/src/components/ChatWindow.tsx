import type { ChatMessage } from '../types';
import { MessageBubble } from './MessageBubble';

interface Props {
  messages: ChatMessage[];
}

export function ChatWindow({ messages }: Props) {
  return (
    <section className="chat-window" aria-label="聊天消息">
      {messages.length === 0 ? (
        <div className="empty-chat">
          <h2>开始一次多模态对话</h2>
          <p>输入文本或启动语音 VAD。右侧会同步展示 ASR、记忆、MCP、TTS、FlashHead 数字人和异常检测状态。</p>
        </div>
      ) : (
        messages.map((message) => <MessageBubble key={message.id} message={message} />)
      )}
    </section>
  );
}
