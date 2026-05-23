import { Bot, UserRound, Volume2 } from 'lucide-react';
import type { ChatMessage } from '../types';

interface Props {
  message: ChatMessage;
}

export function MessageBubble({ message }: Props) {
  const isUser = message.role === 'user';
  return (
    <article className={`message-row ${isUser ? 'from-user' : 'from-bot'} ${message.error ? 'error' : ''}`}>
      <div className="message-avatar">{isUser ? <UserRound size={17} /> : <Bot size={17} />}</div>
      <div className="message-bubble">
        <div className="message-text">{message.text || (message.streaming ? '正在生成...' : '')}</div>
        {message.audioUrls?.length ? (
          <div className="audio-links">
            {message.audioUrls.map((url, index) => (
              <a key={`${url}_${index}`} href={url} target="_blank" rel="noreferrer">
                <Volume2 size={14} /> 音频 {index + 1}
              </a>
            ))}
          </div>
        ) : null}
      </div>
    </article>
  );
}
