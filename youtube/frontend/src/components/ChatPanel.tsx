"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { askQuestion, NotConnectedError } from "@/lib/api";

type Message = {
  id: number;
  role: "question" | "answer" | "error";
  text: string;
  moments?: number[];
};

type Props = {
  videoId: string | null;
  onSeek: (seconds: number) => void;
};

const STARTERS = [
  "What is this video about?",
  "What are the main points?",
  "Which terms does it explain?",
];

function formatTime(total: number): string {
  const minutes = Math.floor(total / 60);
  const seconds = String(total % 60).padStart(2, "0");
  return `${minutes}:${seconds}`;
}

export function ChatPanel({ videoId, onSeek }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const nextId = useRef(0);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [messages]);

  function add(message: Omit<Message, "id">) {
    const id = nextId.current++;
    setMessages((current) => [...current, { ...message, id }]);
  }

  async function ask(question: string) {
    if (!videoId || pending || !question.trim()) return;
    add({ role: "question", text: question.trim() });
    setDraft("");
    setPending(true);
    try {
      const answer = await askQuestion(videoId, question.trim());
      add({ role: "answer", text: answer.text, moments: answer.moments });
    } catch (error) {
      add({
        role: "error",
        text:
          error instanceof NotConnectedError
            ? error.message
            : "The question didn't go through. Check your connection and ask again.",
      });
    } finally {
      setPending(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(draft);
  }

  return (
    <section className="chat-panel" aria-labelledby="chat-heading">
      <h2 id="chat-heading">Questions</h2>

      <div className="thread" role="log" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty">
            <p>
              {videoId
                ? "Ask about anything said in the video, or start with one of these."
                : "Load a video to start asking questions about it."}
            </p>
            {videoId && (
              <ul>
                {STARTERS.map((starter) => (
                  <li key={starter}>
                    <button type="button" onClick={() => void ask(starter)}>
                      {starter}
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
        {messages.map((message) => (
          <div key={message.id} className={`message ${message.role}`}>
            <p>{message.text}</p>
            {message.moments?.map((seconds) => (
              <button key={seconds} type="button" onClick={() => onSeek(seconds)}>
                {formatTime(seconds)}
              </button>
            ))}
          </div>
        ))}
        {pending && <p className="pending">Looking through the video…</p>}
        <div ref={end} />
      </div>

      <form className="field" onSubmit={handleSubmit}>
        <input
          aria-label="Your question"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Type a question"
          maxLength={500}
          disabled={!videoId}
        />
        <button type="submit" disabled={!videoId || pending || !draft.trim()}>
          Ask
        </button>
      </form>
    </section>
  );
}
