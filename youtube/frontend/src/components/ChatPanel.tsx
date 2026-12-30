"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { ApiError, askQuestion, clearHistory, getHistory } from "@/lib/api";

type Message = {
  id: number;
  role: "question" | "answer" | "error";
  text: string;
  moments?: number[];
};

type Props = {
  videoId: string | null;
  // False until the backend has saved the transcript.
  ready: boolean;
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

function errorText(error: unknown): string {
  return error instanceof ApiError ? error.message : "Something went wrong. Try again.";
}

export function ChatPanel({ videoId, ready, onSeek }: Props) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  // True once the first words of the current answer are on screen.
  const [writing, setWriting] = useState(false);
  // Questions wait for the saved ones, so the thread stays in order.
  const [restoring, setRestoring] = useState(videoId !== null);
  const nextId = useRef(0);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    end.current?.scrollIntoView({ block: "nearest" });
  }, [messages]);

  // The panel is remounted for each video, so this loads once per video.
  useEffect(() => {
    if (!videoId) return;
    let ignore = false;
    getHistory(videoId)
      .then((turns) => {
        if (ignore) return;
        setMessages(
          turns.flatMap((turn): Message[] => [
            { id: nextId.current++, role: "question", text: turn.question },
            { id: nextId.current++, role: "answer", text: turn.text, moments: turn.moments },
          ]),
        );
      })
      .catch((error) => {
        if (ignore) return;
        setMessages([{ id: nextId.current++, role: "error", text: errorText(error) }]);
      })
      .finally(() => {
        if (!ignore) setRestoring(false);
      });
    return () => {
      ignore = true;
    };
  }, [videoId]);

  const busy = pending || restoring;

  async function clear() {
    if (!videoId || busy) return;
    setPending(true);
    try {
      await clearHistory(videoId);
      setMessages([]);
    } catch (error) {
      add({ role: "error", text: errorText(error) });
    } finally {
      setPending(false);
    }
  }

  function add(message: Omit<Message, "id">) {
    const id = nextId.current++;
    setMessages((current) => [...current, { ...message, id }]);
  }

  async function ask(question: string) {
    if (!videoId || !ready || busy || !question.trim()) return;
    add({ role: "question", text: question.trim() });
    setDraft("");
    setPending(true);
    try {
      const id = nextId.current++;
      await askQuestion(videoId, question.trim(), (answer) => {
        setWriting(true);
        const message: Message = { id, role: "answer", ...answer };
        setMessages((current) =>
          current.some((item) => item.id === id)
            ? current.map((item) => (item.id === id ? message : item))
            : [...current, message],
        );
      });
    } catch (error) {
      add({ role: "error", text: errorText(error) });
    } finally {
      setPending(false);
      setWriting(false);
    }
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    void ask(draft);
  }

  return (
    <section className="chat-panel" aria-labelledby="chat-heading">
      <div className="chat-header">
        <h2 id="chat-heading">Questions</h2>
        {messages.length > 0 && (
          <button type="button" disabled={busy} onClick={() => void clear()}>
            Clear history
          </button>
        )}
      </div>

      <div className="thread" role="log" aria-live="polite">
        {messages.length === 0 && !restoring && (
          <div className="empty">
            <p>
              {!videoId
                ? "Load a video to start asking questions about it."
                : ready
                  ? "Ask about anything said in the video, or start with one of these."
                  : "You can ask questions once the transcript is saved."}
            </p>
            {ready && (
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
        {pending && !writing && <p className="pending">Looking through the video…</p>}
        <div ref={end} />
      </div>

      <form className="field" onSubmit={handleSubmit}>
        <input
          aria-label="Your question"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Type a question"
          maxLength={1000}
          disabled={!ready}
        />
        <button type="submit" disabled={!ready || busy || !draft.trim()}>
          Ask
        </button>
      </form>
    </section>
  );
}
