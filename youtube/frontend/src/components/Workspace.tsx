"use client";

import { useState } from "react";

import { ChatPanel } from "@/components/ChatPanel";
import { VideoPanel } from "@/components/VideoPanel";

export function Workspace() {
  const [videoId, setVideoId] = useState<string | null>(null);
  const [startSeconds, setStartSeconds] = useState(0);

  function load(id: string) {
    setVideoId(id);
    setStartSeconds(0);
  }

  return (
    <main className="workspace">
      <VideoPanel videoId={videoId} startSeconds={startSeconds} onLoad={load} />
      {/* The key clears the conversation when a different video is loaded. */}
      <ChatPanel key={videoId ?? "none"} videoId={videoId} onSeek={setStartSeconds} />
    </main>
  );
}
