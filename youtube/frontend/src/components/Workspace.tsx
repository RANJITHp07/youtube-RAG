"use client";

import { useRef, useState } from "react";

import { ChatPanel } from "@/components/ChatPanel";
import { type Status, VideoPanel } from "@/components/VideoPanel";
import { addVideo, ApiError } from "@/lib/api";

export function Workspace() {
  const [videoId, setVideoId] = useState<string | null>(null);
  const [startSeconds, setStartSeconds] = useState(0);

  const [status, setStatus] = useState<Status>({ state: "idle" });
  // Lets a slow reply for an earlier video be ignored.
  const latestRequest = useRef(0);

  async function load(id: string, url: string) {
    const request = ++latestRequest.current;
    setVideoId(id);
    setStartSeconds(0);
    setStatus({ state: "saving" });
    let next: Status;
    try {
      const video = await addVideo(url);
      next = { state: "saved", chunks: video.chunks };
    } catch (error) {
      next = {
        state: "failed",
        message: error instanceof ApiError ? error.message : "Something went wrong. Try again.",
      };
    }
    if (request === latestRequest.current) setStatus(next);
  }

  return (
    <main className="workspace">
      <VideoPanel
        videoId={videoId}
        startSeconds={startSeconds}
        status={status}
        onLoad={load}
      />
      {/* The key clears the conversation when a different video is loaded. */}
      <ChatPanel
        key={videoId ?? "none"}
        videoId={videoId}
        ready={status.state === "saved"}
        onSeek={setStartSeconds}
      />
    </main>
  );
}
