"use client";

import { type FormEvent, useState } from "react";

import { parseVideoId } from "@/lib/youtube";

export type Status =
  | { state: "idle" }
  | { state: "saving" }
  | { state: "saved"; chunks: number }
  | { state: "failed"; message: string };

type Props = {
  status: Status;
  videoId: string | null;
  startSeconds: number;
  onLoad: (videoId: string, url: string) => void;
};

export function VideoPanel({ videoId, startSeconds, status, onLoad }: Props) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const id = parseVideoId(url);
    if (!id) {
      setError("That isn't a YouTube video link. Copy it from the address bar or the Share button.");
      return;
    }
    setError("");
    onLoad(id, url.trim());
  }

  return (
    <section className="video-panel" aria-labelledby="video-heading">
      <h1 id="video-heading">Ask a video anything.</h1>

      <form onSubmit={handleSubmit} noValidate>
        <label htmlFor="url">YouTube link</label>
        <div className="field">
          <input
            id="url"
            type="url"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            placeholder="https://youtu.be/…"
            aria-invalid={error !== ""}
            aria-describedby="url-error"
          />
          <button type="submit" disabled={!url.trim() || status.state === "saving"}>
            Load video
          </button>
        </div>
        <p id="url-error" className="error" role="alert">
          {error}
        </p>
      </form>

      <p className={status.state === "failed" ? "error" : "status"} role="status">
        {status.state === "saving" && "Reading the transcript…"}
        {status.state === "saved" && `Transcript saved in ${status.chunks} parts.`}
        {status.state === "failed" && status.message}
      </p>

      <div className="screen">
        {videoId ? (
          <iframe
            key={`${videoId}-${startSeconds}`}
            src={`https://www.youtube-nocookie.com/embed/${videoId}?start=${startSeconds}${startSeconds ? "&autoplay=1" : ""}`}
            title="Loaded YouTube video"
            allow="autoplay; encrypted-media; picture-in-picture; fullscreen"
            referrerPolicy="strict-origin-when-cross-origin"
          />
        ) : (
          <p>Your video appears here.</p>
        )}
      </div>
    </section>
  );
}
