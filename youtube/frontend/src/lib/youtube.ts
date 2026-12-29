// Mirrors the rules in backend/app/services/youtube_url.py.
const WATCH_HOSTS = new Set(["youtube.com", "www.youtube.com", "m.youtube.com"]);
const PATH_PREFIXES = new Set(["shorts", "embed", "live"]);
const VIDEO_ID = /^[A-Za-z0-9_-]{11}$/;

/** Returns the 11-character video ID, or null if this is not a YouTube video URL. */
export function parseVideoId(input: string): string | null {
  let url: URL;
  try {
    url = new URL(input.trim());
  } catch {
    return null;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return null;

  const parts = url.pathname.split("/").filter(Boolean);
  let candidate = "";
  if (url.hostname === "youtu.be" && parts.length === 1) {
    candidate = parts[0];
  } else if (WATCH_HOSTS.has(url.hostname)) {
    if (parts.length === 1 && parts[0] === "watch") {
      candidate = url.searchParams.get("v") ?? "";
    } else if (parts.length === 2 && PATH_PREFIXES.has(parts[0])) {
      candidate = parts[1];
    }
  }
  return VIDEO_ID.test(candidate) ? candidate : null;
}
