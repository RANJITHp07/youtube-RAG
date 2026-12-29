/** The single place the UI talks to the backend. */

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Video = { video_id: string; chunks: number };

/** An error whose message is safe to show to the person using the app. */
export class ApiError extends Error {}

/** Calls the backend, turning every failure into an ApiError. */
async function request(path: string, init: RequestInit, fallback: string): Promise<unknown> {
  let response: Response;
  try {
    // The session cookie is what ties chat history to this browser.
    response = await fetch(`${API_URL}${path}`, { ...init, credentials: "include" });
  } catch {
    throw new ApiError("Couldn't reach the server. Check that the backend is running.");
  }
  if (response.status === 204) return null;

  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(detail ?? fallback);
  }
  return body;
}

function postJson(body: unknown): RequestInit {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

/** Asks the backend to read and store the transcript of a video. */
export async function addVideo(url: string): Promise<Video> {
  const body = await request(
    "/api/videos",
    postJson({ url }),
    "The video couldn't be saved. Try again.",
  );
  return body as Video;
}

export type Answer = {
  text: string;
  /** Moments in the video that support the answer, in seconds. */
  moments: number[];
};

export type Turn = Answer & { question: string };

type Passage = { start_seconds: number };

function toAnswer(answer: string, results: Passage[]): Answer {
  const moments = [...new Set(results.map((passage) => passage.start_seconds))];
  return { text: answer, moments: moments.sort((a, b) => a - b) };
}

export async function askQuestion(videoId: string, question: string): Promise<Answer> {
  const body = (await request(
    `/api/videos/${videoId}/search`,
    postJson({ question }),
    "The question didn't go through. Try again.",
  )) as { answer: string; results: Passage[] };
  return toAnswer(body.answer, body.results);
}

/** Earlier questions this browser asked about a video, oldest first. */
export async function getHistory(videoId: string): Promise<Turn[]> {
  const body = (await request(
    `/api/videos/${videoId}/history`,
    {},
    "Earlier questions couldn't be loaded.",
  )) as { turns: { question: string; answer: string; results: Passage[] }[] };
  return body.turns.map((turn) => ({
    question: turn.question,
    ...toAnswer(turn.answer, turn.results),
  }));
}

export async function clearHistory(videoId: string): Promise<void> {
  await request(
    `/api/videos/${videoId}/history`,
    { method: "DELETE" },
    "The history couldn't be cleared. Try again.",
  );
}
