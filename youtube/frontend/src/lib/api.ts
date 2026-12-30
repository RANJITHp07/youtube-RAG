/** The single place the UI talks to the backend. */

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Video = { video_id: string; chunks: number };

/** An error whose message is safe to show to the person using the app. */
export class ApiError extends Error {}

const UNREACHABLE = "Couldn't reach the server. Check that the backend is running.";

/** Calls the backend, turning a failure to connect or an error status into an ApiError. */
async function send(path: string, init: RequestInit, fallback: string): Promise<Response> {
  let response: Response;
  try {
    // The session cookie is what ties chat history to this browser.
    response = await fetch(`${API_URL}${path}`, { ...init, credentials: "include" });
  } catch {
    throw new ApiError(UNREACHABLE);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new ApiError(typeof body?.detail === "string" ? body.detail : fallback);
  }
  return response;
}

async function request(path: string, init: RequestInit, fallback: string): Promise<unknown> {
  const response = await send(path, init, fallback);
  if (response.status === 204) return null;

  const body = await response.json().catch(() => null);
  if (!body) throw new ApiError(fallback);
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

type StreamEvent =
  | { type: "results"; results: Passage[] }
  | { type: "text"; text: string }
  | { type: "error"; detail: string }
  | { type: "done" };

/** Asks a question, calling `onAnswer` with the answer so far each time it grows. */
export async function askQuestion(
  videoId: string,
  question: string,
  onAnswer: (answer: Answer) => void,
): Promise<void> {
  const failed = "The question didn't go through. Try again.";
  const response = await send(
    `/api/videos/${videoId}/search/stream`,
    postJson({ question }),
    failed,
  );
  if (!response.body) throw new ApiError(failed);

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let text = "";
  let results: Passage[] = [];
  for (;;) {
    const { value, done } = await reader.read().catch(() => {
      throw new ApiError("The connection dropped. Ask again.");
    });
    // The stream must end with a "done" line, or the answer is cut short.
    if (done) throw new ApiError("The answer was cut off. Ask again.");

    const lines = (buffer + value).split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      const event = JSON.parse(line) as StreamEvent;
      if (event.type === "done") return;
      if (event.type === "error") throw new ApiError(event.detail);
      if (event.type === "results") results = event.results;
      if (event.type === "text") {
        text += event.text;
        onAnswer(toAnswer(text, results));
      }
    }
  }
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
