/** The single place the UI talks to the backend. */

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Video = { video_id: string; chunks: number };

/** An error whose message is safe to show to the person using the app. */
export class ApiError extends Error {}

/** Asks the backend to read and store the transcript of a video. */
export async function addVideo(url: string): Promise<Video> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}/api/videos`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
  } catch {
    throw new ApiError("Couldn't reach the server. Check that the backend is running.");
  }

  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    const detail = typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(detail ?? "The video couldn't be saved. Try again.");
  }
  return body as Video;
}

export type Answer = {
  text: string;
  /** Moments in the video that support the answer, in seconds. */
  moments: number[];
};

export class NotConnectedError extends Error {
  constructor() {
    super("Answering questions isn't available yet.");
    this.name = "NotConnectedError";
  }
}

// TODO: call the backend once it has an endpoint for questions.
// eslint-disable-next-line @typescript-eslint/no-unused-vars
export async function askQuestion(videoId: string, question: string): Promise<Answer> {
  throw new NotConnectedError();
}
