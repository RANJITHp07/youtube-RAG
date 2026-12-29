/** The single place the UI talks to the backend. */

export type Answer = {
  text: string;
  /** Moments in the video that support the answer, in seconds. */
  moments: number[];
};

export class NotConnectedError extends Error {
  constructor() {
    super("Answers aren't available yet because the backend isn't connected.");
    this.name = "NotConnectedError";
  }
}

// TODO: call the backend once it has an endpoint for questions.
// eslint-disable-next-line @typescript-eslint/no-unused-vars
export async function askQuestion(videoId: string, question: string): Promise<Answer> {
  throw new NotConnectedError();
}
