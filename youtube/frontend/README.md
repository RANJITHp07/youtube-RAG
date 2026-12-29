# Frontend

Next.js app: a YouTube video on one half, questions about it on the other.

```bash
npm install
npm run dev      # http://localhost:3000
npm run lint
npm run build
```

Start the backend first (`make api` in `../backend`). Set `NEXT_PUBLIC_API_URL` if it is not
on `http://localhost:8000`.

Questions also need `GOOGLE_API_KEY` in the backend. Chat history is tied to a session cookie,
so open the app on the same host name as the API (`localhost` for both, not `127.0.0.1`).
`src/lib/api.ts` is the only place that calls the backend.
