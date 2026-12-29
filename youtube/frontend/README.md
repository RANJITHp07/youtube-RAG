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

Questions are not answered yet. `src/lib/api.ts` is the only place that calls the backend.
