# Backend

Stores YouTube video transcripts as embeddings in Chroma.

## Commands

Run `make` in this folder to list them.

```bash
make install
cp .env.example .env   # optional, to change settings
make api               # http://localhost:8000, docs at /docs
make check             # lint, types, tests
```

The first run downloads the embedding model.

## Search

| Request | Purpose |
|---|---|
| `POST /api/videos/{video_id}/search` with `{"question": "..."}` | an answer, plus matching passages with timestamps |
| `POST /api/videos/{video_id}/search/stream`, same body | the same, sent as it is written: one JSON object per line |
| `GET /api/videos/{video_id}/history` | your earlier questions and answers |
| `DELETE /api/videos/{video_id}/history` | forget them |

Search uses LangChain with Gemini. Set `GOOGLE_API_KEY` in `.env`; change the model
with `APP_LLM_MODEL`; `APP_LLM_FALLBACK_MODEL` is used when it fails or is overloaded. Without a key, search answers 503 and the rest of the API works.
Questions about the whole video use detailed notes, written in the background when the video
is added and saved in the history database. This costs model calls for every video added.
A search gives up after `APP_REQUEST_TIMEOUT_SECONDS` (default 60) with a 504, or an `error`
line if already streaming. Notes still being written are finished and saved for the next try. The last 6 turns are given to the model, so follow-up questions work. Questions and
transcript text go to Google. With LangSmith tracing on, each question is also sent to
LangSmith; transcript text and answers are not.

Search matches by meaning and by exact words (BM25, from a SQLite FTS5 index), merged with Reciprocal Rank Fusion,
so names and error codes are found. A passage `score` is still the similarity of meaning,
so results are not always in score order. Set `APP_HYBRID_SEARCH=false` to turn this off.

History belongs to an anonymous session: a random `HttpOnly` cookie set by the API, kept
30 days. There is no account, so clearing cookies loses the history. Browser code must call
the API with `credentials: "include"`, from a page on the same site as the API. Over plain
http, set `APP_SESSION_COOKIE_SECURE=false`.

## Rate limits

| Requests | Per address | All callers |
|---|---|---|
| search | 10 a minute, 100 a day | 1000 a day |
| add video | 5 a minute | |

Change them with `APP_GLOBAL_PER_MINUTE` (all routes except `/health`, default 120),
`APP_SEARCH_PER_MINUTE`, `APP_SEARCH_PER_DAY`,
`APP_SEARCH_PER_DAY_TOTAL` and `APP_INGEST_PER_MINUTE`. Over a limit the API answers 429
with `Retry-After`. Counts are held in memory: they reset on restart and are per process.
Behind a proxy, start uvicorn with `--forwarded-allow-ips` so it sees the real address.

## Tracing

To see each ingest step in LangSmith, set `LANGSMITH_TRACING=true` and your
`LANGSMITH_API_KEY` in `.env`, then restart `make api`.

## Storage

Chunks are kept in `data/chroma/`, relative to the directory you run from. Back it up
to keep the data. The keyword index is in
`data/keywords.sqlite3`; it can be deleted, and is rebuilt from Chroma on the next search.
Each machine keeps its own, so after adding a video again elsewhere, delete it. Local files suit a single process. When several processes or
machines need the data, run a Chroma server and set `APP_CHROMA_HOST`.

Changing `APP_EMBEDDING_MODEL` requires a new `APP_CHROMA_COLLECTION`.

## Layout

| Path | Purpose |
|---|---|
| `app/api/` | HTTP endpoints |
| `app/core/` | settings, errors, logging |
| `app/database/` | Chroma storage |
| `app/services/` | URL parsing, transcript, chunking, embedding, ingestion |

## Not built yet

Background workers, user accounts.

## Docker

From the folder above, with `GOOGLE_API_KEY` set in `backend/.env`:

```bash
docker compose up --build
```

Open http://localhost:3000. Data and the downloaded embedding model are kept in the
`api-data` volume, so add your videos again inside Docker. Both ports listen on this
machine only.
