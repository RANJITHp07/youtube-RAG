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

## Tracing

To see each ingest step in LangSmith, set `LANGSMITH_TRACING=true` and your
`LANGSMITH_API_KEY` in `.env`, then restart `make api`.

## Storage

Chunks are kept in `data/chroma/`, relative to the directory you run from. Back it up
to keep the data. Local files suit a single process. When several processes or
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

Search, question answering, background workers, authentication, rate limiting.
