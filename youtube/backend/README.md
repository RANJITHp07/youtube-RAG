# Backend

Stores YouTube video transcripts as embeddings in Chroma.

## Commands

Run `make` in this folder to list them.

```bash
make install
cp .env.example .env   # optional, to change settings
make ingest URL="https://youtu.be/VIDEO_ID"
make check             # lint, types, tests
```

The first run downloads the embedding model.

## Storage

Chunks are kept in `data/chroma/`, relative to the directory you run from. Back it up
to keep the data. Local files suit a single process. When several processes or
machines need the data, run a Chroma server and set `APP_CHROMA_HOST`.

Changing `APP_EMBEDDING_MODEL` requires a new `APP_CHROMA_COLLECTION`.

## Layout

| Path | Purpose |
|---|---|
| `app/core/` | settings, errors, logging |
| `app/database/` | Chroma storage |
| `app/services/` | URL parsing, transcript, chunking, embedding, ingestion |
| `main.py` | command-line entry point |

## Not built yet

Search, HTTP API, background workers, frontend.
