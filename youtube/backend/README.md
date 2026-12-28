# Backend

Turns a YouTube video transcript into timestamped, embedded chunks.

## Setup

```bash
uv sync
cp .env.example .env   # optional, to change settings
```

## Run

```bash
uv run python main.py "https://www.youtube.com/watch?v=VIDEO_ID"
```

The first run downloads the embedding model.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

## Layout

| Path | Purpose |
|---|---|
| `app/core/` | settings, errors, logging |
| `app/services/` | URL parsing, transcript, chunking, embedding, ingestion |
| `main.py` | command-line entry point |

## Not built yet

Vector database storage, HTTP API, background workers, frontend.
