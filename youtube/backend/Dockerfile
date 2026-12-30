FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv

WORKDIR /app
ENV VIRTUAL_ENV=/app/.venv \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/data/huggingface

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
# The default Linux torch brings several GB of GPU libraries, so install the CPU build at the
# locked version and leave torch and its extras out of the rest.
RUN uv venv \
    && uv export --frozen --no-dev --no-emit-project --no-hashes \
        | grep -E '^torch==' | cut -d' ' -f1 > torch.txt \
    && uv pip install --no-cache -r torch.txt --index-url https://download.pytorch.org/whl/cpu \
    && uv export --frozen --no-dev --no-emit-project --no-hashes --prune torch > requirements.txt \
    && uv pip install --no-cache -r requirements.txt

COPY app ./app

# Chroma, SQLite and the downloaded embedding model all live in data/.
RUN useradd --create-home app && mkdir data && chown app:app data
USER app

EXPOSE 8000
# The first start downloads the embedding model, so allow for it.
HEALTHCHECK --start-period=15m --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# One worker: rate limits are kept in memory, and each worker would load its own model.
CMD ["uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
