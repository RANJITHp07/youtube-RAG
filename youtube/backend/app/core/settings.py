"""Application settings, overridable through ``APP_*`` environment variables."""

from functools import lru_cache
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_", env_file=".env", extra="ignore", frozen=True
    )

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, gt=0)
    # Characters per chunk. Keeps English text within the default model's 512 tokens.
    chunk_size: int = Field(default=1500, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    transcript_languages: tuple[str, ...] = ("en",)
    log_level: str = "INFO"
    # Web pages allowed to call the API. List each one: "*" is unsafe with cookies.
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)

    # Local directory, used when no server host is set.
    chroma_path: str = "data/chroma"
    chroma_host: str | None = None
    chroma_port: int = Field(default=8000, gt=0, le=65535)
    chroma_ssl: bool = False
    chroma_collection: str = "transcripts"

    # Anonymous sessions. Set secure to false only for local development over http.
    session_days: int = Field(default=30, gt=0)
    session_cookie_secure: bool = True

    # Requests per client address, and a daily total that protects the model quota.
    global_per_minute: int = Field(default=120, gt=0)
    search_per_minute: int = Field(default=10, gt=0)
    search_per_day: int = Field(default=100, gt=0)
    search_per_day_total: int = Field(default=1000, gt=0)
    ingest_per_minute: int = Field(default=5, gt=0)

    history_path: str = "data/history.sqlite3"
    search_results: int = Field(default=4, gt=0, le=20)
    # Also match exact words, such as names and error codes.
    hybrid_search: bool = True
    keyword_index_path: str = "data/keywords.sqlite3"

    # Read without the APP_ prefix, under the name Google's tools use.
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    llm_model: str = "gemini-3.8-flash"
    # Tried when the main model fails, for example when it is overloaded. Empty turns it off.
    llm_fallback_model: str = "gemini-3.1-flash-lite"
    llm_timeout_seconds: float = Field(default=30, gt=0)
    # Longest a search may take, all model calls together.
    request_timeout_seconds: float = Field(default=60, gt=0)
    # Earlier turns given to the model as memory.
    history_context_turns: int = Field(default=6, ge=1, le=50)
    # Chunks per model call when summarising. Longer videos are summarised in parts.
    max_context_chunks: int = Field(default=80, gt=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
