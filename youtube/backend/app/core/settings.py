"""Application settings, overridable through ``APP_*`` environment variables."""

from functools import lru_cache
from typing import Self

from pydantic import Field, model_validator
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
    # Web pages allowed to call the API.
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)

    # Local directory, used when no server host is set.
    chroma_path: str = "data/chroma"
    chroma_host: str | None = None
    chroma_port: int = Field(default=8000, gt=0, le=65535)
    chroma_ssl: bool = False
    chroma_collection: str = "transcripts"

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
