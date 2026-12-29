"""Request and response bodies of the HTTP API."""

from pydantic import BaseModel, Field


class VideoRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class VideoResponse(BaseModel):
    video_id: str
    chunks: int


class ErrorResponse(BaseModel):
    detail: str
