"""Request and response bodies of the HTTP API."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class VideoRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class VideoResponse(BaseModel):
    video_id: str
    chunks: int


class ErrorResponse(BaseModel):
    detail: str


class SearchRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
    ]


class Passage(BaseModel):
    text: str
    start_seconds: int
    source: str
    score: float


class SearchResponse(BaseModel):
    answer: str
    results: list[Passage]


class Turn(BaseModel):
    question: str
    answer: str
    results: list[Passage]
    created_at: str


class HistoryResponse(BaseModel):
    turns: list[Turn]
