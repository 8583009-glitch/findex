"""Pydantic models at the HTTP boundary. Inside findex we keep the Lab 2-3 dataclasses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    doc_id: int
    title: str
    score: float
    snippet: str = Field(description="plain-text window around the best match")
    highlights: list[tuple[int, int]] = Field(
        description="(start, end) character spans of matched terms inside `snippet`"
    )


class SearchResponse(BaseModel):
    query: str
    mode: Literal["keyword", "semantic", "hybrid"] = "keyword"
    scorer: Literal["bm25", "tfidf"]
    total: int = Field(description="documents matching the Boolean query")
    page: int
    k: int
    pages: int
    took_ms: float
    results: list[SearchHit]


class DocumentResponse(BaseModel):
    doc_id: int
    title: str
    path: str
    url: str | None
    length: int = Field(description="tokens")
    text: str


class StatsResponse(BaseModel):
    version: str
    index_path: str
    index_bytes: int
    documents: int
    terms: int
    postings: int
    avg_doc_length: float
    positions: bool
    semantic: bool = Field(description="embeddings loaded: mode=semantic|hybrid available")
    chunks: int = 0
    uptime_s: float


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    documents: int | None = None
    detail: str | None = None
