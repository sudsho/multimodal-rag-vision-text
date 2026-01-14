"""pydantic v2 request/response models for the FastAPI gateway."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    image_path: Optional[str] = None
    top_k: int = Field(8, ge=1, le=50)


class Citation(BaseModel):
    kind: str
    doc_id: str
    page: int
    score: float
    snippet: Optional[str] = None
    image_path: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = []
    latency_ms: float


class SearchRequest(BaseModel):
    query: str
    image_path: Optional[str] = None
    top_k: int = 8


class SearchResponse(BaseModel):
    items: list[Citation]


class UploadResponse(BaseModel):
    received: int
    indexed_text_chunks: int
    indexed_images: int
