"""shared dataclasses passed between ingest, embed, store, retrieve."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class TextChunk:
    doc_id: str
    page: int
    chunk_id: str
    text: str
    bbox: Optional[tuple[float, float, float, float]] = None


@dataclass
class ImageRegion:
    doc_id: str
    page: int
    region_id: str
    image_path: Path
    caption: Optional[str] = None
    bbox: Optional[tuple[float, float, float, float]] = None


@dataclass
class RetrievedItem:
    kind: str  # "text" or "image"
    doc_id: str
    page: int
    score: float
    text: Optional[str] = None
    image_path: Optional[Path] = None
    metadata: dict = field(default_factory=dict)
