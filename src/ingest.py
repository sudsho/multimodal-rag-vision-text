"""pdf + image ingestion. extracts text chunks and figure crops."""
from __future__ import annotations

from pathlib import Path

from .types import ImageRegion, TextChunk


def ingest_pdf(path: Path, out_dir: Path) -> tuple[list[TextChunk], list[ImageRegion]]:
    """parse a pdf, return text chunks and extracted image regions.

    text uses pypdf, figures pulled with pymupdf so we keep raster fidelity.
    """
    raise NotImplementedError("body comes in a follow up commit")
