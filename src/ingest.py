"""pdf + image ingestion. extracts text chunks and figure crops."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import fitz  # pymupdf
from pypdf import PdfReader

from .types import ImageRegion, TextChunk


_WS = re.compile(r"\s+")


def _doc_id(path: Path) -> str:
    h = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{path.stem}-{h}"


def _chunk_text(s: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    s = _WS.sub(" ", s).strip()
    if not s:
        return []
    if overlap >= max_chars:
        # would loop forever otherwise
        overlap = max_chars // 4
    out, i = [], 0
    while i < len(s):
        j = min(len(s), i + max_chars)
        out.append(s[i:j])
        if j == len(s):
            break
        i = max(j - overlap, i + 1)
    return out


def ingest_pdf(path: Path, out_dir: Path) -> tuple[list[TextChunk], list[ImageRegion]]:
    """parse a pdf, return text chunks and extracted image regions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_id = _doc_id(path)

    chunks: list[TextChunk] = []
    reader = PdfReader(str(path))
    for page_no, page in enumerate(reader.pages):
        raw = page.extract_text() or ""
        for k, ch in enumerate(_chunk_text(raw)):
            chunks.append(
                TextChunk(
                    doc_id=doc_id,
                    page=page_no,
                    chunk_id=f"{doc_id}-p{page_no}-c{k}",
                    text=ch,
                )
            )

    images: list[ImageRegion] = []
    pdf = fitz.open(str(path))
    for page_no, page in enumerate(pdf):
        for k, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            pix = fitz.Pixmap(pdf, xref)
            if pix.n - pix.alpha > 3:  # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            fp = out_dir / f"{doc_id}-p{page_no}-i{k}.png"
            pix.save(str(fp))
            pix = None
            images.append(
                ImageRegion(
                    doc_id=doc_id,
                    page=page_no,
                    region_id=f"{doc_id}-p{page_no}-i{k}",
                    image_path=fp,
                )
            )
    pdf.close()
    return chunks, images


def ingest_image(path: Path, caption: str | None = None) -> ImageRegion:
    """treat a standalone png/jpg as a single-region 'document'."""
    return ImageRegion(
        doc_id=_doc_id(path),
        page=0,
        region_id=f"{_doc_id(path)}-img",
        image_path=path,
        caption=caption,
    )
