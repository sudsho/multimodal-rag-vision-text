"""end-to-end pipeline: ingest -> embed -> store.

When image captions are supplied they are indexed two ways:
  - into the CLIP image index (caption travels in the image metadata), so an
    image hit can surface grounded text;
  - into the text index as a caption chunk that carries a back-reference to its
    image, so a text query can retrieve the caption and cite the figure.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .config import Config
from .embed import ClipEncoder, TextEncoder
from .ingest import ingest_image, ingest_pdf
from .store import MultiIndexStore
from .types import ImageRegion, TextChunk
from .utils import batched, get_logger, timer

log = get_logger("mmrag.pipeline")


def build_index(
    cfg: Config,
    sources: list[Path],
    out_dir: Path,
    captions: Optional[dict[Path, str]] = None,
) -> MultiIndexStore:
    captions = {Path(k).resolve(): v for k, v in (captions or {}).items()}
    text_chunks: list[TextChunk] = []
    image_regions: list[ImageRegion] = []

    img_dump = out_dir / "extracted-images"
    img_dump.mkdir(parents=True, exist_ok=True)

    for src in sources:
        if src.suffix.lower() == ".pdf":
            chs, ims = ingest_pdf(src, img_dump)
            text_chunks.extend(chs)
            image_regions.extend(ims)
        elif src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            cap = captions.get(Path(src).resolve())
            image_regions.append(ingest_image(src, caption=cap))
        else:
            log.warning("skip unsupported source: %s", src)

    log.info("ingested %d text chunks, %d image regions", len(text_chunks), len(image_regions))

    text_enc = TextEncoder(cfg)
    clip_enc = ClipEncoder(cfg)
    # touch loaders so encoder dims settle to the real backend before we size the store
    text_enc.encode(["_"])
    clip_enc.encode_text(["_"])
    store = MultiIndexStore(text_dim=text_enc.dim, clip_dim=clip_enc.dim)

    # caption chunks: a text row that points back at its image
    caption_chunks: list[tuple[str, dict]] = []
    for r in image_regions:
        if r.caption:
            caption_chunks.append(
                (
                    r.caption,
                    {
                        "kind": "caption",
                        "uid": f"{r.region_id}-cap",
                        "doc_id": r.doc_id,
                        "page": r.page,
                        "chunk_id": f"{r.region_id}-cap",
                        "text": r.caption,
                        "image_path": str(r.image_path),
                        "region_id": r.region_id,
                    },
                )
            )

    if text_chunks or caption_chunks:
        with timer("embed text", log):
            rows = [
                (c.text, {
                    "kind": "text", "uid": c.chunk_id, "doc_id": c.doc_id,
                    "page": c.page, "chunk_id": c.chunk_id, "text": c.text,
                })
                for c in text_chunks
            ] + caption_chunks
            for batch in batched(rows, 64):
                vecs = text_enc.encode([t for t, _ in batch])
                store.text.add(vecs, [m for _, m in batch])

    if image_regions:
        with timer("embed images (CLIP)", log):
            for batch in batched(image_regions, 16):
                paths = [r.image_path for r in batch]
                vecs = clip_enc.encode_image(paths)
                meta = [
                    {
                        "kind": "image",
                        "uid": r.region_id,
                        "doc_id": r.doc_id,
                        "page": r.page,
                        "region_id": r.region_id,
                        "image_path": str(r.image_path),
                        "text": r.caption,
                        "caption": r.caption,
                    }
                    for r in batch
                ]
                store.clip_image.add(vecs, meta)

    store.save(out_dir)
    log.info("index saved to %s", out_dir)
    return store
