"""end-to-end pipeline: ingest -> embed -> store."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .embed import ClipEncoder, TextEncoder
from .ingest import ingest_image, ingest_pdf
from .store import MultiIndexStore
from .types import ImageRegion, TextChunk
from .utils import batched, get_logger, timer

log = get_logger("mmrag.pipeline")


def build_index(cfg: Config, sources: list[Path], out_dir: Path) -> MultiIndexStore:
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
            image_regions.append(ingest_image(src))
        else:
            log.warning("skip unsupported source: %s", src)

    log.info("ingested %d text chunks, %d image regions", len(text_chunks), len(image_regions))

    text_enc = TextEncoder(cfg)
    clip_enc = ClipEncoder(cfg)
    store = MultiIndexStore(text_dim=cfg.text_dim, clip_dim=cfg.clip_dim)

    if text_chunks:
        with timer("embed text", log):
            for batch in batched(text_chunks, 64):
                vecs = text_enc.encode([c.text for c in batch])
                meta = [
                    {
                        "kind": "text",
                        "uid": c.chunk_id,
                        "doc_id": c.doc_id,
                        "page": c.page,
                        "chunk_id": c.chunk_id,
                        "text": c.text,
                    }
                    for c in batch
                ]
                store.text.add(vecs, meta)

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
                    }
                    for r in batch
                ]
                store.clip_image.add(vecs, meta)

    store.save(out_dir)
    log.info("index saved to %s", out_dir)
    return store
