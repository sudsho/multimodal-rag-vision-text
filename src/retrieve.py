"""hybrid retrieval over the multimodal store.

we run three queries per text question:
  1. text-text : sentence-transformer embedding vs text index
  2. image-text: CLIP text embedding vs CLIP-image index
  3. text-image (only when an image is supplied as part of the query)

results are merged with reciprocal rank fusion.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from .config import Config
from .embed import ClipEncoder, TextEncoder
from .store import MultiIndexStore
from .types import RetrievedItem


def reciprocal_rank_fusion(
    rankings: list[list[tuple[float, dict]]], k: int = 60
) -> list[tuple[float, dict]]:
    """merge several ranked lists. uses the standard RRF score."""
    bag: dict[str, float] = defaultdict(float)
    keep: dict[str, dict] = {}
    for ranking in rankings:
        for rank, (_score, meta) in enumerate(ranking):
            key = meta.get("uid") or f"{meta.get('doc_id')}:{meta.get('page')}:{meta.get('chunk_id') or meta.get('region_id')}"
            bag[key] += 1.0 / (k + rank + 1)
            keep[key] = meta
    fused = sorted(bag.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, keep[key]) for key, score in fused]


class HybridRetriever:
    def __init__(self, cfg: Config, store: MultiIndexStore,
                 text_enc: TextEncoder, clip_enc: ClipEncoder):
        self.cfg = cfg
        self.store = store
        self.text_enc = text_enc
        self.clip_enc = clip_enc

    def search(self, query: str, image: Optional[Path] = None) -> list[RetrievedItem]:
        rankings: list[list[tuple[float, dict]]] = []

        # 1. text-text
        qv = self.text_enc.encode([query])
        rankings.append(self.store.text.search(qv, self.cfg.top_k_text)[0])

        # 2. CLIP text -> image
        cv_t = self.clip_enc.encode_text([query])
        rankings.append(self.store.clip_image.search(cv_t, self.cfg.top_k_image)[0])

        # 3. CLIP image -> image (only if user supplied an image)
        if image is not None:
            cv_i = self.clip_enc.encode_image([image])
            rankings.append(self.store.clip_image.search(cv_i, self.cfg.top_k_image)[0])

        merged = reciprocal_rank_fusion(rankings, k=self.cfg.rrf_k)

        items: list[RetrievedItem] = []
        for score, meta in merged:
            kind = meta.get("kind", "text")
            ip = meta.get("image_path")
            items.append(
                RetrievedItem(
                    kind=kind,
                    doc_id=meta.get("doc_id", ""),
                    page=int(meta.get("page", 0)),
                    score=score,
                    text=meta.get("text"),
                    image_path=Path(ip) if ip else None,
                    metadata=meta,
                )
            )
        return items
