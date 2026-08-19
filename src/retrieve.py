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

from .config import Config
from .embed import ClipEncoder, TextEncoder
from .store import MultiIndexStore
from .types import RetrievedItem


def reciprocal_rank_fusion(
    rankings: list[list[tuple[float, dict]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[float, dict]]:
    """merge several ranked lists. uses the standard RRF score.

    ``weights`` optionally scales each ranking's contribution, e.g. to let a
    visual image->image match outweigh the text channels on an image query.
    """
    bag: dict[str, float] = defaultdict(float)
    keep: dict[str, dict] = {}
    for i, ranking in enumerate(rankings):
        w = weights[i] if weights is not None and i < len(weights) else 1.0
        for rank, (_score, meta) in enumerate(ranking):
            key = meta.get("uid") or f"{meta.get('doc_id')}:{meta.get('page')}:{meta.get('chunk_id') or meta.get('region_id')}"
            bag[key] += w / (k + rank + 1)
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

    # weight of the raw visual-similarity term when an image query is present.
    # the image->image channel has a meaningful score (self-match ~1.0) so we
    # blend it in directly rather than by rank, which lets it dominate the noisy
    # rank-fusion of the text channels for a genuine visual match.
    IMAGE_SCORE_WEIGHT = 1.0

    def _key(self, meta: dict) -> str:
        return meta.get("uid") or (
            f"{meta.get('doc_id')}:{meta.get('page')}:"
            f"{meta.get('chunk_id') or meta.get('region_id')}"
        )

    def search(self, query: str, image: Optional[Path] = None) -> list[RetrievedItem]:
        # text-derived channels are fused by reciprocal rank.
        qv = self.text_enc.encode([query])
        text_rank = self.store.text.search(qv, self.cfg.top_k_text)[0]
        cv_t = self.clip_enc.encode_text([query])
        clip_text_rank = self.store.clip_image.search(cv_t, self.cfg.top_k_image)[0]

        fused = reciprocal_rank_fusion([text_rank, clip_text_rank], k=self.cfg.rrf_k)
        bag: dict[str, float] = {self._key(m): s for s, m in fused}
        keep: dict[str, dict] = {self._key(m): m for _s, m in fused}

        # image->image channel: add the actual similarity score (not just rank).
        if image is not None:
            cv_i = self.clip_enc.encode_image([image])
            img_rank = self.store.clip_image.search(cv_i, self.cfg.top_k_image)[0]
            for sim, meta in img_rank:
                k = self._key(meta)
                bag[k] = bag.get(k, 0.0) + self.IMAGE_SCORE_WEIGHT * max(sim, 0.0)
                keep[k] = meta

        merged = sorted(bag.items(), key=lambda kv: kv[1], reverse=True)

        items: list[RetrievedItem] = []
        for key, score in merged:
            meta = keep[key]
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
