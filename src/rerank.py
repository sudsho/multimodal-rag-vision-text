"""optional cross-encoder reranker on the top text chunks."""
from __future__ import annotations

from typing import Iterable

from .types import RetrievedItem


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        from sentence_transformers import CrossEncoder

        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, items: Iterable[RetrievedItem], top_k: int = 8) -> list[RetrievedItem]:
        items = list(items)
        text_idx = [i for i, it in enumerate(items) if it.text]
        if not text_idx:
            return items[:top_k]
        m = self._load()
        pairs = [(query, items[i].text) for i in text_idx]
        scores = m.predict(pairs)
        for j, i in enumerate(text_idx):
            items[i].score = float(scores[j])
        items.sort(key=lambda x: x.score, reverse=True)
        return items[:top_k]
