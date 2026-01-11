"""FAISS-backed multi-index store. one index per modality.

text-text:   query text -> text chunks
image-text:  query text via CLIP -> images
text-image:  query image via CLIP -> images and text-projected
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np


class FaissIndex:
    """thin wrapper so we don't pickle faiss objects directly."""

    def __init__(self, dim: int, metric: str = "ip"):
        import faiss

        self.dim = dim
        self.metric = metric
        if metric == "ip":
            self.index = faiss.IndexFlatIP(dim)
        elif metric == "l2":
            self.index = faiss.IndexFlatL2(dim)
        else:
            raise ValueError(f"unknown metric {metric!r}")
        self.metadata: list[dict] = []

    def add(self, vecs: np.ndarray, meta: list[dict]) -> None:
        assert vecs.shape[0] == len(meta)
        assert vecs.shape[1] == self.dim
        self.index.add(vecs.astype(np.float32))
        self.metadata.extend(meta)

    def search(self, q: np.ndarray, k: int) -> list[list[tuple[float, dict]]]:
        if q.ndim == 1:
            q = q[None, :]
        D, I = self.index.search(q.astype(np.float32), k)
        out = []
        for row_d, row_i in zip(D, I):
            row = []
            for s, idx in zip(row_d, row_i):
                if idx == -1:
                    continue
                row.append((float(s), self.metadata[idx]))
            out.append(row)
        return out

    def save(self, dir_: Path) -> None:
        import faiss

        dir_.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_ / "vectors.faiss"))
        (dir_ / "meta.json").write_text(json.dumps(self.metadata))
        (dir_ / "header.json").write_text(json.dumps({"dim": self.dim, "metric": self.metric}))

    @classmethod
    def load(cls, dir_: Path) -> "FaissIndex":
        import faiss

        header = json.loads((dir_ / "header.json").read_text())
        obj = cls.__new__(cls)
        obj.dim = header["dim"]
        obj.metric = header["metric"]
        obj.index = faiss.read_index(str(dir_ / "vectors.faiss"))
        obj.metadata = json.loads((dir_ / "meta.json").read_text())
        return obj


class MultiIndexStore:
    """holds the three indexes used by the retrieval layer."""

    def __init__(self, text_dim: int, clip_dim: int):
        self.text = FaissIndex(text_dim)
        self.clip_image = FaissIndex(clip_dim)
        self.clip_text = FaissIndex(clip_dim)

    def save(self, dir_: Path) -> None:
        self.text.save(dir_ / "text")
        self.clip_image.save(dir_ / "clip_image")
        self.clip_text.save(dir_ / "clip_text")

    @classmethod
    def load(cls, dir_: Path) -> "MultiIndexStore":
        obj = cls.__new__(cls)
        obj.text = FaissIndex.load(dir_ / "text")
        obj.clip_image = FaissIndex.load(dir_ / "clip_image")
        obj.clip_text = FaissIndex.load(dir_ / "clip_text")
        return obj
