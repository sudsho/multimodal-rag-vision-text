"""multi-index store. one index per modality.

text-text:   query text -> text chunks
image-text:  query text via CLIP -> images
text-image:  query image via CLIP -> images and text-projected

Uses FAISS when it is installed. When it is not (offline smoke / minimal env)
it falls back to a small numpy brute-force inner-product index with the same
add / search / save / load surface, so the whole pipeline runs with no extra
native deps.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _has_faiss() -> bool:
    try:
        import faiss  # noqa: F401

        return True
    except Exception:
        return False


class _NumpyFlatIndex:
    """brute-force inner-product / L2 index. drop-in for a FAISS flat index."""

    def __init__(self, dim: int, metric: str = "ip"):
        self.dim = dim
        self.metric = metric
        self._vecs = np.zeros((0, dim), dtype=np.float32)

    def add(self, vecs: np.ndarray) -> None:
        self._vecs = np.concatenate([self._vecs, vecs.astype(np.float32)], axis=0)

    def search(self, q: np.ndarray, k: int):
        q = q.astype(np.float32)
        n = self._vecs.shape[0]
        if n == 0:
            empty_i = -np.ones((q.shape[0], k), dtype=np.int64)
            empty_d = np.zeros((q.shape[0], k), dtype=np.float32)
            return empty_d, empty_i
        if self.metric == "ip":
            sims = q @ self._vecs.T
        else:  # l2 -> negative squared distance so "higher is better" holds
            sims = -(
                (q**2).sum(1, keepdims=True)
                - 2.0 * (q @ self._vecs.T)
                + (self._vecs**2).sum(1)[None, :]
            )
        kk = min(k, n)
        idx = np.argsort(-sims, axis=1)[:, :kk]
        D = np.take_along_axis(sims, idx, axis=1)
        if kk < k:  # pad to width k with -1 sentinels, like faiss
            pad_i = -np.ones((q.shape[0], k - kk), dtype=np.int64)
            pad_d = np.zeros((q.shape[0], k - kk), dtype=np.float32)
            idx = np.concatenate([idx, pad_i], axis=1)
            D = np.concatenate([D, pad_d], axis=1)
        return D.astype(np.float32), idx.astype(np.int64)

    @property
    def ntotal(self) -> int:
        return int(self._vecs.shape[0])

    def save_vectors(self, path: Path) -> None:
        np.save(path, self._vecs)

    @classmethod
    def load_vectors(cls, dim: int, metric: str, path: Path) -> "_NumpyFlatIndex":
        obj = cls(dim, metric)
        obj._vecs = np.load(path).astype(np.float32)
        return obj


class FaissIndex:
    """thin wrapper. backend is faiss if present, else a numpy flat index."""

    def __init__(self, dim: int, metric: str = "ip"):
        self.dim = dim
        self.metric = metric
        self.backend = "faiss" if _has_faiss() else "numpy"
        self.index = self._new_index(dim, metric)
        self.metadata: list[dict] = []

    def _new_index(self, dim: int, metric: str):
        if self.backend == "faiss":
            import faiss

            if metric == "ip":
                return faiss.IndexFlatIP(dim)
            if metric == "l2":
                return faiss.IndexFlatL2(dim)
            raise ValueError(f"unknown metric {metric!r}")
        return _NumpyFlatIndex(dim, metric)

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
        dir_.mkdir(parents=True, exist_ok=True)
        if self.backend == "faiss":
            import faiss

            faiss.write_index(self.index, str(dir_ / "vectors.faiss"))
        else:
            self.index.save_vectors(dir_ / "vectors.npy")
        (dir_ / "meta.json").write_text(json.dumps(self.metadata))
        (dir_ / "header.json").write_text(
            json.dumps({"dim": self.dim, "metric": self.metric, "backend": self.backend})
        )

    @classmethod
    def load(cls, dir_: Path) -> "FaissIndex":
        header = json.loads((dir_ / "header.json").read_text())
        obj = cls.__new__(cls)
        obj.dim = header["dim"]
        obj.metric = header["metric"]
        # honour whatever backend is available now, but read the file we wrote
        saved_backend = header.get("backend", "faiss")
        obj.metadata = json.loads((dir_ / "meta.json").read_text())
        if saved_backend == "faiss" and _has_faiss():
            import faiss

            obj.backend = "faiss"
            obj.index = faiss.read_index(str(dir_ / "vectors.faiss"))
        else:
            obj.backend = "numpy"
            obj.index = _NumpyFlatIndex.load_vectors(
                obj.dim, obj.metric, dir_ / "vectors.npy"
            )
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
