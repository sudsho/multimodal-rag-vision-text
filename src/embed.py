"""text + image encoders.

Production path:
  - text : sentence-transformers (all-MiniLM-L6-v2)
  - image: open_clip CLIP (ViT-B-32) in a shared image/text space

Offline path (no network, no model download, CPU only):
  - text : a deterministic hashing bag-of-words encoder
  - image: a tiny CLIP-ish encoder that reads colour + shape geometry straight
           from the pixels and maps both images and captions into one space.

The backend is chosen from env vars so the same code runs a real ViT-B-32 or a
zero-download smoke:
  MMRAG_TEXT_BACKEND = auto | st | hash        (default auto)
  MMRAG_CLIP_BACKEND = auto | open_clip | tiny (default auto)
"auto" tries the real library and quietly falls back if it is missing or cannot
load offline.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import Config


# ----------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------
_TOK = re.compile(r"[a-z0-9]+")


def _hash_embed(texts: list[str], dim: int) -> np.ndarray:
    """deterministic bag-of-words hashing embedding, L2 normalised.

    Each token lands in two independent buckets (double hashing). A genuine
    shared token then contributes weight 2 to the true document while a stray
    single-bucket collision contributes at most 1, so real matches dominate.
    """
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for r, t in enumerate(texts):
        for tok in _TOK.findall((t or "").lower()):
            out[r, _stable_hash("a:" + tok) % dim] += 1.0
            out[r, _stable_hash("b:" + tok) % dim] += 1.0
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return out / norms


def _stable_hash(s: str) -> int:
    import hashlib

    return int.from_bytes(hashlib.md5(s.encode("utf-8")).digest()[:8], "big")


class TextEncoder:
    """sentence-transformers wrapper with a hashing fallback."""

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self._model = None
        backend = os.getenv("MMRAG_TEXT_BACKEND", "auto")
        self.backend = backend
        self.dim = cfg.text_dim

    def _load(self):
        if self.backend == "hash":
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.cfg.text_model, device=self.cfg.device)
            self.dim = self._model.get_sentence_embedding_dimension()
            self.backend = "st"
        except Exception:
            self.backend = "hash"
            self._model = None
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        m = self._load()
        if self.backend == "st" and m is not None:
            return m.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return _hash_embed(texts, self.dim)


# ----------------------------------------------------------------------------
# clip (image + text in a shared space)
# ----------------------------------------------------------------------------
# palette + shape vocabulary the tiny encoder aligns on. colours are the primary
# key (read reliably from pixels); shape is a secondary geometric cue.
_PALETTE = {
    "red": (220, 30, 30),
    "green": (30, 170, 60),
    "blue": (40, 80, 220),
    "yellow": (235, 200, 30),
    "purple": (150, 45, 190),
    "orange": (240, 130, 20),
    "cyan": (30, 200, 210),
    "magenta": (220, 40, 160),
}
# expected filled-area / bounding-box ratio per shape (geometry, not learned)
_SHAPE_FILL = {
    "square": 1.00,
    "circle": 0.785,
    "pentagon": 0.66,
    "triangle": 0.50,
    "star": 0.35,
}
_COLOR_NAMES = list(_PALETTE)
_SHAPE_NAMES = list(_SHAPE_FILL)
TINY_CLIP_DIM = len(_COLOR_NAMES) + len(_SHAPE_NAMES)

_COLOR_W = 3.0  # colour dominates the shared space
_SHAPE_W = 1.0


def _softmax_neg(dists: np.ndarray, temp: float) -> np.ndarray:
    z = np.exp(-dists / temp)
    s = z.sum()
    return z / s if s > 0 else z


def _tiny_vec(color_scores: np.ndarray, shape_scores: np.ndarray) -> np.ndarray:
    v = np.concatenate([_COLOR_W * color_scores, _SHAPE_W * shape_scores]).astype(np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _tiny_encode_text(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), TINY_CLIP_DIM), dtype=np.float32)
    for r, t in enumerate(texts):
        toks = set(_TOK.findall((t or "").lower()))
        c = np.array([1.0 if name in toks else 0.0 for name in _COLOR_NAMES], dtype=np.float32)
        s = np.array([1.0 if name in toks else 0.0 for name in _SHAPE_NAMES], dtype=np.float32)
        if c.sum() == 0:
            c[:] = 1.0 / len(c)
        if s.sum() == 0:
            s[:] = 1.0 / len(s)
        c = c / c.sum()
        s = s / s.sum()
        out[r] = _tiny_vec(c, s)
    return out


def _tiny_encode_image(paths: list[Path]) -> np.ndarray:
    from PIL import Image

    out = np.zeros((len(paths), TINY_CLIP_DIM), dtype=np.float32)
    palette = np.array([_PALETTE[n] for n in _COLOR_NAMES], dtype=np.float32)
    fills = np.array([_SHAPE_FILL[n] for n in _SHAPE_NAMES], dtype=np.float32)
    for r, p in enumerate(paths):
        im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        flat = im.reshape(-1, 3)
        # foreground = pixels that are not near-white background
        nonwhite = flat[flat.min(axis=1) < 235]
        if nonwhite.shape[0] == 0:
            nonwhite = flat
        mean_rgb = nonwhite.mean(axis=0)
        cdist = np.linalg.norm(palette - mean_rgb[None, :], axis=1)
        color_scores = _softmax_neg(cdist, temp=60.0)
        # shape cue: filled fraction of the tight bounding box of foreground
        mask = flat.min(axis=1) < 235
        fill_ratio = float(mask.mean() and _bbox_fill(mask, im.shape[:2]))
        sdist = np.abs(fills - fill_ratio)
        shape_scores = _softmax_neg(sdist, temp=0.15)
        out[r] = _tiny_vec(color_scores, shape_scores)
    return out


def _bbox_fill(mask_flat: np.ndarray, hw: tuple[int, int]) -> float:
    h, w = hw
    mask = mask_flat.reshape(h, w)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0.0
    bh = (ys.max() - ys.min() + 1)
    bw = (xs.max() - xs.min() + 1)
    area = bh * bw
    return float(mask.sum()) / float(area) if area else 0.0


class ClipEncoder:
    """open_clip wrapper with a tiny colour+shape fallback (shared space)."""

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self.backend = os.getenv("MMRAG_CLIP_BACKEND", "auto")
        self.dim = cfg.clip_dim if self.backend != "tiny" else TINY_CLIP_DIM

    def _load(self):
        if self.backend == "tiny":
            self.dim = TINY_CLIP_DIM
            return None
        if self._model is not None:
            return self._model
        try:
            import open_clip
            import torch  # noqa: F401

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.cfg.clip_model, pretrained=self.cfg.clip_pretrained
            )
            model.eval()
            self._model = model.to(self.cfg.device)
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.cfg.clip_model)
            self.backend = "open_clip"
            self.dim = self.cfg.clip_dim
        except Exception:
            self.backend = "tiny"
            self.dim = TINY_CLIP_DIM
            self._model = None
        return self._model

    def encode_image(self, paths: list[Path]) -> np.ndarray:
        m = self._load()
        if self.backend == "open_clip" and m is not None:
            import torch
            from PIL import Image

            ims = torch.stack([self._preprocess(Image.open(p).convert("RGB")) for p in paths])
            with torch.no_grad():
                f = m.encode_image(ims.to(self.cfg.device))
                f = f / f.norm(dim=-1, keepdim=True)
            return f.cpu().numpy().astype(np.float32)
        return _tiny_encode_image([Path(p) for p in paths])

    def encode_text(self, texts: list[str]) -> np.ndarray:
        m = self._load()
        if self.backend == "open_clip" and m is not None:
            import torch

            toks = self._tokenizer(texts).to(self.cfg.device)
            with torch.no_grad():
                f = m.encode_text(toks)
                f = f / f.norm(dim=-1, keepdim=True)
            return f.cpu().numpy().astype(np.float32)
        return _tiny_encode_text(texts)
