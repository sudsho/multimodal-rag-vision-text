"""text + image encoders. CLIP for image, sentence-transformers for prose."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from .config import Config


class TextEncoder:
    """sentence-transformers wrapper. lazy load."""

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self._model = None

    def _load(self):
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.cfg.text_model, device=self.cfg.device)
        return self._model

    def encode(self, texts: list[str]) -> "np.ndarray":
        m = self._load()
        return m.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


class ClipEncoder:
    """open_clip wrapper, exposes encode_image and encode_text in shared space."""

    def __init__(self, cfg: "Config"):
        self.cfg = cfg
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _load(self):
        import open_clip
        import torch  # noqa: F401

        if self._model is None:
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.cfg.clip_model, pretrained=self.cfg.clip_pretrained
            )
            model.eval()
            self._model = model.to(self.cfg.device)
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.cfg.clip_model)
        return self._model

    def encode_image(self, paths: list[Path]) -> "np.ndarray":
        import numpy as np
        import torch
        from PIL import Image

        m = self._load()
        ims = torch.stack([self._preprocess(Image.open(p).convert("RGB")) for p in paths])
        with torch.no_grad():
            f = m.encode_image(ims.to(self.cfg.device))
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)

    def encode_text(self, texts: list[str]) -> "np.ndarray":
        import numpy as np
        import torch

        m = self._load()
        toks = self._tokenizer(texts).to(self.cfg.device)
        with torch.no_grad():
            f = m.encode_text(toks)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.cpu().numpy().astype(np.float32)
