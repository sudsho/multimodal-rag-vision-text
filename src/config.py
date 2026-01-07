"""runtime config for the multimodal rag stack."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # paths
    data_dir: Path = Path(os.getenv("MMRAG_DATA_DIR", "data"))
    index_dir: Path = Path(os.getenv("MMRAG_INDEX_DIR", "data/index"))
    cache_dir: Path = Path(os.getenv("MMRAG_CACHE_DIR", ".cache"))

    # text encoder
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_dim: int = 384

    # clip image+text
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    clip_dim: int = 512

    # vlm
    vlm_model: str = "llava-hf/llava-1.5-7b-hf"

    # retrieval
    top_k_text: int = 6
    top_k_image: int = 4
    rrf_k: int = 60

    # device
    device: str = field(default_factory=lambda: os.getenv("MMRAG_DEVICE", "cpu"))


def load_config() -> Config:
    cfg = Config()
    for d in (cfg.data_dir, cfg.index_dir, cfg.cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
