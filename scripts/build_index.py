"""build the multimodal index from a directory of pdfs/images.

example:
    python scripts/build_index.py --src data/raw --out data/index
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.pipeline import build_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config()
    out = Path(args.out) if args.out else cfg.index_dir
    src = Path(args.src)
    sources = [
        p for p in src.rglob("*")
        if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
    ]
    if not sources:
        raise SystemExit(f"no pdfs/images in {src}")
    build_index(cfg, sources, out)


if __name__ == "__main__":
    main()
