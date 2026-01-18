"""image side helpers: detect figure-shaped regions, downscale very large images."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

MAX_SIDE = 1280


def normalize(path: Path) -> Path:
    """downscale an image so the long side is at most MAX_SIDE.
    overwrites the file. returns the same path for convenience.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        m = max(w, h)
        if m > MAX_SIDE:
            scale = MAX_SIDE / m
            im = im.resize((int(w * scale), int(h * scale)))
        im.save(path)
    return path


def crop_box(path: Path, box: tuple[int, int, int, int], dst: Path) -> Path:
    with Image.open(path) as im:
        im = im.convert("RGB").crop(box)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst)
    return dst
