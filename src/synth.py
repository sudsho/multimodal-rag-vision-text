"""tiny synthetic image corpus: coloured shapes on white + captions.

Lets the whole pipeline (ingest -> embed -> index -> retrieve -> answer) run
offline with no downloads. Each image is a single filled shape of a distinct
colour, drawn with Pillow, plus a one-line caption naming colour and shape.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

# (colour name, RGB) x (shape name) pairs. distinct colours keep retrieval
# unambiguous; shapes add a second, geometry-based signal.
_ITEMS = [
    ("red", (220, 30, 30), "triangle"),
    ("green", (30, 170, 60), "circle"),
    ("blue", (40, 80, 220), "square"),
    ("yellow", (235, 200, 30), "star"),
    ("purple", (150, 45, 190), "pentagon"),
    ("orange", (240, 130, 20), "circle"),
]

_SIZE = 224
_BG = (255, 255, 255)


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, rgb: tuple[int, int, int]) -> None:
    m = 28  # margin
    lo, hi = m, _SIZE - m
    cx = cy = _SIZE / 2
    r = (hi - lo) / 2
    if shape == "square":
        draw.rectangle([lo, lo, hi, hi], fill=rgb)
    elif shape == "circle":
        draw.ellipse([lo, lo, hi, hi], fill=rgb)
    elif shape == "triangle":
        draw.polygon([(cx, lo), (lo, hi), (hi, hi)], fill=rgb)
    elif shape == "pentagon":
        pts = [
            (cx + r * math.sin(2 * math.pi * k / 5), cy - r * math.cos(2 * math.pi * k / 5))
            for k in range(5)
        ]
        draw.polygon(pts, fill=rgb)
    elif shape == "star":
        pts = []
        for k in range(10):
            rad = r if k % 2 == 0 else r * 0.4
            ang = math.pi * k / 5 - math.pi / 2
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        draw.polygon(pts, fill=rgb)
    else:
        raise ValueError(f"unknown shape {shape!r}")


def generate(out_dir: Path) -> list[dict]:
    """write the images + a captions.json manifest. returns the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for color_name, rgb, shape in _ITEMS:
        fname = f"{color_name}_{shape}.png"
        fp = out_dir / fname
        img = Image.new("RGB", (_SIZE, _SIZE), _BG)
        _draw_shape(ImageDraw.Draw(img), shape, rgb)
        img.save(fp)
        caption = f"a {color_name} {shape} centered on a white background"
        manifest.append({"file": fname, "caption": caption, "color": color_name, "shape": shape})
    (out_dir / "captions.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_captions(out_dir: Path) -> dict[Path, str]:
    """map absolute image path -> caption from a generated corpus."""
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / "captions.json").read_text())
    return {(out_dir / m["file"]).resolve(): m["caption"] for m in manifest}


if __name__ == "__main__":
    import sys

    d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/synth")
    items = generate(d)
    print(f"wrote {len(items)} images + captions to {d}")
