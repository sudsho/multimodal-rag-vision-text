"""OCR fallback for scanned pages and screenshots.

we try the VLM first (cheap captioning prompt) before any tesseract dep.
this keeps the install footprint small.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def caption_image_with_vlm(vlm, image: Path) -> Optional[str]:
    """ask the loaded VLM to describe an image. used for index-time captions."""
    try:
        out = vlm.answer(
            "Describe this figure in 1-2 sentences. mention any visible numbers.",
            context="(no extra context)",
            images=[image],
            max_new_tokens=64,
        )
        return out.text.strip()
    except Exception:
        return None
