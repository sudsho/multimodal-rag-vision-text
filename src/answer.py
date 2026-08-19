"""grounded extractive answering.

LLaVA generation needs a GPU. For the offline/CPU path we do not synthesise
free text: we return the top retrieved caption / passage verbatim together with
the image it is grounded in. That keeps every answer traceable to a source and
needs no model weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .types import RetrievedItem


@dataclass
class ExtractiveAnswer:
    text: str
    cited_image: Optional[str] = None
    cited_doc: Optional[str] = None
    cited_page: Optional[int] = None
    used_images: list[str] = field(default_factory=list)


def extractive_answer(question: str, items: list[RetrievedItem]) -> ExtractiveAnswer:
    """pick the best grounded snippet + the image it belongs to."""
    if not items:
        return ExtractiveAnswer(text="not in the documents")

    # best text/caption bearing item drives the answer
    text_item = next((it for it in items if it.text), None)
    # best image citation: prefer the image linked to that text, else first image
    cited_image = None
    if text_item is not None:
        cited_image = text_item.metadata.get("image_path")
    if cited_image is None:
        img_item = next((it for it in items if it.image_path), None)
        if img_item is not None:
            cited_image = str(img_item.image_path)

    used_images = []
    for it in items:
        ip = it.metadata.get("image_path") or (str(it.image_path) if it.image_path else None)
        if ip and ip not in used_images:
            used_images.append(ip)

    if text_item is None:
        return ExtractiveAnswer(
            text="(retrieved an image with no caption)",
            cited_image=cited_image,
            used_images=used_images,
        )

    snippet = text_item.text.strip()
    cite = f"[{text_item.doc_id} p{text_item.page}]"
    img_tag = f" (see figure: {Path(cited_image).name})" if cited_image else ""
    answer = f"{snippet} {cite}{img_tag}"
    return ExtractiveAnswer(
        text=answer,
        cited_image=cited_image,
        cited_doc=text_item.doc_id,
        cited_page=text_item.page,
        used_images=used_images[:4],
    )
