"""mine (image, caption) pairs from indexed pdfs.

heuristic: for each extracted figure, take the closest text chunk on the same
page that contains "figure", "fig.", or "table" as the caption. write a jsonl
suitable for the CLIP adapter trainer.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.config import load_config
from src.store import MultiIndexStore

CAPTION_HINT = re.compile(r"\b(figure|fig\.?|table)\s+\d+", re.IGNORECASE)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    cfg = load_config()
    store = MultiIndexStore.load(cfg.index_dir)

    by_page = {}
    for m in store.text.metadata:
        by_page.setdefault((m["doc_id"], m["page"]), []).append(m)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for img in store.clip_image.metadata:
            page_key = (img["doc_id"], img["page"])
            candidates = [t for t in by_page.get(page_key, []) if CAPTION_HINT.search(t["text"])]
            if not candidates:
                continue
            cap = sorted(candidates, key=lambda t: len(t["text"]))[0]["text"]
            fh.write(json.dumps({"image": img["image_path"], "caption": cap[:300]}) + "\n")
            n += 1
    print(f"wrote {n} pairs to {args.out}")


if __name__ == "__main__":
    main()
