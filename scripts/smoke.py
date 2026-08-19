"""offline end-to-end smoke for the multimodal RAG stack.

Runs with no downloads and no GPU:
  1. generate a tiny synthetic corpus (coloured-shape PNGs + captions)
  2. ingest + build the FAISS multi-index (numpy fallback if faiss is absent)
  3. text -> image query, assert it returns the right image
  4. image -> text query, surface the matched caption
  5. produce a grounded extractive answer that cites the figure

Exit code is non-zero if any assertion fails.

    python scripts/smoke.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# force the zero-download offline backends for a deterministic smoke
os.environ.setdefault("MMRAG_TEXT_BACKEND", "hash")
os.environ.setdefault("MMRAG_CLIP_BACKEND", "tiny")
os.environ.setdefault("MMRAG_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import synth  # noqa: E402
from src.answer import extractive_answer  # noqa: E402
from src.config import Config  # noqa: E402
from src.embed import ClipEncoder, TextEncoder  # noqa: E402
from src.pipeline import build_index  # noqa: E402
from src.retrieve import HybridRetriever  # noqa: E402
from src.store import MultiIndexStore  # noqa: E402


def main() -> int:
    work = ROOT / "data"
    synth_dir = work / "synth"
    index_dir = work / "index"

    print("== 1. generate synthetic corpus ==")
    manifest = synth.generate(synth_dir)
    for m in manifest:
        print(f"   {m['file']:22s} -> {m['caption']}")
    captions = synth.load_captions(synth_dir)

    print("\n== 2. build multi-index ==")
    cfg = Config(index_dir=index_dir, cache_dir=work / ".cache")
    sources = sorted(synth_dir.glob("*.png"))
    store = build_index(cfg, sources, index_dir, captions=captions)
    print(f"   text/caption index : {store.text.index.ntotal if hasattr(store.text.index,'ntotal') else len(store.text.metadata)} rows"
          f" (backend={store.text.backend})")
    print(f"   clip image index   : {len(store.clip_image.metadata)} rows (backend={store.clip_image.backend})")

    # reload from disk to prove persistence
    store = MultiIndexStore.load(index_dir)
    text_enc = TextEncoder(cfg)
    clip_enc = ClipEncoder(cfg)
    retr = HybridRetriever(cfg, store, text_enc, clip_enc)

    failures = []

    print("\n== 3. text -> image query ==")
    query = "a purple pentagon"
    items = retr.search(query)
    top_img = next((it for it in items if it.metadata.get("kind") == "image"), None)
    got = Path(top_img.image_path).name if top_img else None
    print(f"   query   : {query!r}")
    print(f"   top image hit : {got}")
    if got != "purple_pentagon.png":
        failures.append(f"text->image expected purple_pentagon.png, got {got}")

    query2 = "a blue square"
    items2 = retr.search(query2)
    top_img2 = next((it for it in items2 if it.metadata.get("kind") == "image"), None)
    got2 = Path(top_img2.image_path).name if top_img2 else None
    print(f"   query   : {query2!r}")
    print(f"   top image hit : {got2}")
    if got2 != "blue_square.png":
        failures.append(f"text->image expected blue_square.png, got {got2}")

    print("\n== 4. image -> text query ==")
    probe = synth_dir / "red_triangle.png"
    items3 = retr.search("what shape is this?", image=probe)
    matched_caption = None
    for it in items3:
        if it.text:
            matched_caption = it.text
            break
    print(f"   probe image : {probe.name}")
    print(f"   matched caption : {matched_caption!r}")
    if not matched_caption or "red" not in matched_caption:
        failures.append(f"image->text did not surface the red-triangle caption (got {matched_caption!r})")

    print("\n== 5. grounded extractive answer ==")
    ans = extractive_answer("what does the figure show?", items3)
    print(f"   answer      : {ans.text}")
    print(f"   cited image : {Path(ans.cited_image).name if ans.cited_image else None}")
    if not ans.cited_image or Path(ans.cited_image).name != "red_triangle.png":
        failures.append(f"extractive answer did not cite red_triangle.png (got {ans.cited_image})")

    print("\n== result ==")
    if failures:
        for f in failures:
            print(f"   FAIL: {f}")
        return 1
    print("   OK: text->image, image->text, and grounded citation all verified offline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
