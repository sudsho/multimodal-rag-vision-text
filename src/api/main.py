"""FastAPI gateway. /ask, /search, /upload."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile

from ..config import load_config
from ..embed import ClipEncoder, TextEncoder
from ..pipeline import build_index
from ..retrieve import HybridRetriever
from ..store import MultiIndexStore
from ..vlm import ExtractiveVLM, LlavaVLM
from .schemas import (
    AskRequest,
    AskResponse,
    Citation,
    SearchRequest,
    SearchResponse,
    UploadResponse,
)

app = FastAPI(title="multimodal-rag-vision-text", version="0.1.0")

cfg = load_config()
text_enc = TextEncoder(cfg)
clip_enc = ClipEncoder(cfg)
# LLaVA needs a GPU. Default to the extractive CPU answerer; opt into LLaVA with
# MMRAG_VLM_BACKEND=llava on a GPU box.
_vlm_backend = os.getenv("MMRAG_VLM_BACKEND", "extractive" if cfg.device == "cpu" else "llava")
vlm = LlavaVLM(cfg) if _vlm_backend == "llava" else ExtractiveVLM(cfg)
_store: MultiIndexStore | None = None
_retriever: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _store, _retriever
    if _retriever is None:
        if not (cfg.index_dir / "text" / "header.json").exists():
            raise HTTPException(409, "index not built. POST /upload first.")
        _store = MultiIndexStore.load(cfg.index_dir)
        _retriever = HybridRetriever(cfg, _store, text_enc, clip_enc)
    return _retriever


@app.get("/health")
def health() -> dict:
    indexed = (cfg.index_dir / "text" / "header.json").exists()
    return {
        "ok": True,
        "version": "0.1.0",
        "device": cfg.device,
        "index_ready": indexed,
    }


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    r = _get_retriever()
    image = Path(req.image_path) if req.image_path else None
    items = r.search(req.query, image=image)[: req.top_k]
    return SearchResponse(
        items=[
            Citation(
                kind=i.kind,
                doc_id=i.doc_id,
                page=i.page,
                score=i.score,
                snippet=(i.text[:240] if i.text else None),
                image_path=str(i.image_path) if i.image_path else None,
            )
            for i in items
        ]
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    r = _get_retriever()
    t0 = time.perf_counter()
    image = Path(req.image_path) if req.image_path else None
    items = r.search(req.question, image=image)[: req.top_k]

    context = "\n---\n".join(
        f"[{it.doc_id} p{it.page}] {it.text}" for it in items if it.text
    ) or "(no textual context available)"
    images = [it.image_path for it in items if it.image_path]
    if image is not None:
        images = [image] + images

    out = vlm.answer(req.question, context=context, images=images[:4])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return AskResponse(
        answer=out.text,
        citations=[
            Citation(
                kind=i.kind,
                doc_id=i.doc_id,
                page=i.page,
                score=i.score,
                snippet=(i.text[:240] if i.text else None),
                image_path=str(i.image_path) if i.image_path else None,
            )
            for i in items
        ],
        latency_ms=latency_ms,
    )


@app.post("/upload", response_model=UploadResponse)
def upload(files: List[UploadFile] = File(...)) -> UploadResponse:
    raw_dir = cfg.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for f in files:
        target = raw_dir / Path(f.filename or "uploaded.bin").name
        with target.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(target)

    store = build_index(cfg, saved, cfg.index_dir)
    global _store, _retriever
    _store = store
    _retriever = None  # force reload on next request
    return UploadResponse(
        received=len(saved),
        indexed_text_chunks=len(store.text.metadata),
        indexed_images=len(store.clip_image.metadata),
    )
