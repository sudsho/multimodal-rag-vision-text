"""end-to-end offline smoke: synthetic images -> index -> retrieve -> answer.

Runs with the zero-download fallback backends (hashing text encoder + tiny
colour/shape CLIP + numpy index), so it needs no GPU, no network, no weights.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("MMRAG_TEXT_BACKEND", "hash")
os.environ.setdefault("MMRAG_CLIP_BACKEND", "tiny")
os.environ.setdefault("MMRAG_DEVICE", "cpu")

from src import synth  # noqa: E402
from src.answer import extractive_answer  # noqa: E402
from src.config import Config  # noqa: E402
from src.embed import ClipEncoder, TextEncoder  # noqa: E402
from src.pipeline import build_index  # noqa: E402
from src.retrieve import HybridRetriever, reciprocal_rank_fusion  # noqa: E402
from src.store import MultiIndexStore  # noqa: E402


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    d = tmp_path_factory.mktemp("mmrag")
    synth_dir = d / "synth"
    index_dir = d / "index"
    synth.generate(synth_dir)
    captions = synth.load_captions(synth_dir)
    cfg = Config(index_dir=index_dir, cache_dir=d / ".cache")
    sources = sorted(synth_dir.glob("*.png"))
    build_index(cfg, sources, index_dir, captions=captions)
    store = MultiIndexStore.load(index_dir)
    return cfg, synth_dir, HybridRetriever(cfg, store, TextEncoder(cfg), ClipEncoder(cfg))


def test_text_to_image_returns_right_image(retriever):
    _cfg, _synth, retr = retriever
    for query, expect in [("a purple pentagon", "purple_pentagon.png"),
                          ("a blue square", "blue_square.png"),
                          ("a green circle", "green_circle.png")]:
        items = retr.search(query)
        top_img = next((it for it in items if it.metadata.get("kind") == "image"), None)
        assert top_img is not None
        assert Path(top_img.image_path).name == expect, (query, top_img.image_path)


def test_image_to_text_surfaces_caption(retriever):
    _cfg, synth_dir, retr = retriever
    items = retr.search("what is this?", image=synth_dir / "red_triangle.png")
    caption = next((it.text for it in items if it.text), None)
    assert caption is not None
    assert "red" in caption and "triangle" in caption


def test_grounded_extractive_answer_cites_figure(retriever):
    _cfg, synth_dir, retr = retriever
    items = retr.search("describe the figure", image=synth_dir / "blue_square.png")
    ans = extractive_answer("describe the figure", items)
    assert ans.cited_image is not None
    assert Path(ans.cited_image).name == "blue_square.png"
    assert "blue" in ans.text


def test_extractive_answer_empty():
    ans = extractive_answer("q", [])
    assert ans.text == "not in the documents"
    assert ans.cited_image is None


def test_weighted_rrf_lets_a_channel_win():
    r_text = [(0.9, {"uid": "x"})]
    r_img = [(0.9, {"uid": "y"})]
    # equal weights -> tie broken by insertion; boosted image channel -> y wins
    fused = reciprocal_rank_fusion([r_text, r_img], weights=[1.0, 5.0])
    assert fused[0][1]["uid"] == "y"
