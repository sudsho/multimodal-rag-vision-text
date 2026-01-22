from src.ingest import _chunk_text


def test_chunk_text_handles_empty():
    assert _chunk_text("") == []
    assert _chunk_text("   \n  ") == []


def test_chunk_text_short_passes_through():
    out = _chunk_text("hello world")
    assert out == ["hello world"]


def test_chunk_text_overlap_within_bounds():
    s = "a" * 2500
    out = _chunk_text(s, max_chars=800, overlap=100)
    assert all(len(c) <= 800 for c in out)
    assert "".join(out).count("a") >= 2500  # nothing dropped


def test_chunk_text_no_infinite_loop_on_tiny_overlap():
    s = "x" * 1000
    out = _chunk_text(s, max_chars=200, overlap=10)
    assert len(out) >= 5
