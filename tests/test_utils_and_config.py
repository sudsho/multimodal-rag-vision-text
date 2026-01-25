import os
from pathlib import Path

from src.config import Config, load_config
from src.utils import batched, timer


def test_batched_chunks():
    out = list(batched(range(10), 3))
    assert [len(b) for b in out] == [3, 3, 3, 1]


def test_timer_does_not_raise():
    with timer("noop"):
        sum(range(100))


def test_config_dirs_created(tmp_path, monkeypatch):
    monkeypatch.setenv("MMRAG_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("MMRAG_INDEX_DIR", str(tmp_path / "ix"))
    monkeypatch.setenv("MMRAG_CACHE_DIR", str(tmp_path / "c"))
    cfg = load_config()
    assert cfg.data_dir.exists()
    assert cfg.index_dir.exists()
    assert cfg.cache_dir.exists()


def test_config_default_dims():
    cfg = Config()
    assert cfg.text_dim == 384
    assert cfg.clip_dim == 512
