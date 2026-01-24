import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

from src.store import FaissIndex, MultiIndexStore  # noqa: E402


def test_faiss_index_add_and_search(tmp_path):
    idx = FaissIndex(dim=4)
    vecs = np.eye(4, dtype="float32")
    meta = [{"uid": str(i), "doc_id": "d", "page": i} for i in range(4)]
    idx.add(vecs, meta)
    res = idx.search(vecs[:1], k=2)[0]
    assert res[0][1]["uid"] == "0"
    assert len(res) == 2


def test_multi_index_save_load(tmp_path):
    s = MultiIndexStore(text_dim=3, clip_dim=3)
    s.text.add(np.array([[1, 0, 0]], dtype="float32"), [{"uid": "t", "doc_id": "d", "page": 0, "text": "hi"}])
    s.clip_image.add(np.array([[0, 1, 0]], dtype="float32"), [{"uid": "i", "doc_id": "d", "page": 0, "image_path": "/x.png"}])
    s.clip_text.add(np.array([[0, 0, 1]], dtype="float32"), [{"uid": "ct", "doc_id": "d", "page": 0}])
    s.save(tmp_path)
    s2 = MultiIndexStore.load(tmp_path)
    assert s2.text.metadata[0]["text"] == "hi"
    assert s2.clip_image.metadata[0]["image_path"] == "/x.png"
