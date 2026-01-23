from src.retrieve import reciprocal_rank_fusion


def _meta(uid: str, kind: str = "text") -> dict:
    return {"uid": uid, "kind": kind, "doc_id": "d", "page": 0}


def test_rrf_merges_two_lists():
    a = [(0.9, _meta("x")), (0.8, _meta("y"))]
    b = [(0.95, _meta("y")), (0.5, _meta("z"))]
    fused = reciprocal_rank_fusion([a, b])
    uids = [m["uid"] for _s, m in fused]
    assert "y" in uids
    assert uids[0] == "y"  # highest cumulative rank wins


def test_rrf_handles_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_constant_is_respected():
    a = [(1.0, _meta("x"))]
    b = [(1.0, _meta("x"))]
    fused = reciprocal_rank_fusion([a, b], k=10)
    # both rank 0, score should be 2 * 1/(10+1)
    assert abs(fused[0][0] - 2 / 11) < 1e-9
