from src.query_rewrite import expand


def test_expand_returns_at_least_query():
    out = expand("what is the loss?")
    assert "what is the loss?" in out


def test_expand_normalises_fig():
    out = expand("see fig 3")
    assert any("figure 3" in q for q in out)


def test_expand_normalises_table():
    out = expand("look at tab. 2")
    assert any("table 2" in q for q in out)


def test_expand_dedups():
    out = expand("hello")
    assert len(out) == len(set(out))
