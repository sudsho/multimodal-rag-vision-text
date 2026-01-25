from pydantic import ValidationError
import pytest

from src.api.schemas import AskRequest, Citation, SearchRequest, UploadResponse


def test_ask_request_requires_question():
    with pytest.raises(ValidationError):
        AskRequest(question="")


def test_ask_request_top_k_bounds():
    with pytest.raises(ValidationError):
        AskRequest(question="hi", top_k=0)
    with pytest.raises(ValidationError):
        AskRequest(question="hi", top_k=999)


def test_search_request_defaults():
    s = SearchRequest(query="x")
    assert s.top_k == 8
    assert s.image_path is None


def test_citation_serialises():
    c = Citation(kind="text", doc_id="d", page=0, score=0.5, snippet="ok")
    d = c.model_dump()
    assert d["kind"] == "text"
    assert d["score"] == 0.5


def test_upload_response_counts():
    r = UploadResponse(received=2, indexed_text_chunks=10, indexed_images=4)
    assert r.indexed_text_chunks == 10
