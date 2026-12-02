"""Tests for smart-context duplicate removal."""

from langchain_core.documents import Document

import gpt_researcher.context.noduplicate as noduplicate


def _document(text, source):
    return Document(page_content=text, metadata={"source": source})


def test_lexical_fallback_removes_duplicate_and_keeps_first_source(monkeypatch):
    monkeypatch.setattr(noduplicate, "_get_semantic_model", lambda: None)
    documents = [
        _document("Deepfakes can cause serious harm on social media.", "source-1"),
        _document("Deepfakes can cause serious harm on social media.", "source-2"),
        _document("Machine learning supports fraud detection.", "source-3"),
    ]

    result = noduplicate.remove_duplicate_passages(documents)

    assert [document.metadata["source"] for document in result] == [
        "source-1",
        "source-3",
    ]


def test_empty_passages_are_ignored(monkeypatch):
    monkeypatch.setattr(noduplicate, "_get_semantic_model", lambda: None)
    documents = [
        _document("", "empty"),
        _document("   ", "spaces"),
        _document("Useful evidence remains available.", "usable"),
    ]

    result = noduplicate.remove_duplicate_passages(documents)

    assert [document.metadata["source"] for document in result] == ["usable"]


def test_semantic_model_is_used_when_available(monkeypatch):
    class FakeModel:
        def encode(self, texts, **kwargs):
            assert kwargs == {
                "normalize_embeddings": True,
                "show_progress_bar": False,
            }
            assert len(texts) == 3
            return ([1.0, 0.0], [1.0, 0.0], [0.0, 1.0])

    monkeypatch.setattr(noduplicate, "_get_semantic_model", lambda: FakeModel())
    documents = [
        _document("First description of the same event.", "source-1"),
        _document("Different wording for that event.", "source-2"),
        _document("Evidence about an unrelated subject.", "source-3"),
    ]

    result = noduplicate.remove_duplicate_passages(documents)

    assert [document.metadata["source"] for document in result] == [
        "source-1",
        "source-3",
    ]
