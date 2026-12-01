"""Source formatting, answer cleanup, and RAG orchestration."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from docuschat import rag
from docuschat.documents import format_docs_with_metadata
from docuschat.rag import (
    clean_answer,
    condense_question,
    format_sources_for_display,
    generate_answer,
)


def test_format_docs_with_metadata_includes_headers():
    docs = [
        Document(
            page_content="Hello",
            metadata={
                "filename": "a.pdf",
                "page_number": 2,
                "file_type": "PDF",
                "chunk_index": 0,
                "total_chunks": 1,
            },
        )
    ]
    context, sources = format_docs_with_metadata(docs)

    assert "File: a.pdf" in context
    assert "Page: 2" in context
    assert sources[0]["content"] == "Hello"
    assert sources[0]["metadata"]["filename"] == "a.pdf"


def test_format_sources_groups_by_file():
    sources = [
        {
            "chunk_number": 1,
            "content": "a1",
            "metadata": {"filename": "a.pdf", "file_type": "PDF", "page_number": 1},
        },
        {
            "chunk_number": 2,
            "content": "a2",
            "metadata": {"filename": "a.pdf", "file_type": "PDF", "page_number": 2},
        },
        {
            "chunk_number": 3,
            "content": "b1",
            "metadata": {"filename": "b.pdf", "file_type": "PDF", "page_number": 1},
        },
    ]
    formatted = format_sources_for_display(sources)

    assert len(formatted) == 2
    a = next(item for item in formatted if item["filename"] == "a.pdf")
    assert a["chunks_used"] == 2
    assert a["page_range"] == "Pages 1-2"
    assert [chunk["chunk_number"] for chunk in a["chunks"]] == [1, 2]


def test_clean_answer_removes_marker_and_blank_lines():
    assert clean_answer("\n[EXTERNAL_SEARCH_NEEDED]\nAnswer\n\n") == "Answer"
    assert clean_answer("") == "I don't have sufficient information to answer this query."


def test_condense_question_without_history_does_not_call_model():
    class ExplodingModel:
        def invoke(self, messages):
            raise AssertionError("model should not be called")

    assert condense_question("plain question", [], ExplodingModel()) == "plain question"


def test_condense_question_with_history_calls_model():
    class FakeModel:
        def invoke(self, messages):
            return AIMessage(content="Standalone question")

    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "answer"},
    ]
    assert condense_question("follow-up", history, FakeModel()) == "Standalone question"


def test_generate_answer_uses_external_search(monkeypatch):
    class FakeRetriever:
        def invoke(self, query):
            return [
                Document(
                    page_content="Document fact",
                    metadata={"filename": "a.pdf", "file_type": "PDF", "page_number": 1},
                )
            ]

    class FakeModel:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(content="[EXTERNAL_SEARCH_NEEDED]")
            return AIMessage(content="Final combined answer")

    monkeypatch.setattr(rag, "search_external", lambda query: "External fact")

    result = generate_answer(
        "question",
        FakeRetriever(),
        FakeModel(),
        external_search_enabled=True,
        external_search_available=True,
    )

    assert result.answer == "Final combined answer"
    assert result.used_external_search is True
    assert result.sources[0]["filename"] == "a.pdf"
