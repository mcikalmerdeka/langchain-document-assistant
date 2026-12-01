"""Document store behavior for memory and Chroma backends."""

from __future__ import annotations

from langchain_core.documents import Document

from docuschat.store import ChromaStore, MemoryStore


def make_chunks(filename: str, pages=(1, 2), file_type="PDF"):
    return [
        Document(
            page_content=f"{filename} content {page}",
            metadata={
                "filename": filename,
                "source": filename,
                "file_type": file_type,
                "page_number": page,
                "file_size_bytes": 100,
                "uploaded_at": "2026-12-01T00:00:00",
            },
        )
        for page in pages
    ]


def test_memory_store_add_list_has_clear(fake_embeddings):
    store = MemoryStore(fake_embeddings)

    assert store.add_documents(make_chunks("a.pdf")) == 2
    assert store.has_document("a.pdf")

    info = store.list_documents()[0]
    assert info.filename == "a.pdf"
    assert info.chunks == 2
    assert info.pages == (1, 2)
    assert info.file_type == "PDF"

    store.clear()
    assert store.list_documents() == []
    assert not store.has_document("a.pdf")


def test_chroma_store_persists(tmp_path, fake_embeddings):
    store = ChromaStore(fake_embeddings, persist_directory=tmp_path)
    store.add_documents(make_chunks("a.pdf"))

    reopened = ChromaStore(fake_embeddings, persist_directory=tmp_path)
    assert reopened.has_document("a.pdf")
    assert reopened.list_documents()[0].chunks == 2


def test_has_document_does_not_embed(tmp_path, fake_embeddings):
    store = ChromaStore(fake_embeddings, persist_directory=tmp_path)
    store.add_documents(make_chunks("a.pdf"))

    calls = fake_embeddings.calls
    assert store.has_document("a.pdf")
    assert fake_embeddings.calls == calls


def test_chroma_store_clear_and_reuse(tmp_path, fake_embeddings):
    store = ChromaStore(fake_embeddings, persist_directory=tmp_path)
    store.add_documents(make_chunks("a.pdf"))

    store.clear()
    assert store.list_documents() == []

    store.add_documents(make_chunks("b.pdf"))
    assert store.has_document("b.pdf")


def test_old_source_path_grouping(tmp_path, fake_embeddings):
    store = ChromaStore(fake_embeddings, persist_directory=tmp_path)
    store.add_documents(
        [
            Document(
                page_content="old",
                metadata={
                    "source": "data/pdfs/old.pdf",
                    "file_type": "PDF",
                    "page_number": 1,
                },
            )
        ]
    )

    assert store.has_document("old.pdf")
