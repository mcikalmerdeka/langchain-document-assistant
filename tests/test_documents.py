"""Document loading, metadata, chunking, and image cache behavior."""

from __future__ import annotations

import pytest

from docuschat.documents import (
    DocumentLoadError,
    chunk_documents,
    image_to_base64,
    load_docx_from_memory,
    load_image_from_memory,
    load_pdf_from_memory,
    load_uploaded_files,
)


def test_load_pdf_metadata(fake_uploaded_file, pdf_bytes):
    docs = load_pdf_from_memory(fake_uploaded_file("sample.pdf", pdf_bytes("Hello")))
    assert docs
    assert docs[0].metadata["filename"] == "sample.pdf"
    assert docs[0].metadata["file_type"] == "PDF"
    assert docs[0].metadata["page_number"] == 1


def test_load_docx_sections_and_tables(fake_uploaded_file, docx_bytes):
    data = docx_bytes(
        ["Section one", "Section two"],
        table_rows=[["Question", "Answer"], ["Hours", "9-5"]],
    )
    docs = load_docx_from_memory(fake_uploaded_file("sample.docx", data))
    assert docs
    assert all(doc.metadata["file_type"] == "WORD" for doc in docs)
    combined = "\n".join(doc.page_content for doc in docs)
    assert "Section one" in combined
    assert "Hours" in combined and "9-5" in combined
    assert docs[0].metadata["section_number"] == 1


def test_image_cache_and_metadata(fake_uploaded_file, png_bytes, tmp_path):
    file = fake_uploaded_file("photo.png", png_bytes())
    docs = load_image_from_memory(file, image_dir=tmp_path)
    metadata = docs[0].metadata

    assert metadata["file_type"] == "IMAGE"
    assert metadata["is_multimodal"] is True
    assert metadata["image_id"]
    assert "base64_image" not in metadata
    assert (tmp_path / f"{metadata['image_id']}.png").exists()

    data_uri = image_to_base64(metadata, root=tmp_path)
    assert data_uri.startswith("data:image/png;base64,")


def test_image_to_base64_missing_file_returns_none(tmp_path):
    metadata = {"image_path": str(tmp_path / "missing.png"), "mime_type": "image/png"}
    assert image_to_base64(metadata, root=tmp_path) is None


def test_chunk_documents_preserves_metadata(fake_uploaded_file, pdf_bytes):
    docs = load_pdf_from_memory(
        fake_uploaded_file("sample.pdf", pdf_bytes("A " * 800))
    )
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)

    assert chunks
    assert chunks[0].metadata["filename"] == "sample.pdf"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["total_chunks"] == len(chunks)


def test_load_uploaded_files_partial_failure(fake_uploaded_file, pdf_bytes):
    result = load_uploaded_files(
        [
            fake_uploaded_file("good.pdf", pdf_bytes("Good")),
            fake_uploaded_file("bad.txt", b"not supported"),
        ]
    )
    assert result.documents
    assert result.errors
    assert "bad.txt" in result.failed_files


def test_doc_extension_is_rejected(fake_uploaded_file):
    with pytest.raises(DocumentLoadError):
        load_uploaded_files([fake_uploaded_file("legacy.doc", b"legacy")])
