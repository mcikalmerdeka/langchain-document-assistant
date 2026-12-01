"""Document stores: persistent Chroma and per-session memory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from .config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIR,
    DEFAULT_RETRIEVAL_K,
)
from .logging_config import get_logger

logger = get_logger("store")


@dataclass(frozen=True)
class DocumentInfo:
    """Summary of one indexed document."""

    filename: str
    file_type: str
    chunks: int
    pages: tuple[int, ...]
    sections: tuple[int, ...]
    size_bytes: int | None
    indexed_at: str | None


class DocumentStore(Protocol):
    """Behavior shared by every document store backend."""

    backend_label: str

    def add_documents(self, chunks: list[Document]) -> int: ...

    def list_documents(self) -> list[DocumentInfo]: ...

    def has_document(self, filename: str) -> bool: ...

    def create_retriever(self, k: int = DEFAULT_RETRIEVAL_K) -> BaseRetriever: ...

    def clear(self) -> None: ...


def _filename_for(metadata: dict) -> str:
    filename = metadata.get("filename")
    if filename:
        return str(filename)
    source = metadata.get("source", "")
    return Path(str(source)).name


def _pages_for(metadata: dict) -> tuple[int, ...]:
    page = metadata.get("page_number")
    return (int(page),) if page is not None else ()


def _sections_for(metadata: dict) -> tuple[int, ...]:
    section = metadata.get("section_number")
    return (int(section),) if section is not None else ()


def _group_chunks(chunks: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = {}
    for chunk in chunks:
        filename = _filename_for(chunk.metadata)
        if not filename:
            logger.warning("Skipping chunk with no filename: %s", chunk.metadata)
            continue
        grouped.setdefault(filename, []).append(chunk)
    return grouped


def _info_from_chunks(filename: str, chunks: list[Document]) -> DocumentInfo:
    first = chunks[0].metadata
    pages = sorted({page for chunk in chunks for page in _pages_for(chunk.metadata)})
    sections = sorted(
        {section for chunk in chunks for section in _sections_for(chunk.metadata)}
    )
    return DocumentInfo(
        filename=filename,
        file_type=str(first.get("file_type", "Document")),
        chunks=len(chunks),
        pages=tuple(pages),
        sections=tuple(sections),
        size_bytes=first.get("file_size_bytes"),
        indexed_at=first.get("uploaded_at"),
    )


def _merge_info(existing: DocumentInfo | None, new: DocumentInfo) -> DocumentInfo:
    if existing is None:
        return new

    return DocumentInfo(
        filename=new.filename,
        file_type=new.file_type or existing.file_type,
        chunks=existing.chunks + new.chunks,
        pages=tuple(sorted(set(existing.pages) | set(new.pages))),
        sections=tuple(sorted(set(existing.sections) | set(new.sections))),
        size_bytes=existing.size_bytes or new.size_bytes,
        indexed_at=existing.indexed_at or new.indexed_at,
    )


class ChromaStore:
    """Persistent Chroma-backed document store."""

    backend_label = "Persistent (Chroma)"

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Path = CHROMA_PERSIST_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ):
        self._embeddings = embeddings
        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._db = self._create_db()
        self._documents = self._load_documents()

    def _create_db(self) -> Chroma:
        return Chroma(
            embedding_function=self._embeddings,
            collection_name=self._collection_name,
            persist_directory=str(self._persist_directory),
        )

    def _load_documents(self) -> dict[str, DocumentInfo]:
        try:
            data = self._db.get(include=["metadatas"])
        except Exception:
            logger.exception("Could not read the Chroma collection registry")
            return {}

        documents: dict[str, DocumentInfo] = {}
        for metadata in data.get("metadatas") or []:
            if not metadata:
                continue

            filename = _filename_for(metadata)
            if not filename:
                continue

            single = Document(page_content="", metadata=metadata)
            info = _info_from_chunks(filename, [single])
            documents[filename] = _merge_info(documents.get(filename), info)

        logger.info("Loaded %s document(s) from Chroma", len(documents))
        return documents

    def add_documents(self, chunks: list[Document]) -> int:
        if not chunks:
            raise ValueError("No document chunks to index.")

        self._db.add_documents(chunks)
        for filename, grouped in _group_chunks(chunks).items():
            info = _info_from_chunks(filename, grouped)
            self._documents[filename] = _merge_info(self._documents.get(filename), info)

        logger.info("Added %s chunk(s) to Chroma", len(chunks))
        return len(chunks)

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(self._documents.values(), key=lambda info: info.filename)

    def has_document(self, filename: str) -> bool:
        return filename in self._documents

    def create_retriever(self, k: int = DEFAULT_RETRIEVAL_K) -> BaseRetriever:
        return self._db.as_retriever(search_kwargs={"k": k})

    def clear(self) -> None:
        try:
            self._db.delete_collection()
        except Exception:  # noqa: BLE001 - deleting an absent collection is harmless
            logger.warning("Chroma collection was already absent")

        self._db = self._create_db()
        self._documents = {}
        logger.info("Cleared the Chroma document store")


class MemoryStore:
    """Per-session in-memory document store."""

    backend_label = "Session (memory)"

    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._db = InMemoryVectorStore(self._embeddings)
        self._documents: dict[str, DocumentInfo] = {}

    def add_documents(self, chunks: list[Document]) -> int:
        if not chunks:
            raise ValueError("No document chunks to index.")

        self._db.add_documents(chunks)
        for filename, grouped in _group_chunks(chunks).items():
            info = _info_from_chunks(filename, grouped)
            self._documents[filename] = _merge_info(self._documents.get(filename), info)

        logger.info("Added %s chunk(s) to the in-memory store", len(chunks))
        return len(chunks)

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(self._documents.values(), key=lambda info: info.filename)

    def has_document(self, filename: str) -> bool:
        return filename in self._documents

    def create_retriever(self, k: int = DEFAULT_RETRIEVAL_K) -> BaseRetriever:
        return self._db.as_retriever(search_kwargs={"k": k})

    def clear(self) -> None:
        self._db = InMemoryVectorStore(self._embeddings)
        self._documents = {}
        logger.info("Cleared the in-memory document store")
