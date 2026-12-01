"""In-memory document loaders, metadata enrichment, chunking, and image cache."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    IMAGE_CACHE_DIR,
    PROJECT_ROOT,
    SUPPORTED_FILE_TYPES,
)
from .logging_config import get_logger

logger = get_logger("documents")

_MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "webp": "image/webp",
}


class DocumentLoadError(ValueError):
    """Raised when an uploaded document cannot be loaded."""


@dataclass
class LoadResult:
    """Outcome of loading one or more uploaded files."""

    documents: list[Document]
    errors: list[str]
    loaded_files: list[str]
    failed_files: list[str]


def get_file_extension(filename: str) -> str:
    """Return a lowercase extension without the leading dot."""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def get_file_type(filename: str) -> str:
    """Map an extension to the configured file type."""
    extension = get_file_extension(filename)
    for file_type, extensions in SUPPORTED_FILE_TYPES.items():
        if extension in extensions:
            return file_type
    return "unknown"


def _file_metadata(uploaded_file, file_type: str) -> dict[str, Any]:
    return {
        "source": uploaded_file.name,
        "filename": uploaded_file.name,
        "file_size_bytes": len(uploaded_file.getvalue()),
        "uploaded_at": datetime.now().isoformat(),
        "file_type": file_type.upper(),
    }


def load_pdf_from_memory(uploaded_file) -> list[Document]:
    """Load a PDF from an uploaded buffer through PyMuPDF."""
    logger.info("Loading PDF from memory: %s", uploaded_file.name)
    temporary_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temporary:
            temporary.write(uploaded_file.getbuffer())
            temporary_path = temporary.name

        documents = PyMuPDFLoader(temporary_path).load()
        if not documents:
            raise DocumentLoadError(f"No content found in PDF: {uploaded_file.name}")

        file_metadata = _file_metadata(uploaded_file, "pdf")
        for document in documents:
            document.metadata.update(file_metadata)
            document.metadata["page_number"] = document.metadata.get("page", 0) + 1

        logger.info("Loaded %s PDF page(s) from %s", len(documents), uploaded_file.name)
        return documents
    except DocumentLoadError:
        raise
    except Exception as exc:
        logger.exception("Failed to load PDF: %s", uploaded_file.name)
        raise DocumentLoadError(f"Failed to load PDF '{uploaded_file.name}': {exc}") from exc
    finally:
        if temporary_path:
            try:
                os.unlink(temporary_path)
            except OSError:
                logger.warning("Could not remove temporary PDF: %s", temporary_path)


def load_docx_from_memory(uploaded_file) -> list[Document]:
    """Load a DOCX from an uploaded buffer, preserving paragraphs and tables."""
    logger.info("Loading DOCX from memory: %s", uploaded_file.name)

    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise DocumentLoadError(
            "python-docx is required for Word documents. Install it with: "
            "pip install python-docx"
        ) from exc

    try:
        word_document = DocxDocument(io.BytesIO(uploaded_file.getbuffer()))
        parts: list[str] = []

        for paragraph in word_document.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())

        for table in word_document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        content = "\n\n".join(parts)
        if not content.strip():
            raise DocumentLoadError(
                f"No text content found in Word document: {uploaded_file.name}"
            )

        file_metadata = _file_metadata(uploaded_file, "word")
        sections = [section.strip() for section in content.split("\n\n") if section.strip()]
        documents = [
            Document(
                page_content=section,
                metadata={
                    **file_metadata,
                    "section_number": index + 1,
                    "total_sections": len(sections),
                },
            )
            for index, section in enumerate(sections)
        ]

        logger.info("Loaded %s Word section(s) from %s", len(documents), uploaded_file.name)
        return documents
    except DocumentLoadError:
        raise
    except Exception as exc:
        logger.exception("Failed to load DOCX: %s", uploaded_file.name)
        raise DocumentLoadError(
            f"Failed to load Word document '{uploaded_file.name}': {exc}"
        ) from exc


def cache_image(uploaded_file, image_dir: Path = IMAGE_CACHE_DIR) -> dict[str, Any]:
    """Cache an uploaded image and return its metadata."""
    from PIL import Image

    file_bytes = uploaded_file.getvalue()
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            width, height = image.size
    except Exception as exc:
        raise DocumentLoadError(
            f"Could not read image '{uploaded_file.name}': {exc}"
        ) from exc

    extension = get_file_extension(uploaded_file.name) or "png"
    image_id = hashlib.sha256(file_bytes).hexdigest()[:16]
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{image_id}.{extension}"

    if not image_path.exists():
        image_path.write_bytes(file_bytes)

    try:
        relative_path = image_path.resolve().relative_to(PROJECT_ROOT.resolve())
        stored_path = relative_path.as_posix()
    except ValueError:
        stored_path = str(image_path)

    metadata = _file_metadata(uploaded_file, "image")
    metadata.update(
        {
            "image_id": image_id,
            "image_path": stored_path,
            "mime_type": _MIME_TYPES.get(extension, "image/jpeg"),
            "image_width": width,
            "image_height": height,
            "is_multimodal": True,
        }
    )
    return metadata


def load_image_from_memory(
    uploaded_file,
    image_dir: Path = IMAGE_CACHE_DIR,
) -> list[Document]:
    """Create a retrievable placeholder document for a cached image."""
    logger.info("Caching image from memory: %s", uploaded_file.name)
    metadata = cache_image(uploaded_file, image_dir=image_dir)
    content = (
        f"[IMAGE: {uploaded_file.name} - "
        f"{metadata['image_width']}x{metadata['image_height']} pixels]"
    )
    return [Document(page_content=content, metadata=metadata)]


def load_uploaded_file(
    uploaded_file,
    image_dir: Path = IMAGE_CACHE_DIR,
) -> list[Document]:
    """Dispatch one uploaded file to the correct loader."""
    file_type = get_file_type(uploaded_file.name)

    if file_type == "pdf":
        return load_pdf_from_memory(uploaded_file)
    if file_type == "word":
        return load_docx_from_memory(uploaded_file)
    if file_type == "image":
        return load_image_from_memory(uploaded_file, image_dir=image_dir)

    extension = get_file_extension(uploaded_file.name)
    raise DocumentLoadError(
        f"Unsupported file type '.{extension}' for '{uploaded_file.name}'. "
        "Supported formats: PDF, DOCX, and images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP)."
    )


def load_uploaded_files(
    files,
    image_dir: Path = IMAGE_CACHE_DIR,
) -> LoadResult:
    """Load many uploaded files, collecting per-file failures."""
    if not files:
        raise DocumentLoadError("No files provided to load.")

    documents: list[Document] = []
    errors: list[str] = []
    loaded_files: list[str] = []
    failed_files: list[str] = []

    for uploaded_file in files:
        try:
            loaded = load_uploaded_file(uploaded_file, image_dir=image_dir)
            documents.extend(loaded)
            loaded_files.append(uploaded_file.name)
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the batch
            logger.error("Failed to load %s: %s", uploaded_file.name, exc)
            errors.append(f"{uploaded_file.name}: {exc}")
            failed_files.append(uploaded_file.name)

    if not documents:
        raise DocumentLoadError("Failed to load all documents:\n" + "\n".join(errors))

    if errors:
        logger.warning("Some files failed to load: %s", "; ".join(errors))

    return LoadResult(
        documents=documents,
        errors=errors,
        loaded_files=loaded_files,
        failed_files=failed_files,
    )


def chunk_documents(
    raw_documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split documents into overlapping chunks while preserving metadata."""
    if not raw_documents:
        raise ValueError("No documents to chunk. The document may be empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(raw_documents)

    if not chunks:
        raise ValueError("Chunking produced no results. The document may contain no text.")

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["total_chunks"] = len(chunks)

    logger.info("Created %s chunk(s) from %s document(s)", len(chunks), len(raw_documents))
    return chunks


def format_docs_with_metadata(
    docs: list[Document],
) -> tuple[str, list[dict[str, Any]]]:
    """Format retrieved documents with source headers and raw metadata."""
    formatted_chunks: list[str] = []
    sources: list[dict[str, Any]] = []

    for index, document in enumerate(docs, 1):
        sources.append(
            {
                "chunk_number": index,
                "content": document.page_content,
                "metadata": document.metadata.copy(),
            }
        )

        header = f"--- Source {index} ---"
        metadata_parts: list[str] = []
        if document.metadata.get("filename"):
            metadata_parts.append(f"File: {document.metadata['filename']}")
        if document.metadata.get("page_number"):
            metadata_parts.append(f"Page: {document.metadata['page_number']}")
        if document.metadata.get("section_number"):
            metadata_parts.append(f"Section: {document.metadata['section_number']}")
        if document.metadata.get("file_type"):
            metadata_parts.append(f"Type: {document.metadata['file_type']}")
        if document.metadata.get("chunk_index") is not None:
            metadata_parts.append(
                f"Chunk: {document.metadata['chunk_index'] + 1}/"
                f"{document.metadata.get('total_chunks', '?')}"
            )
        if metadata_parts:
            header += f"\n[{' | '.join(metadata_parts)}]"

        formatted_chunks.append(f"{header}\n\n{document.page_content}")

    return "\n\n".join(formatted_chunks), sources


def image_to_base64(metadata: dict[str, Any], root: Path = PROJECT_ROOT) -> str | None:
    """Read a cached image and return a data URI for a vision model."""
    image_path = metadata.get("image_path")
    if not image_path:
        return None

    path = Path(image_path)
    if not path.is_absolute():
        path = root / path

    if not path.exists():
        logger.warning("Cached image is missing: %s", path)
        return None

    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        logger.exception("Could not read cached image: %s", path)
        return None

    mime_type = metadata.get("mime_type", "image/jpeg")
    return f"data:{mime_type};base64,{encoded}"
