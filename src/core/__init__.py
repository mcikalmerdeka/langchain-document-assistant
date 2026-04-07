"""Core business logic for RAG application"""

from .document_processor import (
    load_documents_from_memory,  # In-memory document loader (no disk saving)
    load_multiple_documents_from_memory,  # Load multiple files at once
    load_documents,  # Keep for backwards compatibility
    load_pdf_documents,
    load_word_documents,
    load_image_documents,
    chunk_documents,
    format_docs_with_metadata,
    get_unique_sources,
    get_file_type,
    get_file_extension
)

from .vector_store import (
    ChromaVectorStore,
    InMemoryVectorStoreWrapper
)

from .rag_chain import (
    create_rag_chain,
    generate_enhanced_answer,
    format_sources_for_display
)

__all__ = [
    'load_documents_from_memory',  # New in-memory loader (recommended)
    'load_multiple_documents_from_memory',  # Load multiple files at once
    'load_documents',  # Keep for backwards compatibility
    'load_pdf_documents',
    'load_word_documents',
    'load_image_documents',
    'chunk_documents',
    'format_docs_with_metadata',
    'get_unique_sources',
    'get_file_type',
    'get_file_extension',
    'ChromaVectorStore',
    'InMemoryVectorStoreWrapper',
    'create_rag_chain',
    'generate_enhanced_answer',
    'format_sources_for_display'
]
