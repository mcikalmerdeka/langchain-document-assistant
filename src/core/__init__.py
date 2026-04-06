"""Core business logic for RAG application"""

from .document_processor import (
    save_uploaded_file,
    load_documents,  # New unified loader for all formats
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
    'save_uploaded_file',
    'load_documents',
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
