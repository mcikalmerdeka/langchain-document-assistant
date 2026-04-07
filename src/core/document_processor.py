"""
Document processing utilities for loading, chunking, and formatting documents
Supports PDF, Word (DOCX/DOC), and Image files (stored as base64 for multimodal models)
"""
import os
import io
from datetime import datetime
from typing import List, Dict, Any, Optional, Union
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config.settings import (
    DEFAULT_CHUNK_SIZE, 
    DEFAULT_CHUNK_OVERLAP,
    SUPPORTED_FILE_TYPES
)
from config.logging_config import get_logger

logger = get_logger("document_processor")


def get_file_extension(filename: str) -> str:
    """Extract file extension from filename"""
    return os.path.splitext(filename)[1].lower().lstrip('.')


def get_file_type(file_path: str) -> str:
    """Determine file type based on extension"""
    ext = get_file_extension(file_path)
    
    for file_type, extensions in SUPPORTED_FILE_TYPES.items():
        if ext in extensions:
            return file_type
    return "unknown"


def save_uploaded_file(uploaded_file) -> str:
    """
    DEPRECATED: This function is kept for backwards compatibility but should not be used.
    Files are now processed in memory. Use load_documents_from_memory instead.
    """
    logger.warning("save_uploaded_file() is deprecated. Use in-memory processing instead.")
    raise NotImplementedError(
        "File saving to disk has been removed. "
        "Use load_documents_from_memory() for in-memory document processing."
    )


def extract_metadata_from_uploaded_file(uploaded_file, file_type: str) -> Dict[str, Any]:
    """
    Extract metadata from an uploaded file object
    
    Args:
        uploaded_file: Streamlit uploaded file object
        file_type: Type of file (pdf, word, image)
        
    Returns:
        Dictionary containing file metadata
    """
    return {
        "source": uploaded_file.name,
        "filename": uploaded_file.name,
        "file_size_bytes": len(uploaded_file.getvalue()),
        "uploaded_at": datetime.now().isoformat(),
        "file_type": file_type.upper()
    }


def load_pdf_from_memory(uploaded_file) -> List[Document]:
    """
    Load PDF document from uploaded file buffer (in-memory)
    
    Args:
        uploaded_file: Streamlit uploaded file object with getbuffer() method
        
    Returns:
        List of loaded documents with metadata
        
    Raises:
        ValueError: If no content could be loaded from the PDF
    """
    logger.info(f"Loading PDF document from memory: {uploaded_file.name}")
    
    try:
        from langchain_community.document_loaders import PyMuPDFLoader
        import tempfile
        
        # Write to temporary file for PyMuPDFLoader (it requires a file path)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name
        
        try:
            document_loader = PyMuPDFLoader(tmp_path)
            docs = document_loader.load()
            
            if not docs:
                logger.error(f"Failed to load any content from PDF: {uploaded_file.name}")
                raise ValueError(f"Failed to load any content from PDF: {uploaded_file.name}")
            
            logger.info(f"Loaded {len(docs)} pages from PDF: {uploaded_file.name}")
            
            # Extract file-level metadata
            file_metadata = extract_metadata_from_uploaded_file(uploaded_file, "pdf")
            
            # Enrich each document with metadata
            for doc in docs:
                doc.metadata.update(file_metadata)
                doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1
            
            logger.info(f"Successfully enriched {len(docs)} documents with metadata")
            return docs
        finally:
            # Clean up temporary file
            try:
                os.unlink(tmp_path)
            except Exception as e:
                logger.warning(f"Failed to delete temporary file {tmp_path}: {e}")
    
    except Exception as e:
        logger.error(f"Failed to load PDF from memory: {uploaded_file.name}, Error: {str(e)}")
        raise ValueError(f"Failed to load PDF: {str(e)}")


def load_word_from_memory(uploaded_file) -> List[Document]:
    """
    Load Word document from uploaded file buffer (in-memory)
    
    Args:
        uploaded_file: Streamlit uploaded file object with getbuffer() method
        
    Returns:
        List of loaded documents with metadata
        
    Raises:
        ValueError: If no content could be loaded from the document
        ImportError: If required dependencies are not installed
    """
    logger.info(f"Loading Word document from memory: {uploaded_file.name}")
    
    try:
        from docx import Document as DocxDocument
    except ImportError:
        logger.error("python-docx not installed. Install with: pip install python-docx")
        raise ImportError(
            "python-docx is required for Word document processing. "
            "Install it with: pip install python-docx"
        )
    
    try:
        # Load directly from BytesIO buffer
        doc = DocxDocument(io.BytesIO(uploaded_file.getbuffer()))
        
        # Extract text from all paragraphs
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    full_text.append(" | ".join(row_text))
        
        content = "\n".join(full_text)
        
        if not content.strip():
            logger.error(f"No text content found in Word document: {uploaded_file.name}")
            raise ValueError(f"No text content found in Word document: {uploaded_file.name}")
        
        # Extract file metadata
        file_metadata = extract_metadata_from_uploaded_file(uploaded_file, "word")
        
        # Create documents from sections
        docs = []
        sections = content.split('\n\n')
        
        for i, section in enumerate(sections):
            if section.strip():
                doc = Document(
                    page_content=section.strip(),
                    metadata={
                        **file_metadata,
                        "section_number": i + 1,
                        "total_sections": len(sections)
                    }
                )
                docs.append(doc)
        
        if not docs:
            docs = [Document(
                page_content=content,
                metadata={**file_metadata, "section_number": 1, "total_sections": 1}
            )]
        
        logger.info(f"Successfully loaded Word document with {len(docs)} sections from memory")
        return docs
        
    except Exception as e:
        logger.error(f"Failed to load Word document from memory: {uploaded_file.name}, Error: {str(e)}")
        raise ValueError(f"Failed to load Word document: {str(e)}")


def encode_image_to_base64(uploaded_file) -> str:
    """
    Encode image file to base64 string for multimodal model processing
    
    Args:
        uploaded_file: Streamlit uploaded file object with getbuffer() method
        
    Returns:
        Base64-encoded image string with data URI prefix
    """
    import base64
    
    file_bytes = uploaded_file.getvalue()
    base64_encoded = base64.b64encode(file_bytes).decode('utf-8')
    
    # Determine MIME type from file extension
    ext = get_file_extension(uploaded_file.name)
    mime_types = {
        'png': 'image/png',
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'gif': 'image/gif',
        'bmp': 'image/bmp',
        'tiff': 'image/tiff',
        'webp': 'image/webp'
    }
    mime_type = mime_types.get(ext, 'image/jpeg')
    
    return f"data:{mime_type};base64,{base64_encoded}"


def load_image_from_memory(uploaded_file) -> List[Document]:
    """
    Load image document from uploaded file buffer and store as base64 (in-memory)
    For multimodal models that can process images directly (GPT-4o, Claude, etc.)
    
    Args:
        uploaded_file: Streamlit uploaded file object with getbuffer() method
        
    Returns:
        List of loaded documents with metadata including base64 image data
        
    Raises:
        ValueError: If image cannot be processed
        ImportError: If required dependencies are not installed
    """
    logger.info(f"Processing image for multimodal model from memory: {uploaded_file.name}")
    
    try:
        from PIL import Image
    except ImportError as e:
        logger.error("Pillow not installed.")
        raise ImportError(
            "Pillow is required for image processing. "
            "Install with: pip install Pillow"
        )
    
    try:
        # Open image from BytesIO buffer to get dimensions
        image = Image.open(io.BytesIO(uploaded_file.getbuffer()))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Encode image to base64 for multimodal model
        base64_image = encode_image_to_base64(uploaded_file)
        
        # Extract file metadata
        file_metadata = extract_metadata_from_uploaded_file(uploaded_file, "image")
        
        # Add image-specific metadata including base64 data
        file_metadata.update({
            "image_width": image.width,
            "image_height": image.height,
            "image_mode": image.mode,
            "base64_image": base64_image,  # Store base64 for multimodal processing
            "is_multimodal": True  # Flag to indicate this is an image for multimodal models
        })
        
        # Create document with descriptive content for vector store
        # The content describes the image for text-based retrieval
        content = f"[IMAGE: {uploaded_file.name} - {image.width}x{image.height} pixels]"
        
        doc = Document(
            page_content=content,
            metadata=file_metadata
        )
        
        logger.info(f"Successfully processed image for multimodal model: {uploaded_file.name} ({image.width}x{image.height})")
        return [doc]
        
    except Exception as e:
        logger.error(f"Failed to process image from memory: {uploaded_file.name}, Error: {str(e)}")
        raise ValueError(f"Failed to process image: {str(e)}")


def load_documents_from_memory(uploaded_file) -> List[Document]:
    """
    Load documents from various file formats (PDF, Word, Image) directly from memory

    Args:
        uploaded_file: Streamlit uploaded file object with getbuffer() method

    Returns:
        List of loaded documents with metadata

    Raises:
        ValueError: If file type is not supported or content cannot be loaded
    """
    file_type = get_file_type(uploaded_file.name)

    logger.info(f"Loading document of type '{file_type}' from memory: {uploaded_file.name}")

    if file_type == "pdf":
        return load_pdf_from_memory(uploaded_file)
    elif file_type == "word":
        return load_word_from_memory(uploaded_file)
    elif file_type == "image":
        return load_image_from_memory(uploaded_file)
    else:
        ext = get_file_extension(uploaded_file.name)
        logger.error(f"Unsupported file type: {ext}")
        raise ValueError(
            f"Unsupported file type: '.{ext}'. "
            f"Supported formats: PDF, Word (DOCX/DOC), Images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP)"
        )


def load_multiple_documents_from_memory(uploaded_files) -> List[Document]:
    """
    Load multiple documents from various file formats (PDF, Word, Image) directly from memory

    Args:
        uploaded_files: List of Streamlit uploaded file objects

    Returns:
        List of loaded documents with metadata from all files

    Raises:
        ValueError: If no files are provided or if any file fails to load
    """
    if not uploaded_files:
        logger.error("No files provided to load")
        raise ValueError("No files provided to load")

    all_documents = []
    errors = []

    logger.info(f"Loading {len(uploaded_files)} documents from memory")

    for uploaded_file in uploaded_files:
        try:
            docs = load_documents_from_memory(uploaded_file)
            all_documents.extend(docs)
            logger.info(f"Successfully loaded {len(docs)} document chunks from {uploaded_file.name}")
        except Exception as e:
            error_msg = f"Failed to load '{uploaded_file.name}': {str(e)}"
            logger.error(error_msg)
            errors.append(error_msg)

    if errors:
        error_summary = "\n".join(errors)
        if not all_documents:
            # No documents were loaded successfully
            raise ValueError(f"Failed to load all documents:\n{error_summary}")
        else:
            # Some documents were loaded, but show warning
            logger.warning(f"Some files failed to load:\n{error_summary}")

    logger.info(f"Successfully loaded total of {len(all_documents)} document chunks from {len(uploaded_files)} files")
    return all_documents


def extract_file_metadata(file_path: str, file_type: str) -> Dict[str, Any]:
    """
    Extract file metadata
    
    Args:
        file_path: Path to the file
        file_type: Type of file (pdf, word, image)
        
    Returns:
        Dictionary containing file metadata
    """
    try:
        file_stat = os.stat(file_path)
        return {
            "source": file_path,
            "filename": os.path.basename(file_path),
            "file_size_bytes": file_stat.st_size,
            "uploaded_at": datetime.now().isoformat(),
            "file_type": file_type.upper()
        }
    except Exception:
        return {
            "source": file_path,
            "filename": os.path.basename(file_path),
            "file_type": file_type.upper()
        }


def load_pdf_documents(file_path: str) -> List[Document]:
    """
    Load PDF documents from the uploaded file with rich metadata
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        List of loaded documents with metadata
        
    Raises:
        ValueError: If no content could be loaded from the PDF
    """
    logger.info(f"Loading PDF document from: {file_path}")
    document_loader = PyMuPDFLoader(file_path)
    docs = document_loader.load()
    
    if not docs:
        logger.error(f"Failed to load any content from PDF: {file_path}")
        raise ValueError(f"Failed to load any content from PDF: {file_path}")
    
    logger.info(f"Loaded {len(docs)} pages from PDF: {file_path}")
    
    # Extract file-level metadata
    file_metadata = extract_file_metadata(file_path, "pdf")
    logger.debug(f"Extracted PDF metadata: {file_metadata}")
    
    # Enrich each document with metadata
    for doc in docs:
        doc.metadata.update(file_metadata)
        doc.metadata["page_number"] = doc.metadata.get("page", 0) + 1  # 1-based page numbers
        
    logger.info(f"Successfully enriched {len(docs)} documents with metadata")
    return docs


def load_word_documents(file_path: str) -> List[Document]:
    """
    Load Word documents (DOCX/DOC) from the uploaded file
    
    Args:
        file_path: Path to the Word file
        
    Returns:
        List of loaded documents with metadata
        
    Raises:
        ValueError: If no content could be loaded from the document
        ImportError: If required dependencies are not installed
    """
    logger.info(f"Loading Word document from: {file_path}")
    
    try:
        from docx import Document as DocxDocument
    except ImportError:
        logger.error("python-docx not installed. Install with: pip install python-docx")
        raise ImportError(
            "python-docx is required for Word document processing. "
            "Install it with: pip install python-docx"
        )
    
    try:
        doc = DocxDocument(file_path)
        
        # Extract text from all paragraphs
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        
        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    full_text.append(" | ".join(row_text))
        
        content = "\n".join(full_text)
        
        if not content.strip():
            logger.error(f"No text content found in Word document: {file_path}")
            raise ValueError(f"No text content found in Word document: {file_path}")
        
        # Extract file metadata
        file_metadata = extract_file_metadata(file_path, "word")
        
        # Create a single Document (Word docs don't have pages like PDFs)
        # Split content into logical sections for better chunking
        docs = []
        sections = content.split('\n\n')
        
        for i, section in enumerate(sections):
            if section.strip():
                doc = Document(
                    page_content=section.strip(),
                    metadata={
                        **file_metadata,
                        "section_number": i + 1,
                        "total_sections": len(sections)
                    }
                )
                docs.append(doc)
        
        if not docs:
            # If no sections created, create one document with all content
            docs = [Document(
                page_content=content,
                metadata={**file_metadata, "section_number": 1, "total_sections": 1}
            )]
        
        logger.info(f"Successfully loaded Word document with {len(docs)} sections from: {file_path}")
        return docs
        
    except Exception as e:
        logger.error(f"Failed to load Word document: {file_path}, Error: {str(e)}")
        raise ValueError(f"Failed to load Word document: {str(e)}")


def encode_image_file_to_base64(file_path: str) -> str:
    """
    Encode image file to base64 string for multimodal model processing
    
    Args:
        file_path: Path to the image file
        
    Returns:
        Base64-encoded image string with data URI prefix
    """
    import base64
    
    with open(file_path, "rb") as image_file:
        file_bytes = image_file.read()
    
    base64_encoded = base64.b64encode(file_bytes).decode('utf-8')
    
    # Determine MIME type from file extension
    ext = get_file_extension(file_path)
    mime_types = {
        'png': 'image/png',
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'gif': 'image/gif',
        'bmp': 'image/bmp',
        'tiff': 'image/tiff',
        'webp': 'image/webp'
    }
    mime_type = mime_types.get(ext, 'image/jpeg')
    
    return f"data:{mime_type};base64,{base64_encoded}"


def load_image_documents(file_path: str) -> List[Document]:
    """
    Load image documents and store as base64 for multimodal models
    
    Args:
        file_path: Path to the image file
        
    Returns:
        List of loaded documents with metadata including base64 image data
        
    Raises:
        ValueError: If image cannot be processed
        ImportError: If required dependencies are not installed
    """
    logger.info(f"Processing image for multimodal model: {file_path}")
    
    try:
        from PIL import Image
    except ImportError:
        logger.error("Pillow not installed.")
        raise ImportError(
            "Pillow is required for image processing. "
            "Install with: pip install Pillow"
        )
    
    try:
        # Open image to get dimensions
        image = Image.open(file_path)
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Encode image to base64
        base64_image = encode_image_file_to_base64(file_path)
        
        # Extract file metadata
        file_metadata = extract_file_metadata(file_path, "image")
        
        # Add image-specific metadata including base64 data
        file_metadata.update({
            "image_width": image.width,
            "image_height": image.height,
            "image_mode": image.mode,
            "base64_image": base64_image,  # Store base64 for multimodal processing
            "is_multimodal": True  # Flag to indicate this is an image for multimodal models
        })
        
        # Create document with descriptive content for vector store
        content = f"[IMAGE: {os.path.basename(file_path)} - {image.width}x{image.height} pixels]"
        
        doc = Document(
            page_content=content,
            metadata=file_metadata
        )
        
        logger.info(f"Successfully processed image for multimodal model: {file_path} ({image.width}x{image.height})")
        return [doc]
        
    except Exception as e:
        logger.error(f"Failed to process image: {file_path}, Error: {str(e)}")
        raise ValueError(f"Failed to process image: {str(e)}")


def load_documents(file_path: str) -> List[Document]:
    """
    Load documents from various file formats (PDF, Word, Image)
    
    Args:
        file_path: Path to the file
        
    Returns:
        List of loaded documents with metadata
        
    Raises:
        ValueError: If file type is not supported or content cannot be loaded
    """
    file_type = get_file_type(file_path)
    
    logger.info(f"Loading document of type '{file_type}': {file_path}")
    
    if file_type == "pdf":
        return load_pdf_documents(file_path)
    elif file_type == "word":
        return load_word_documents(file_path)
    elif file_type == "image":
        return load_image_documents(file_path)
    else:
        ext = get_file_extension(file_path)
        logger.error(f"Unsupported file type: {ext}")
        raise ValueError(
            f"Unsupported file type: '.{ext}'. "
            f"Supported formats: PDF, Word (DOCX/DOC), Images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP)"
        )


def chunk_documents(raw_documents, chunk_size: int = DEFAULT_CHUNK_SIZE, 
                    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
    """
    Chunk the documents into smaller parts while preserving metadata
    
    Args:
        raw_documents: List of documents to chunk
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of document chunks with preserved metadata
        
    Raises:
        ValueError: If no documents to chunk or chunking produces no results
    """
    logger.info(f"Chunking {len(raw_documents)} documents with size={chunk_size}, overlap={chunk_overlap}")
    
    if not raw_documents:
        logger.error("No documents to chunk. The document may be empty.")
        raise ValueError("No documents to chunk. The document may be empty.")
    
    text_processor = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", ", ", " ", ""]  # Better semantic splitting
    )
    chunks = text_processor.split_documents(raw_documents)
    
    if not chunks:
        logger.error("Chunking produced no results. The document may contain no text.")
        raise ValueError("Chunking produced no results. The document may contain no text.")
    
    logger.info(f"Created {len(chunks)} chunks from {len(raw_documents)} documents")
    
    # Add chunk index to metadata for tracking
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["total_chunks"] = len(chunks)
    
    logger.debug(f"Successfully enriched all chunks with metadata")
    return chunks


def format_docs_with_metadata(docs: List[Document]) -> tuple[str, List[Dict[str, Any]]]:
    """
    Format retrieved documents into a context string with metadata tracking
    
    Args:
        docs: List of documents to format
        
    Returns:
        Tuple of (formatted context string, list of source metadata)
    """
    formatted_chunks = []
    sources = []
    
    for i, doc in enumerate(docs, 1):
        # Build source metadata
        source_info = {
            "chunk_number": i,
            "content": doc.page_content,
            "metadata": doc.metadata.copy()
        }
        sources.append(source_info)
        
        # Format with metadata header
        chunk_header = f"--- Source {i} ---"
        
        # Add metadata info if available
        meta_parts = []
        if doc.metadata.get("filename"):
            meta_parts.append(f"File: {doc.metadata['filename']}")
        if doc.metadata.get("page_number"):
            meta_parts.append(f"Page: {doc.metadata['page_number']}")
        if doc.metadata.get("section_number"):
            meta_parts.append(f"Section: {doc.metadata['section_number']}")
        if doc.metadata.get("file_type"):
            meta_parts.append(f"Type: {doc.metadata['file_type']}")
        if doc.metadata.get("chunk_index") is not None:
            meta_parts.append(f"Chunk: {doc.metadata['chunk_index'] + 1}/{doc.metadata.get('total_chunks', '?')}")
        
        if meta_parts:
            chunk_header += f"\n[{' | '.join(meta_parts)}]"
        
        formatted_chunks.append(f"{chunk_header}\n\n{doc.page_content}")
    
    return "\n\n".join(formatted_chunks), sources


def get_unique_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract unique source documents from retrieved chunks
    
    Args:
        sources: List of source metadata from format_docs_with_metadata
        
    Returns:
        List of unique source files with their page ranges
    """
    source_files = {}
    
    for source in sources:
        filename = source["metadata"].get("filename", "Unknown")
        file_type = source["metadata"].get("file_type", "Document")
        page = source["metadata"].get("page_number")
        section = source["metadata"].get("section_number")
        
        if filename not in source_files:
            source_files[filename] = {
                "filename": filename,
                "file_type": file_type,
                "pages": set(),
                "sections": set(),
                "chunks": 0
            }
        
        if page:
            source_files[filename]["pages"].add(page)
        if section:
            source_files[filename]["sections"].add(section)
        source_files[filename]["chunks"] += 1
    
    # Convert to list and format pages/sections
    unique_sources = []
    for filename, data in source_files.items():
        pages = sorted(data["pages"]) if data["pages"] else []
        sections = sorted(data["sections"]) if data["sections"] else []
        
        source_info = {
            "filename": filename,
            "file_type": data["file_type"],
            "chunks_used": data["chunks"],
        }
        
        # Add page range for PDFs
        if pages:
            source_info["page_range"] = f"Pages {min(pages)}-{max(pages)}"
        
        # Add section info for Word docs
        if sections:
            source_info["sections"] = f"Sections {min(sections)}-{max(sections)}"
        
        unique_sources.append(source_info)
    
    return unique_sources


