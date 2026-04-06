"""
Application settings and constants
"""
import os

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Storage paths
DOCUMENT_STORAGE_PATH = 'data/documents/'
CHROMA_PERSIST_DIR = './chroma_db'
CHROMA_COLLECTION_NAME = 'document_chunks'

# Backwards compatibility
PDF_STORAGE_PATH = DOCUMENT_STORAGE_PATH

# Supported file types
SUPPORTED_FILE_TYPES = {
    'pdf': ['pdf'],
    'word': ['docx', 'doc'],
    'image': ['png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp']
}

# All supported extensions for file uploader
ALL_SUPPORTED_EXTENSIONS = (
    SUPPORTED_FILE_TYPES['pdf'] + 
    SUPPORTED_FILE_TYPES['word'] + 
    SUPPORTED_FILE_TYPES['image']
)

# Embedding model configuration
EMBEDDING_MODEL_NAME = 'text-embedding-3-large'

# Document processing configuration
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVAL_K = 5

# Model options for UI
MODEL_OPTIONS = {
    "GPT-4.1 mini": "gpt-4.1-mini",
    "Claude Haiku 4.5": "claude-haiku-4-5-20251001"
}

# LLM configuration
LLM_TEMPERATURE = 0
LLM_MAX_TOKENS = 1024
