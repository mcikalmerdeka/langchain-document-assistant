"""Application paths, constants, and secret lookup."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
IMAGE_CACHE_DIR = DATA_DIR / "images"
CHROMA_PERSIST_DIR = PROJECT_ROOT / "chroma_db"
CHROMA_COLLECTION_NAME = "document_chunks"
LOG_DIR = PROJECT_ROOT / "logs"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVAL_K = 5
LLM_MAX_TOKENS = 8192
MAX_HISTORY_MESSAGES = 6

SUPPORTED_FILE_TYPES = {
    "pdf": ["pdf"],
    "word": ["docx"],
    "image": ["png", "jpg", "jpeg", "gif", "bmp", "tiff", "webp"],
}

ALL_SUPPORTED_EXTENSIONS = tuple(
    extension
    for extensions in SUPPORTED_FILE_TYPES.values()
    for extension in extensions
)


def get_secret(name: str) -> str | None:
    """Read a secret from the environment, then Streamlit secrets.

    Environment variables win so local `.env` files keep working. The
    Streamlit fallback supports Community Cloud deployments without ever
    logging the value.
    """
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st

        secret = st.secrets.get(name) if hasattr(st.secrets, "get") else st.secrets[name]
        if secret:
            return str(secret)
    except Exception:  # noqa: BLE001 - Streamlit raises several internal secret errors
        return None

    return None


def get_api_key(env_name: str) -> str | None:
    """Return a provider API key without caching it at import time."""
    return get_secret(env_name)
