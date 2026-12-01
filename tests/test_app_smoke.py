"""Smoke tests that boot the Streamlit app without network calls."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from streamlit.testing.v1 import AppTest

from docuschat.store import MemoryStore

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture
def configured_env(monkeypatch):
    monkeypatch.setenv("DOCUCHAT_STORAGE", "memory")
    monkeypatch.setattr(
        "docuschat.config.get_secret",
        lambda name: (
            "test-key"
            if name in {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
            else None
        ),
    )


def test_app_boots_onboarding(configured_env):
    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.run()

    assert not app.exception
    assert app.title[0].value == "DocuChat AI"
    assert app.get("file_uploader")


def test_app_boots_with_seeded_documents(configured_env, fake_embeddings):
    store = MemoryStore(fake_embeddings)
    store.add_documents(
        [
            Document(
                page_content="Document fact",
                metadata={
                    "filename": "a.pdf",
                    "file_type": "PDF",
                    "page_number": 1,
                },
            )
        ]
    )

    app = AppTest.from_file(str(APP_PATH), default_timeout=60)
    app.session_state["document_store"] = store
    app.session_state["messages"] = []
    app.run()

    assert not app.exception
    assert app.chat_input
