"""Configuration and logging behavior."""

from __future__ import annotations

from docuschat.config import (
    ALL_SUPPORTED_EXTENSIONS,
    IMAGE_CACHE_DIR,
    PROJECT_ROOT,
    get_secret,
)
from docuschat.logging_config import setup_logger


def test_project_paths_are_absolute():
    assert PROJECT_ROOT.is_absolute()
    assert IMAGE_CACHE_DIR == PROJECT_ROOT / "data" / "images"
    assert "doc" not in ALL_SUPPORTED_EXTENSIONS
    assert "docx" in ALL_SUPPORTED_EXTENSIONS


def test_get_secret_prefers_environment(monkeypatch):
    monkeypatch.setenv("DOCUCHAT_TEST_SECRET", "env-value")
    monkeypatch.setattr("streamlit.secrets", {"DOCUCHAT_TEST_SECRET": "secrets-value"})
    assert get_secret("DOCUCHAT_TEST_SECRET") == "env-value"


def test_get_secret_falls_back_to_streamlit_secrets(monkeypatch):
    monkeypatch.delenv("DOCUCHAT_TEST_SECRET", raising=False)
    monkeypatch.setattr("streamlit.secrets", {"DOCUCHAT_TEST_SECRET": "secrets-value"})
    assert get_secret("DOCUCHAT_TEST_SECRET") == "secrets-value"


def test_get_secret_returns_none_when_missing(monkeypatch):
    monkeypatch.delenv("DOCUCHAT_TEST_SECRET", raising=False)
    monkeypatch.setattr("streamlit.secrets", {})
    assert get_secret("DOCUCHAT_TEST_SECRET") is None


def test_setup_logger_does_not_duplicate_handlers(tmp_path):
    logger = setup_logger("test_logger", log_file=tmp_path / "app.log")
    count = len(logger.handlers)
    setup_logger("test_logger", log_file=tmp_path / "app.log")
    assert len(logger.handlers) == count
