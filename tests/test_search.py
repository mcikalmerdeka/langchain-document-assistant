"""Direct Tavily search behavior."""

from __future__ import annotations

import pytest

from docuschat import search
from docuschat.search import (
    ExternalSearchError,
    external_search_available,
    search_external,
)


def test_availability_reads_env(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    assert external_search_available() is True

    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr("streamlit.secrets", {})
    assert external_search_available() is False


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(search, "external_search_available", lambda: False)
    with pytest.raises(ExternalSearchError):
        search_external("query")


def test_search_normalizes_list(monkeypatch):
    class FakeTavilySearch:
        def __init__(self, max_results=3):
            self.max_results = max_results

        def invoke(self, payload):
            return [{"title": "Doc", "url": "https://example.com", "content": "Fact"}]

    monkeypatch.setattr(search, "TavilySearch", FakeTavilySearch)
    monkeypatch.setattr(search, "external_search_available", lambda: True)

    result = search_external("query")
    assert "Doc" in result
    assert "https://example.com" in result
    assert "Fact" in result


def test_search_returns_string(monkeypatch):
    class FakeTavilySearch:
        def __init__(self, max_results=3):
            pass

        def invoke(self, payload):
            return "plain result"

    monkeypatch.setattr(search, "TavilySearch", FakeTavilySearch)
    monkeypatch.setattr(search, "external_search_available", lambda: True)
    assert search_external("query") == "plain result"
