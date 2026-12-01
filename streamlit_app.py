"""DocuChat AI — single Streamlit entry point."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

from docuschat.config import get_api_key
from docuschat.logging_config import setup_logger
from docuschat.models import MODELS, MissingAPIKeyError, build_language_model
from docuschat.search import external_search_available
from docuschat.store import ChromaStore, MemoryStore
from docuschat.views import (
    confirm_clear_library,
    render_about,
    render_chat,
    render_library_expander,
    render_onboarding,
)

load_dotenv()
setup_logger()

st.set_page_config(
    page_title="DocuChat AI",
    page_icon=":material/description:",
    layout="wide",
)


def init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("model_choice", "GPT-6 Luna")
    st.session_state.setdefault("effort", "Low")
    st.session_state.setdefault("external_search_enabled", external_search_available())
    st.session_state.setdefault("document_store", None)


@st.cache_resource
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=get_api_key("OPENAI_API_KEY"),
        model="text-embedding-3-large",
    )


@st.cache_resource
def get_language_model(model_label: str, effort_label: str):
    return build_language_model(model_label, effort_label)


def build_store(embeddings):
    if os.getenv("DOCUCHAT_STORAGE", "chroma").strip().lower() == "memory":
        return MemoryStore(embeddings)
    return ChromaStore(embeddings)


def get_store():
    if st.session_state.get("document_store") is None:
        if not get_api_key("OPENAI_API_KEY"):
            return None
        try:
            st.session_state.document_store = build_store(get_embeddings())
        except Exception as exc:  # noqa: BLE001 - show a setup error instead of a traceback
            st.error(f"Could not initialize the document store: {exc}")
            st.stop()
    return st.session_state.get("document_store")


def render_setup_panel() -> None:
    st.error("OpenAI API key is not configured, so documents cannot be indexed.")
    st.code(
        "OPENAI_API_KEY=sk-...\n"
        "ANTHROPIC_API_KEY=sk-ant-...\n"
        "TAVILY_API_KEY=tvly-...\n"
        "DOCUCHAT_STORAGE=chroma",
        language="bash",
    )
    st.caption(
        "Create a `.env` file in the project root or add these keys to "
        "Streamlit secrets."
    )


def clear_chat() -> None:
    st.session_state.messages = []
    st.toast("Chat cleared")


def render_sidebar(store):
    with st.sidebar:
        st.selectbox("Model", list(MODELS), key="model_choice")
        spec = MODELS[st.session_state.model_choice]

        effort_options = [level.title() for level in spec.effort_levels]
        if st.session_state.effort not in effort_options:
            st.session_state.effort = spec.default_effort.title()

        st.segmented_control("Reasoning effort", effort_options, key="effort")
        st.caption(
            "Effort controls reasoning depth. Low is the default; higher levels "
            "are slower and cost more."
        )

        available = external_search_available()
        if not available:
            st.session_state.external_search_enabled = False
        st.toggle(
            "External search fallback",
            key="external_search_enabled",
            disabled=not available,
        )
        if not available:
            st.caption("Add `TAVILY_API_KEY` to enable web fallback.")

        st.button(
            "Clear chat",
            icon=":material/delete_sweep:",
            type="tertiary",
            on_click=clear_chat,
        )

        documents = store.list_documents()
        if st.button(
            "Clear library",
            icon=":material/library_books:",
            type="tertiary",
            disabled=not documents,
        ):
            confirm_clear_library(store)

        with st.expander("About", icon=":material/info:"):
            render_about()

    return (
        st.session_state.model_choice,
        st.session_state.effort,
        st.session_state.external_search_enabled,
    )


def render_header(
    store,
    model_label: str,
    effort_label: str,
    external_enabled: bool,
) -> None:
    st.title("DocuChat AI")
    st.caption(
        "Ask questions across your documents, with citations and an optional "
        "web fallback."
    )

    documents = store.list_documents()
    chunks = sum(document.chunks for document in documents)

    with st.container(horizontal=True):
        st.badge(
            f"{model_label} · {effort_label}",
            icon=":material/model_training:",
            color="blue",
        )
        st.badge(store.backend_label, icon=":material/database:", color="gray")
        st.badge(
            "Web fallback on" if external_enabled else "Document only",
            icon=":material/language:",
            color="green" if external_enabled else "gray",
        )
        if documents:
            st.badge(
                f"{len(documents)} docs · {chunks} chunks",
                icon=":material/library_books:",
                color="gray",
            )


init_session_state()
store = get_store()

if store is None:
    render_setup_panel()
    st.stop()

model_label, effort_label, external_enabled = render_sidebar(store)
render_header(store, model_label, effort_label, external_enabled)

if not store.list_documents():
    render_onboarding(store)
else:
    render_library_expander(store)
    try:
        model = get_language_model(model_label, effort_label)
        condense_model = get_language_model(model_label, "None")
    except MissingAPIKeyError as exc:
        st.error(str(exc))
        st.stop()

    render_chat(store, model, condense_model, external_enabled)
