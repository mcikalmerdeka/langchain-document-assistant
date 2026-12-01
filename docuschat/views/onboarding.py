"""First-run onboarding and document upload."""

from __future__ import annotations

import streamlit as st

from ..config import ALL_SUPPORTED_EXTENSIONS
from .library import index_uploaded_files

_FORMAT_CARDS = [
    (":material/picture_as_pdf:", "PDF", "Page-aware citations"),
    (":material/description:", "Word", "`.docx` sections and tables"),
    (":material/image:", "Images", "Vision-model analysis"),
]


def render_onboarding(store) -> None:
    """Render the first-run upload card and format guidance."""
    with st.container(border=True):
        st.subheader("Add your first document")
        st.caption(
            "Upload PDFs, Word `.docx` files, or images. Index them once, then "
            "ask questions with citations."
        )
        with st.form("index_first_documents"):
            uploaded = st.file_uploader(
                "Documents",
                type=ALL_SUPPORTED_EXTENSIONS,
                accept_multiple_files=True,
                help="PDF, Word .docx, and images.",
            )
            submitted = st.form_submit_button(
                "Index documents",
                type="primary",
                icon=":material/library_add:",
            )

        if submitted and index_uploaded_files(uploaded, store):
            st.rerun()

    columns = st.columns(3, gap="medium")
    for column, (icon, title, description) in zip(columns, _FORMAT_CARDS):
        with column.container(border=True):
            st.markdown(f"{icon} **{title}**")
            st.caption(description)

    with st.expander("How it works", icon=":material/route:"):
        st.markdown(
            "1. **Load** each file and enrich it with page or section metadata.\n"
            "2. **Chunk and embed** the text into the selected vector store.\n"
            "3. **Retrieve** the most relevant chunks for your question.\n"
            "4. **Answer** with citations; optionally search the web when the "
            "documents are insufficient."
        )
