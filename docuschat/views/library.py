"""Document library: upload, index, inspect, and clear."""

from __future__ import annotations

import streamlit as st

from ..config import ALL_SUPPORTED_EXTENSIONS
from ..documents import DocumentLoadError, chunk_documents, load_uploaded_files
from ..logging_config import get_logger
from ..ui import format_bytes

logger = get_logger("library")


def index_uploaded_files(files, store) -> bool:
    """Filter duplicates, load, chunk, and index files.

    Returns True when at least one new document was indexed.
    """
    if not files:
        st.warning("Choose at least one file to index.")
        return False

    skipped = [file.name for file in files if store.has_document(file.name)]
    new_files = [file for file in files if not store.has_document(file.name)]

    if skipped:
        st.toast("Already indexed: " + ", ".join(skipped))
    if not new_files:
        return False

    with st.status("Indexing documents…", expanded=True) as status:
        status.update(label="Loading documents…")
        try:
            result = load_uploaded_files(new_files)
        except DocumentLoadError as exc:
            status.update(label="Could not load documents", state="error")
            st.error(str(exc))
            return False

        status.update(label="Chunking documents…")
        try:
            chunks = chunk_documents(result.documents)
        except ValueError as exc:
            status.update(label="Could not chunk documents", state="error")
            st.error(str(exc))
            return False

        status.update(label="Embedding and storing…")
        try:
            store.add_documents(chunks)
        except Exception as exc:
            logger.exception("Failed to index documents")
            status.update(label="Could not index documents", state="error")
            st.error(f"Could not index documents: {exc}")
            return False

        status.update(label="Indexed", state="complete")

    if result.errors:
        st.warning("Some files failed:\n" + "\n".join(result.errors))
    st.toast(f"Indexed {len(result.loaded_files)} document(s).")
    return True


def render_document_table(documents) -> None:
    """Render the indexed-document summary table."""
    rows = [
        {
            "File": document.filename,
            "Type": document.file_type,
            "Location": (
                f"Pages {document.pages[0]}-{document.pages[-1]}"
                if document.pages
                else (
                    f"Sections {document.sections[0]}-{document.sections[-1]}"
                    if document.sections
                    else "—"
                )
            ),
            "Chunks": document.chunks,
            "Size": format_bytes(document.size_bytes),
            "Indexed": document.indexed_at or "—",
        }
        for document in documents
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Chunks": st.column_config.NumberColumn("Chunks", format="%d"),
            "Size": st.column_config.TextColumn("Size", width="small"),
        },
    )


@st.dialog("Clear document library")
def confirm_clear_library(store) -> None:
    """Confirm the destructive library reset."""
    st.warning(
        "This removes every indexed document from the current store and clears "
        "the chat history."
    )
    left, right = st.columns(2)
    if left.button("Clear everything", type="primary"):
        store.clear()
        st.session_state.setdefault("messages", [])
        st.session_state.messages = []
        st.session_state.pop("pending_prompt", None)
        st.rerun()
    if right.button("Cancel"):
        st.rerun()


def render_library_expander(store) -> None:
    """Render the add-documents form and indexed-document table."""
    documents = store.list_documents()

    with st.expander(f"Documents · {len(documents)}", icon=":material/library_books:"):
        with st.form("index_more_documents"):
            uploaded = st.file_uploader(
                "Add documents",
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

        render_document_table(documents)

        if store.backend_label == "Persistent (Chroma)":
            st.caption("Documents persist locally across sessions.")
        else:
            st.caption("Documents are available for this session only.")

        if st.button(
            "Clear library",
            icon=":material/delete_sweep:",
            type="tertiary",
        ):
            confirm_clear_library(store)
