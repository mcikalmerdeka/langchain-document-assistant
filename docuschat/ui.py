"""Shared presentation helpers for DocuChat."""

from __future__ import annotations

import streamlit as st

SUGGESTED_QUESTIONS = [
    "Summarize this document.",
    "What are the key findings?",
    "List the main topics.",
    "What questions does this document answer?",
]

_FILE_ICONS = {
    "PDF": ":material/picture_as_pdf:",
    "WORD": ":material/description:",
    "IMAGE": ":material/image:",
}


def file_icon(file_type: str) -> str:
    """Return a Material icon for a document type."""
    return _FILE_ICONS.get(str(file_type).upper(), ":material/insert_drive_file:")


def format_bytes(size: int | None) -> str:
    """Format a byte count for the document table."""
    if size is None:
        return "—"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def source_location(source: dict) -> str:
    """Return a human-readable page or section range."""
    return source.get("page_range") or source.get("sections") or "—"


def render_sources(sources: list[dict]) -> None:
    """Render a compact source table and per-file chunk previews."""
    if not sources:
        st.caption("No sources were returned for this answer.")
        return

    rows = [
        {
            "File": source["filename"],
            "Type": source["file_type"],
            "Location": source_location(source),
            "Chunks": source["chunks_used"],
        }
        for source in sources
    ]
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Chunks": st.column_config.NumberColumn("Chunks", format="%d"),
        },
    )

    for source in sources:
        label = (
            f"{file_icon(source['file_type'])} {source['filename']} · "
            f"{source['chunks_used']} chunk(s)"
        )
        with st.expander(label):
            for chunk in source.get("chunks", []):
                location = ""
                if chunk.get("page_number"):
                    location = f" · page {chunk['page_number']}"
                elif chunk.get("section_number"):
                    location = f" · section {chunk['section_number']}"
                st.caption(f"Chunk {chunk['chunk_number']}{location}")
                content = str(chunk.get("content", ""))
                if len(content) > 800:
                    content = content[:800] + "\n\n… (truncated)"
                st.text(content)
