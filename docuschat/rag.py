"""Retrieval, follow-up condensation, and answer generation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever

from .config import MAX_HISTORY_MESSAGES
from .documents import format_docs_with_metadata, image_to_base64
from .logging_config import get_logger
from .prompts import (
    CONDENSE_INSTRUCTIONS,
    DOCUMENT_ONLY_INSTRUCTIONS,
    ENHANCED_INSTRUCTIONS,
    EXTERNAL_SEARCH_INSTRUCTIONS,
    SYSTEM_PROMPT,
)
from .search import search_external

logger = get_logger("rag")

EXTERNAL_SEARCH_MARKER = "[EXTERNAL_SEARCH_NEEDED]"
FALLBACK_ANSWER = "I don't have sufficient information to answer this query."


@dataclass
class AnswerResult:
    """The answer plus the evidence the UI needs to render."""

    answer: str
    sources: list[dict[str, Any]]
    standalone_question: str
    used_external_search: bool


def _response_text(response) -> str:
    text = getattr(response, "text", None)
    if text:
        return text

    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part)

    return str(response)


def _history_messages(history: list[dict[str, Any]]) -> list:
    messages: list = []
    for message in history[-MAX_HISTORY_MESSAGES:]:
        content = str(message.get("content", ""))
        if not content:
            continue
        if message.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif message.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def format_sources_for_display(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group retrieved chunks by file for the sources UI."""
    file_chunks: dict[str, dict[str, Any]] = {}

    for source in sources:
        metadata = source.get("metadata", {})
        filename = metadata.get("filename") or Path(
            str(metadata.get("source", "Unknown file"))
        ).name
        entry = file_chunks.setdefault(
            filename,
            {
                "chunks": [],
                "file_type": metadata.get("file_type", "Document"),
                "pages": set(),
                "sections": set(),
            },
        )
        entry["chunks"].append(
            {
                "chunk_number": source.get("chunk_number", len(entry["chunks"]) + 1),
                "content": source.get("content", ""),
                "page_number": metadata.get("page_number"),
                "section_number": metadata.get("section_number"),
                "chunk_index": metadata.get("chunk_index"),
                "total_chunks": metadata.get("total_chunks"),
            }
        )
        if metadata.get("page_number") is not None:
            entry["pages"].add(metadata["page_number"])
        if metadata.get("section_number") is not None:
            entry["sections"].add(metadata["section_number"])

    formatted: list[dict[str, Any]] = []
    for filename, data in sorted(file_chunks.items()):
        source_data: dict[str, Any] = {
            "filename": filename,
            "file_type": data["file_type"],
            "chunks_used": len(data["chunks"]),
            "chunks": sorted(data["chunks"], key=lambda chunk: chunk["chunk_number"]),
        }
        if data["pages"]:
            pages = sorted(data["pages"])
            source_data["page_range"] = f"Pages {pages[0]}-{pages[-1]}"
        if data["sections"]:
            sections = sorted(data["sections"])
            source_data["sections"] = f"Sections {sections[0]}-{sections[-1]}"
        formatted.append(source_data)

    return formatted


def clean_answer(text: str) -> str:
    """Remove the external-search marker and normalize whitespace."""
    cleaned = text.replace(EXTERNAL_SEARCH_MARKER, "").strip()
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines() if line.strip())
    return cleaned or FALLBACK_ANSWER


def condense_question(
    question: str,
    history: list[dict[str, Any]],
    model: BaseChatModel,
) -> str:
    """Rewrite a follow-up into a standalone retrieval query."""
    if not history:
        return question

    messages = [
        *_history_messages(history),
        HumanMessage(
            content=(
                f"{CONDENSE_INSTRUCTIONS}\n\n"
                f"Follow-up question: {question}\n\n"
                "Standalone question:"
            )
        ),
    ]

    try:
        response = model.invoke(messages)
        rewritten = _response_text(response).strip()
        return rewritten or question
    except Exception:
        logger.exception("Could not condense the follow-up question")
        return question


def extract_images_from_docs(sources: list[dict[str, Any]]) -> list[str]:
    """Return base64 data URIs for retrieved image documents."""
    images: list[str] = []
    for source in sources:
        metadata = source.get("metadata", {})
        if not metadata.get("is_multimodal"):
            continue
        image = image_to_base64(metadata)
        if image:
            images.append(image)
    return images


def _build_messages(
    question: str,
    context: str,
    history: list[dict[str, Any]],
    images: list[str],
    external_search_enabled: bool,
    external_context: str | None = None,
) -> list:
    if external_context:
        instructions = ENHANCED_INSTRUCTIONS
    elif external_search_enabled:
        instructions = EXTERNAL_SEARCH_INSTRUCTIONS
    else:
        instructions = DOCUMENT_ONLY_INSTRUCTIONS

    text = (
        f"{instructions}\n\n"
        f"Document context:\n{context}\n\n"
        f"Question: {question}"
    )
    if external_context:
        text += f"\n\nExternal search results:\n{external_context}"

    messages: list = [SystemMessage(content=SYSTEM_PROMPT)]
    messages.extend(_history_messages(history))

    if images:
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        content.extend(
            {"type": "image_url", "image_url": {"url": image}} for image in images
        )
        messages.append(HumanMessage(content=content))
    else:
        messages.append(HumanMessage(content=text))

    return messages


def generate_answer(
    question: str,
    retriever: BaseRetriever,
    model: BaseChatModel,
    condense_model: BaseChatModel | None = None,
    chat_history: list[dict[str, Any]] | None = None,
    external_search_enabled: bool = True,
    external_search_available: bool = True,
    on_status: Callable[[str], None] | None = None,
) -> AnswerResult:
    """Retrieve context, answer, and optionally fall back to Tavily."""
    history = chat_history or []
    standalone_question = condense_question(
        question,
        history,
        condense_model or model,
    )

    documents: list[Document] = retriever.invoke(standalone_question)
    context, sources = format_docs_with_metadata(documents)
    images = extract_images_from_docs(sources)

    messages = _build_messages(
        standalone_question,
        context,
        history,
        images,
        external_search_enabled,
    )
    answer = _response_text(model.invoke(messages))
    used_external_search = False

    if (
        external_search_enabled
        and external_search_available
        and answer.lstrip().startswith(EXTERNAL_SEARCH_MARKER)
    ):
        if on_status:
            on_status("Document context is thin. Searching the web…")
        try:
            external_context = search_external(standalone_question)
            messages = _build_messages(
                standalone_question,
                context,
                history,
                images,
                external_search_enabled,
                external_context=external_context,
            )
            answer = _response_text(model.invoke(messages))
            used_external_search = True
        except Exception:
            logger.exception("External search failed; using the document answer")
            if on_status:
                on_status("External search failed. Using the document answer.")

    return AnswerResult(
        answer=clean_answer(answer),
        sources=format_sources_for_display(sources),
        standalone_question=standalone_question,
        used_external_search=used_external_search,
    )
