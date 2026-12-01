"""Chat history, suggestions, and answer generation."""

from __future__ import annotations

import streamlit as st

from ..logging_config import get_logger
from ..rag import generate_answer
from ..search import external_search_available
from ..ui import SUGGESTED_QUESTIONS, render_sources

logger = get_logger("chat")


def _process_prompt(prompt: str, store, model, condense_model, external_search_enabled: bool) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages[:-1]

    with st.chat_message("assistant"), st.status(
        "Searching your documents…", expanded=False
    ) as status:
        try:
            result = generate_answer(
                prompt,
                store.create_retriever(),
                model,
                condense_model=condense_model,
                chat_history=history,
                external_search_enabled=external_search_enabled,
                external_search_available=external_search_available(),
                on_status=lambda message: status.update(label=message),
            )
        except Exception as exc:
            logger.exception("Answer generation failed")
            status.update(label="Could not answer", state="error")
            st.error(f"Could not answer: {exc}")
            return

        st.markdown(result.answer)
        if result.used_external_search:
            st.caption(":material/language: Includes web results")
        render_sources(result.sources)
        status.update(label="Answer ready", state="complete")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "sources": result.sources,
            "used_external_search": result.used_external_search,
        }
    )


def render_chat(store, model, condense_model, external_search_enabled: bool) -> None:
    """Render the conversation and handle the next user turn."""
    st.session_state.setdefault("messages", [])

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                render_sources(message["sources"])

    if not st.session_state.messages:
        suggestion = st.pills(
            "Suggested questions",
            SUGGESTED_QUESTIONS,
            label_visibility="collapsed",
        )
        if suggestion:
            _process_prompt(
                suggestion,
                store,
                model,
                condense_model,
                external_search_enabled,
            )
            return

    prompt = st.chat_input("Ask a question about your documents…")
    if prompt:
        _process_prompt(
            prompt,
            store,
            model,
            condense_model,
            external_search_enabled,
        )
