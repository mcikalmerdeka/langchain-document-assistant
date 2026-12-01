"""About and model-card content."""

from __future__ import annotations

import streamlit as st


def render_about() -> None:
    """Render the app's model card, privacy notes, and limitations."""
    st.markdown("**Model card**")
    st.markdown(
        "- **GPT-6 Luna** · `gpt-6-luna` (OpenAI)\n"
        "- **Claude Haiku 5.5** · `claude-haiku-5-5` (Anthropic)\n"
        "- **Reasoning effort** · None / Low / Medium / High; default Low\n"
        "- **Embeddings** · `text-embedding-3-large` (OpenAI)\n"
        "- **External search** · Tavily, only when the fallback is used"
    )

    st.markdown("**Privacy**")
    st.markdown(
        "- Document text is sent to the selected model provider.\n"
        "- Queries are sent to Tavily only when the web fallback runs.\n"
        "- Chroma embeddings persist locally; memory mode lasts one session.\n"
        "- Uploaded images are cached under `data/images/`."
    )

    st.markdown("**Limitations**")
    st.markdown(
        "- Model answers can be wrong; the sources show the evidence.\n"
        "- `.doc` is not supported; use `.docx`.\n"
        "- Older image documents indexed with base64 metadata lose vision context.\n"
        "- No hybrid search or reranking; retrieval uses semantic similarity."
    )

    st.markdown("**Author**")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka**\n\n"
        "[Email](mailto:mcikalmerdeka@gmail.com) · "
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )
    st.caption(
        "Switch between light and dark themes from the app menu "
        "(⋮ → Settings → Theme)."
    )
