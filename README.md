# DocuChat AI

A Streamlit document assistant that answers questions across PDFs, Word `.docx` files, and images. It uses retrieval-augmented generation, shows the sources behind each answer, and can fall back to a live web search when your documents do not contain enough information.

## Features

- **Multi-format ingestion** — PDF, `.docx`, and images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP).
- **Grounded answers with citations** — every response exposes the files, pages or sections, and chunks it used.
- **Conversational follow-ups** — a follow-up question is rewritten into a standalone retrieval query before searching.
- **Optional web fallback** — Tavily search runs only when the document context is insufficient.
- **Two current cloud models** — GPT-6 Luna (OpenAI) and Claude Haiku 5.5 (Anthropic), with a reasoning-effort setting.
- **Persistent or session storage** — Chroma by default; in-memory mode for cloud deployments.
- **Native theming** — Paper & Ink light and dark themes, no custom CSS.
- **Focused test suite** — document, store, RAG, search, and app smoke tests.

## Models and effort

| Model | Provider | Model ID | Notes |
|---|---|---|---|
| GPT-6 Luna | OpenAI | `gpt-6-luna` | Text + image input; `reasoning_effort` |
| Claude Haiku 5.5 | Anthropic | `claude-haiku-5-5` | Text + image input; adaptive thinking via `effort` |

The sidebar exposes **None**, **Low**, **Medium**, and **High** effort. The default is **Low**. Higher effort levels are slower and cost more. The app does not send sampling parameters such as `temperature` to either model.

Embeddings use OpenAI `text-embedding-3-large`, so an OpenAI key is required even when Claude is the selected chat model.

## Project structure

```
streamlit_app.py              # single entry point and composition root
.streamlit/config.toml        # Paper & Ink light/dark theme
docuschat/
  config.py                   # paths, constants, secret lookup
  logging_config.py           # console + logs/app.log
  models.py                   # model registry and effort-aware construction
  prompts.py                  # system, RAG, enhanced, and condense prompts
  documents.py                # loaders, chunking, metadata, image cache
  store.py                    # ChromaStore and MemoryStore
  rag.py                      # retrieval, follow-ups, answers, sources
  search.py                   # direct Tavily search
  ui.py                       # shared formatting and source rendering
  views/
    onboarding.py             # first-run upload
    library.py                # add documents, indexed table, clear library
    chat.py                   # chat history, suggestions, answers
    about.py                  # model card, privacy, limitations
tests/                        # pytest suite
data/                         # sample documents and image cache
chroma_db/                    # persistent Chroma data (gitignored)
logs/                         # application log (gitignored)
```

## Quick start

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure credentials

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-proj-...
ANTHROPIC_API_KEY=sk-ant-...
TAVILY_API_KEY=tvly-...          # optional, enables the web fallback
DOCUCHAT_STORAGE=chroma          # or "memory"
```

Streamlit secrets are also supported for cloud deployments.

### 3. Run the app

```bash
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`, upload your first document, and ask a question.

## Storage modes

- **Chroma (default)** — documents persist locally in `chroma_db/` across sessions.
- **Memory** — set `DOCUCHAT_STORAGE=memory` for per-session storage. Use this on Streamlit Community Cloud or any ephemeral environment.

Images are cached under `data/images/`; only a small metadata pointer is stored in the vector database.

## Usage

1. Upload one or more documents and press **Index documents**.
2. Ask a question in the chat input, or pick a suggested question.
3. Open **Sources** under an answer to inspect the files, pages or sections, and chunks.
4. Use **Add documents** to grow the library.
5. Use **Clear chat** or **Clear library** from the sidebar when you want a fresh start.

Supported formats:

| Format | Extensions | Notes |
|---|---|---|
| PDF | `.pdf` | Page-aware citations |
| Word | `.docx` | Paragraphs, tables, and sections |
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.tiff`, `.webp` | Sent to vision-capable models |

Legacy `.doc` files are not supported; save them as `.docx` first.

## Privacy

- Document text is sent to the selected model provider (OpenAI or Anthropic).
- Queries are sent to Tavily only when the web fallback runs.
- Chroma embeddings persist locally; memory mode keeps documents for one session.
- Uploaded images are cached under `data/images/`.
- API keys are read from `.env` or Streamlit secrets and are never logged.

## Tests and checks

```bash
uv run pytest
uv run ruff check .
```

The smoke tests boot the app with a dummy key in memory mode and make no network calls.

## Limitations

- Model answers can be wrong; citations show the evidence to verify.
- Retrieval quality depends on document structure, chunking, and the embedding model.
- No hybrid search or reranking; retrieval uses semantic similarity plus the web fallback.
- Older image documents indexed with base64 metadata lose vision context after the migration.
- Streaming responses are not implemented; the app shows progress with `st.status`.

## Author

Developed by **Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

[Email](mailto:mcikalmerdeka@gmail.com) · [GitHub](https://github.com/mcikalmerdeka) · [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
