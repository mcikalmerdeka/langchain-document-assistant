import streamlit as st

def render_app_info_expander():
    """Render the application information expander"""
    return st.expander("ℹ️ About DocuChat AI").markdown(
        """
        - This app allows you to upload research documents and ask questions about their content.
        - **Supported Formats**: PDF, Word (DOCX/DOC), and Images (PNG, JPG, JPEG, GIF, BMP, TIFF, WEBP)
        - **Multi-File Upload**: You can now upload multiple files at once! Select multiple PDFs, Word docs, and images in the file picker.
        - For images, they are processed directly by multimodal AI models (GPT-4o, Claude, etc.) - no OCR needed!
        - The AI assistant will help you find answers to your questions based on the document content.
        - Choose an AI model from the sidebar and upload documents to get started!
        - **🔍 External Search Toggle**: Enable/disable external web search when document context is insufficient
            - **ON**: AI will search external sources for additional information when needed
            - **OFF**: AI will only use information from your uploaded documents
        """
    )

def render_developer_flow_expander():
    """Render the developer execution flow expander"""
    return st.expander("🔧 Application Execution Flow (For Developers)").markdown(
        """
        **1. Document Processing Pipeline:**
        - `document_already_exists()` → Check if file exists in vector store
        - `load_documents_from_memory()` → Auto-detect format and load in-memory:
          - **PDF**: PyMuPDFLoader via temp file (pages)
          - **Word**: python-docx from BytesIO (sections)
          - **Image**: Base64 encoding from BytesIO (for multimodal models)
        - `chunk_documents()` → Split into 1000-char chunks with 200 overlap
        - `index_documents()` → Store embeddings in ChromaDB

        **2. RAG Chain Creation:**
        - `create_retriever()` → Initialize similarity search retriever (k=5)
        - `create_rag_chain()` → Build LCEL chain with chosen prompt template
        - Chain: `{context, query} → prompt → LLM → parser`

        **3. Answer Generation Flow:**
        - `generate_enhanced_answer()` → Main orchestration function
        - Step 1: Get initial response from RAG chain
        - Step 2: Check for `[EXTERNAL_SEARCH_NEEDED]` marker
        - Step 3: If needed & enabled: `lookup()` external search via Tavily
        - Step 4: Combine document + external context using enhanced prompt
        - Step 5: Generate final response and clean formatting

        **4. State Management:**
        - Session state stores chat history
        - ChromaDB persists document embeddings
        - Vector store reused across sessions for same documents
        - **🔒 Files are processed in-memory only - not saved to disk**
        """
    )

def render_inmemory_flow_expander():
    """Render developer execution flow expander for InMemoryVectorStore implementation"""
    return st.expander("🔧 Application Execution Flow (For Developers)").markdown(
        """
        **1. Document Processing Pipeline:**
        - `document_already_exists()` → Check if file exists in InMemoryVectorStore
        - `load_documents_from_memory()` → Auto-detect format and load in-memory:
          - **PDF**: PyMuPDFLoader via temp file (pages)
          - **Word**: python-docx from BytesIO (sections)
          - **Image**: Base64 encoding from BytesIO (for multimodal models)
        - `chunk_documents()` → Split into 1000-char chunks with 200 overlap
        - `index_documents()` → Store embeddings in InMemoryVectorStore

        **2. RAG Chain Creation:**
        - `create_retriever()` → Initialize similarity search retriever (k=5)
        - `create_rag_chain()` → Build LCEL chain with chosen prompt template
        - Chain: `{context, query} → prompt → LLM → parser`

        **3. Answer Generation Flow:**
        - `generate_enhanced_answer()` → Enhanced orchestration function
        - Step 1: Get initial response from RAG chain
        - Step 2: Check for `[EXTERNAL_SEARCH_NEEDED]` marker
        - Step 3: If needed & enabled: `lookup()` external search via Tavily
        - Step 4: Combine document + external context using enhanced prompt
        - Step 5: Generate final response and clean formatting

        **4. Vector Store:**
        - Uses **InMemoryVectorStore** for storing document embeddings
        - Non-persistent, session-based storage (vectors stored in RAM)
        - Unlike ChromaDB, data is lost when the application restarts
        - Suitable for development/testing or when persistence is not required
        - **🔒 Files are processed in-memory only - not saved to disk**
        """
    )

def render_deepseek_flow_expander():
    """Render developer execution flow expander for DeepSeek script"""
    return st.expander("🔧 Application Execution Flow - DeepSeek R1 (For Developers)").markdown(
        """
        **1. Document Processing Pipeline:**
        - `save_uploaded_file()` → Save PDF to `data/pdfs/`
        - `load_pdf_documents()` → Load PDF using PDFPlumberLoader
        - `chunk_documents()` → Split into 1000-char chunks with 200 overlap
        - `index_documents()` → Store embeddings in InMemoryVectorStore

        **2. RAG Chain Creation:**
        - `create_retriever()` → Initialize similarity search retriever (k=5)
        - `create_rag_chain()` → Build LCEL chain with chosen prompt template
        - Chain: `{context, query} → prompt → DeepSeek LLM → parser`

        **3. Answer Generation Flow:**
        - `generate_enhanced_answer()` → Enhanced orchestration function
        - Step 1: Get initial response from RAG chain
        - Step 2: Check for `[EXTERNAL_SEARCH_NEEDED]` marker
        - Step 3: If needed & enabled: `lookup()` external search via Tavily
        - Step 4: Combine document + external context using enhanced prompt
        - Step 5: Generate final response and clean formatting

        **4. Model Configuration:**
        - **Embeddings**: OpenAI text-embedding-3-large (cloud)
        - **Language Model**: DeepSeek R1:1.5b via Ollama (local)
        - **Vector Store**: InMemoryVectorStore (non-persistent)
        - **PDF Loader**: PDFPlumberLoader (alternative to PyMuPDF)
        - **External Search**: Same capabilities as other versions
        """
    )

def render_app_header(title, subtitle=None):
    """Render standardized app header"""
    st.title(title)
    if subtitle:
        st.markdown(f"### {subtitle}")
    st.markdown("---")

def render_model_selector(model_options, default_index=0):
    """Render model selection sidebar"""
    return st.sidebar.selectbox(
        "Choose AI Model",
        list(model_options.keys()),
        index=default_index
    )

def render_external_search_toggle(external_search_available):
    """Render external search toggle with status"""
    external_search_enabled = st.sidebar.checkbox(
        "🔍 Enable External Search",
        value=external_search_available,
        disabled=not external_search_available,
        help="When enabled, the AI will search external sources if document context is insufficient. Requires TAVILY_API_KEY."
    )
    
    # Display status
    if external_search_available:
        if external_search_enabled:
            st.sidebar.success("✅ External Search: ON")
        else:
            st.sidebar.info("📚 Document Only Mode: ON")
    else:
        st.sidebar.warning("⚠️ External Search Unavailable (Missing API Key)")
    
    return external_search_enabled

def render_clear_chat_button():
    """Render clear chat button and handle logic"""
    if st.sidebar.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

def render_file_uploader(file_types=None, help_text="Select documents (PDF, Word, or Image) for analysis. You can upload multiple files at once."):
    """Render file uploader with standard configuration supporting multiple file types

    Args:
        file_types: List of supported file extensions (e.g., ['pdf', 'docx', 'png'])
        help_text: Help text to display
    """
    if file_types is None:
        from config.settings import ALL_SUPPORTED_EXTENSIONS
        file_types = ALL_SUPPORTED_EXTENSIONS

    type_list_str = "/".join(file_types[:3]).upper() + "..." if len(file_types) > 3 else "/".join(file_types).upper()

    return st.file_uploader(
        f"Upload Research Documents ({type_list_str})",
        type=file_types,
        help=help_text,
        accept_multiple_files=True
    )

def display_chat_history():
    """Display chat history from session state with sources"""
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"], avatar="🤖" if message["role"] == "assistant" else None):
            st.write(message["content"])
            
            # Display sources if available (only for assistant messages)
            if message["role"] == "assistant" and "sources" in message and message["sources"]:
                with st.expander("📚 View Sources", expanded=False):
                    st.markdown("**Retrieved from:**")
                    for i, source in enumerate(message["sources"], 1):
                        filename = source.get("filename", "Unknown file")
                        file_type = source.get("file_type", "Document")
                        chunks = source.get("chunks_used", 0)
                        
                        # Get icon based on file type
                        icon = "📄"
                        if "PDF" in file_type:
                            icon = "📑"
                        elif "WORD" in file_type or "DOC" in file_type:
                            icon = "📝"
                        elif "IMAGE" in file_type:
                            icon = "🖼️"
                        
                        st.markdown(f"**{i}.** {icon} `{filename}` ({file_type})")
                        
                        # Display page range if available (PDFs)
                        if source.get("page_range"):
                            st.markdown(f"   - 📄 {source['page_range']}")
                        
                        # Display section info if available (Word docs)
                        if source.get("sections"):
                            st.markdown(f"   - 📋 {source['sections']}")
                        
                        st.markdown(f"   - 🔢 Chunks used: {chunks}")
                        
                        # Display individual chunks with content in expanders
                        if "chunks" in source and source["chunks"]:
                            st.markdown("   **📄 Content:**")
                            for chunk in source["chunks"]:
                                chunk_num = chunk.get("chunk_number", 0)
                                page_num = chunk.get("page_number")
                                section_num = chunk.get("section_number")
                                content = chunk.get("content", "")
                                
                                # Build expander label
                                expander_label = f"      Chunk {chunk_num}"
                                if page_num:
                                    expander_label += f" (Page {page_num})"
                                elif section_num:
                                    expander_label += f" (Section {section_num})"
                                
                                # Show content preview in label
                                content_preview = content[:60].replace("\n", " ") + "..." if len(content) > 60 else content
                                expander_label += f": {content_preview}"
                                
                                with st.expander(expander_label, expanded=False):
                                    st.markdown(f"```\n{content}\n```")
                        
                        st.markdown("---")

def render_status_message(message_type, message, model_name="", mode_info=""):
    """Render standardized status messages"""
    full_message = f"{message} (using {model_name} - {mode_info})" if model_name and mode_info else message
    
    if message_type == "success":
        st.success(f"✅ {full_message}")
    elif message_type == "info":
        st.info(f"📄 {full_message}")
    elif message_type == "warning":
        st.warning(f"⚠️ {full_message}")
    elif message_type == "error":
        st.error(f"❌ {full_message}") 