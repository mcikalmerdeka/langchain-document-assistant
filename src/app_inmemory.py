"""
Streamlit application using InMemoryVectorStore (for testing/development)
Supports PDF, Word (DOCX/DOC), and Image documents
"""
import streamlit as st
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

# Load environment variables FIRST - before any imports that use them
load_dotenv()

# Import configuration
from config import MODEL_OPTIONS, initialize_language_model, APIKeyError, setup_logger

# Setup application logger
logger = setup_logger("docuschat_inmemory")

# Import core functionality
from core import (
    load_documents_from_memory,
    load_multiple_documents_from_memory,
    chunk_documents,
    InMemoryVectorStoreWrapper,
    create_rag_chain,
    generate_enhanced_answer,
    format_sources_for_display,
    get_file_type
)

# Import UI components
from styles import apply_custom_theme
from components import (
    render_app_header,
    render_app_info_expander,
    render_inmemory_flow_expander,
    render_model_selector,
    render_external_search_toggle,
    render_clear_chat_button,
    render_file_uploader,
    display_chat_history,
    render_status_message
)

# Check external search availability
try:
    from agents.external_sources_lookup_agent import lookup
    EXTERNAL_SEARCH_AVAILABLE = True
    logger.info("External search agent loaded successfully")
except ImportError as e:
    logger.warning(f"External search not available: {e}")
    st.warning(f"External search not available: {e}")
    EXTERNAL_SEARCH_AVAILABLE = False

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'vector_store' not in st.session_state:
    st.session_state.vector_store = InMemoryVectorStoreWrapper()

# Apply custom theme
apply_custom_theme()

# Streamlit UI Configuration  
render_app_header("📘 DocuChat AI - InMemory", "InMemoryVectorStore Implementation")

# Render information expanders
render_app_info_expander()
render_inmemory_flow_expander()

# Sidebar components
render_clear_chat_button()
selected_model = render_model_selector(MODEL_OPTIONS)
external_search_enabled = render_external_search_toggle(EXTERNAL_SEARCH_AVAILABLE)

# Initialize the chosen language model
try:
    logger.info(f"Initializing language model: {selected_model}")
    LANGUAGE_MODEL = initialize_language_model(selected_model)
    model_initialized = True
    logger.info(f"Language model {selected_model} initialized successfully")
except APIKeyError as e:
    logger.error(f"API Key error: {e}")
    st.error(f"⚠️ {str(e)}")
    st.info("Please create a `.env` file in the project root with your API keys:\n\n```\nOPENAI_API_KEY=your_openai_key_here\nANTHROPIC_API_KEY=your_anthropic_key_here\n```")
    LANGUAGE_MODEL = None
    model_initialized = False
except Exception as e:
    logger.error(f"Error initializing language model: {e}", exc_info=True)
    st.error(f"⚠️ Error initializing language model: {str(e)}")
    LANGUAGE_MODEL = None
    model_initialized = False

# File Upload Section - Now supports multiple PDF, Word, and Images
uploaded_files = render_file_uploader()

# Main App Logic
if uploaded_files and model_initialized:
    # Handle both single file and multiple files
    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    file_count = len(uploaded_files)
    file_names = [f.name for f in uploaded_files]
    logger.info(f"Processing {file_count} uploaded file(s) (InMemory): {', '.join(file_names)}")

    vector_store = st.session_state.vector_store

    # Categorize files into new and existing
    new_files = []
    existing_files = []

    for uploaded_file in uploaded_files:
        if vector_store.document_exists(uploaded_file.name):
            existing_files.append(uploaded_file)
        else:
            new_files.append(uploaded_file)

    # Process new files
    if new_files:
        new_file_names = [f.name for f in new_files]
        logger.info(f"Processing {len(new_files)} new file(s) (InMemory): {', '.join(new_file_names)}")

        try:
            # Use in-memory document loading for multiple files
            raw_docs = load_multiple_documents_from_memory(new_files)
            processed_chunks = chunk_documents(raw_docs)
            vector_store.add_documents(processed_chunks)

            logger.info(f"Successfully processed {len(new_files)} new file(s) with {len(processed_chunks)} total chunks")

            # Display success message for new files
            mode_info = "with External Search" if external_search_enabled else "Document Only Mode"
            if len(new_files) == 1:
                render_status_message("success", f"New document '{new_files[0].name}' processed and added to vector store! Ask your questions below",
                                    model_name=selected_model, mode_info=mode_info)
            else:
                files_list = ", ".join([f"'{name}'" for name in new_file_names])
                render_status_message("success", f"{len(new_files)} new documents processed and added to vector store ({files_list})! Ask your questions below",
                                    model_name=selected_model, mode_info=mode_info)

        except ImportError as e:
            logger.error(f"Missing dependency: {e}")
            render_status_message("error", f"Missing required package: {str(e)}")
            st.stop()
        except ValueError as e:
            logger.error(f"Failed to process documents: {e}")
            render_status_message("error", f"Failed to process documents: {str(e)}")
            st.stop()
        except Exception as e:
            logger.error(f"Unexpected error processing documents: {e}", exc_info=True)
            render_status_message("error", f"Unexpected error processing documents: {str(e)}")
            st.stop()

    # Handle existing files
    if existing_files:
        existing_file_names = [f.name for f in existing_files]
        logger.info(f"Documents already exist in InMemory vector store: {', '.join(existing_file_names)}")

        mode_info = "with External Search" if external_search_enabled else "Document Only Mode"
        if len(existing_files) == 1:
            render_status_message("info", f"Document '{existing_files[0].name}' already exists in vector store! You can ask questions about it",
                                model_name=selected_model, mode_info=mode_info)
        else:
            files_list = ", ".join([f"'{name}'" for name in existing_file_names])
            render_status_message("info", f"{len(existing_files)} documents already exist in vector store ({files_list})! You can ask questions about them",
                                model_name=selected_model, mode_info=mode_info)

    # Create retriever and chain after processing (works for both new and existing files)
    if new_files or existing_files:
        try:
            retriever = vector_store.create_retriever(k=5)
            rag_chain = create_rag_chain(LANGUAGE_MODEL, retriever, external_search_enabled)

            # Store in session state
            st.session_state.retriever = retriever
            st.session_state.rag_chain = rag_chain
        except Exception as e:
            logger.error(f"Failed to create RAG chain: {e}", exc_info=True)
            render_status_message("error", f"Failed to initialize chat: {str(e)}")
            st.stop()

    # Display existing chat history
    display_chat_history()
    
    # Handle new user input
    user_input = st.chat_input("Enter your question about the document...")
    
    if user_input:
        logger.info(f"User query received (InMemory): {user_input[:50]}...")
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        
        # Dynamic spinner message based on mode
        spinner_message = "Analyzing document with AI (external search enabled)..." if external_search_enabled else "Analyzing document with AI (document only mode)..."
        
        with st.spinner(spinner_message):
            logger.debug("Generating AI response (InMemory)...")
            # Use the enhanced answer generation (now returns tuple of answer and sources)
            ai_response, sources = generate_enhanced_answer(
                user_input, 
                st.session_state.rag_chain, 
                LANGUAGE_MODEL,
                st.session_state.retriever,
                external_search_enabled,
                EXTERNAL_SEARCH_AVAILABLE
            )
            
            # Format sources for display
            formatted_sources = format_sources_for_display(sources)
            
            logger.info(f"AI response generated successfully (InMemory), length: {len(ai_response)} characters")
            
            # Add assistant response to chat history with sources
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": ai_response,
                "sources": formatted_sources
            })
        
        # Rerun to display the updated chat history
        st.rerun()

elif uploaded_files and not model_initialized:
    st.warning("Please configure your API keys in the `.env` file before uploading documents.")
