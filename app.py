# app.py
# The main Streamlit user interface for the RAG chatbot.

import streamlit as st
import requests
import config  # Import configuration
from data_manager import get_vector_store, load_or_create_index, clear_knowledge_base
from rag_engine import configure_global_settings, create_query_engine, rewrite_query_with_llm
from ranker import llm_rerank

# --- Helper Function to Check Ollama Service ---
def check_ollama_service():
    """Checks if the Ollama service is running."""
    try:
        response = requests.get(config.OLLAMA_BASE_URL)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False

# --- Caching Functions for Streamlit ---
@st.cache_resource(show_spinner="Initializing RAG System...")
def initialize_rag_system():
    """
    Initializes all components of the RAG system:
    Settings, Vector Store, Index, and Query Engine.
    This is cached to run only once per session.
    """
    # 1. Configure global LlamaIndex settings (LLM, Embed Model)
    configure_global_settings()
    
    # 2. Get the vector store
    vector_store, collection = get_vector_store()
    
    # 3. Load or create the index
    index = load_or_create_index(vector_store, collection)
    
    # 4. Create the query engine
    query_engine = create_query_engine(index)
    
    return query_engine

# --- Streamlit Page Configuration ---
st.set_page_config(page_title="Domain-Specific RAG", layout="centered")
st.title("🤖 My Domain-Specific RAG Assistant")
st.markdown("This chatbot uses **Ollama** and a local knowledge base to answer questions.")

# --- Sidebar ---
st.sidebar.title("Configuration")
st.sidebar.info(
    f"**LLM:** `{config.OLLAMA_MODEL_NAME}`\n"
    f"**Embedding:** `{config.EMBED_MODEL_NAME}`\n"
    f"**Ollama URL:** `{config.OLLAMA_BASE_URL}`"
)

if st.sidebar.button("Clear Knowledge Base"):
    clear_knowledge_base()
    st.cache_resource.clear()  # Clear Streamlit's cache
    st.success("Knowledge base cleared. Please refresh the page.")
    st.stop()

# --- Main Application Logic ---

# 1. Check if Ollama is running
if not check_ollama_service():
    st.error(
        f"Ollama service is not running at {config.OLLAMA_BASE_URL}.\n"
        f"Please start Ollama to use this app. You can run:\n\n"
        f"`ollama serve`\n\n"
        f"And make sure you have pulled the model:\n\n"
        f"`ollama pull {config.OLLAMA_MODEL_NAME}`"
    )
    st.stop()
else:
    # 2. Initialize the RAG system
    try:
        query_engine = initialize_rag_system()

        # 3. Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role": "assistant", 
                "content": "Hi! Ask me anything about the current knowledge base."
            }]

        # 4. Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg:
                    with st.expander("Show Sources"):
                        for i, source in enumerate(msg["sources"]):
                            st.info(f"Source {i+1} (Score: {source['score']:.4f})")
                            st.text(source["text"])

        # 5. Handle user input
        if prompt := st.chat_input("Ask me anything about the current knowledge base."):
            # Add user message to history
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Rewrite the query before retrieval
            with st.spinner("Rewriting your query for better search..."):
                rewritten_query, full_list = rewrite_query_with_llm(prompt)

            # Store rewritten query in session state for transparency
            st.session_state.last_rewritten_query = rewritten_query

            # Get response from RAG query engine using the rewritten query
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = query_engine.query(rewritten_query)
                    answer = str(response)

                    # Collect source nodes
                    source_nodes = []
                    if response.source_nodes:
                        for node in response.source_nodes:
                            source_nodes.append({
                                "text": node.get_content(),
                                "score": node.get_score()
                            })

                    # LLM-based reranking of sources
                    reranked_sources = llm_rerank(rewritten_query, source_nodes)

                    # Display the rewritten query
                    st.markdown(f"**Rewritten Query:** {rewritten_query}")

                    # Display the answer
                    st.markdown(answer)

                    # Display the sources with LLM ranking
                    if reranked_sources:
                        with st.expander("Show Sources (LLM Ranked)"):
                            for i, source in enumerate(reranked_sources):
                                st.info(f"Rank {i+1} | LLM Score: {source.get('llm_score', 0):.1f} | Vector Score: {source.get('score', 0):.4f}")
                                st.text(source["text"])
                                if source.get("llm_note"):
                                    st.caption(f"LLM Note: {source['llm_note']}")

                    # Add assistant message to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": reranked_sources,
                        "rewritten_query": rewritten_query
                    })

    except Exception as e:
        st.error(f"An error occurred: {e}")