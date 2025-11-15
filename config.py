# config.py
# This file holds the configuration for the RAG system.

# --- Data and Database ---
DATA_DIR = "./knowledge_base"  # Directory for your knowledge base files
DB_DIR = "./chroma_db"         # Directory to store the Chroma vector database
COLLECTION_NAME = "domain_kb"  # Name of the collection in Chroma

# --- Embedding Model ---
# We use a high-performing, lightweight open-source model.
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# --- LLM (Ollama) ---
OLLAMA_BASE_URL = "http://localhost:11434" # Default Ollama server URL
OLLAMA_MODEL_NAME = "llama3"              # Model to use (must be pulled with `ollama pull llama3`)
OLLAMA_REQUEST_TIMEOUT = 380.0            # Timeout for LLM requests

# --- Chunking & Retrieval ---
import os
TOP_K = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "600"))   # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))