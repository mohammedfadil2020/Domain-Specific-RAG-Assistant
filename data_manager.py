# data_manager.py
# Handles data loading and vector store management.

import os
import shutil
import chromadb

import config  # Import configuration

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def get_vector_store():
    """Initializes and returns the ChromaDB vector store and collection."""
    print(f"Initializing vector store at: {config.DB_DIR}")
    db = chromadb.PersistentClient(path=config.DB_DIR)
    chroma_collection = db.get_or_create_collection(config.COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return vector_store, chroma_collection

def chunk_text(text, chunk_size, chunk_overlap):
    """
    Splits text into overlapping chunks.
    Args:
        text (str): The text to split.
        chunk_size (int): Number of characters per chunk.
        chunk_overlap (int): Number of overlapping characters between chunks.
    Returns:
        List[str]: List of text chunks.
    """
    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        if end == text_length:
            break
        start += chunk_size - chunk_overlap
    return chunks


def load_or_create_index(vector_store, chroma_collection):
    """
    Loads an existing index from the vector store or creates a new one 
    by embedding documents from the data directory.
    """
    # Check if the index is already populated
    if chroma_collection.count() > 0:
        print(f"Loading existing index from {config.DB_DIR}...")
        index = VectorStoreIndex.from_vector_store(vector_store)
    else:
        print(f"No existing index found. Creating new index in {config.DB_DIR}...")
        # Load and chunk documents
        import glob
        import os
        all_chunks = []
        file_paths = glob.glob(os.path.join(config.DATA_DIR, "*.txt"))
        for file_path in file_paths:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                chunks = chunk_text(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                # Attach metadata if needed (e.g., filename)
                for idx, chunk in enumerate(chunks):
                    all_chunks.append({
                        "text": chunk,
                        "metadata": {"source": os.path.basename(file_path), "chunk_id": idx}
                    })
        # Convert to Document objects if llama_index requires it
        from llama_index.core.schema import Document
        documents = [Document(text=c["text"], metadata=c["metadata"]) for c in all_chunks]

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=embed_model,
            show_progress=True
        )
        print("New index created and saved successfully.")
    return index

def clear_knowledge_base():
    """Clears the vector database and the data directory."""
    if os.path.exists(config.DB_DIR):
        shutil.rmtree(config.DB_DIR)
        print(f"Cleared vector database: {config.DB_DIR}")
    if os.path.exists(config.DATA_DIR):
        shutil.rmtree(config.DATA_DIR)
        print(f"Cleared data directory: {config.DATA_DIR}")

# This allows you to run `python data_manager.py` to set up the data
if __name__ == "__main__":
    print("Running data manager setup...")
    vs, coll = get_vector_store()
    # No dummy data setup
    # You may want to add your own data to the data directory before running indexing.
    # Example: Place .txt files in the directory specified by config.DATA_DIR
    load_or_create_index(vs, coll)
    print("Setup complete.")