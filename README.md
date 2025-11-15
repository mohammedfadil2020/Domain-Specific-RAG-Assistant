# Domain-Specific RAG Chatbot with Ollama, ChromaDB, and Streamlit

This project is a Retrieval-Augmented Generation (RAG) chatbot that leverages your own knowledge base (plain `.txt` files), local embeddings, and an LLM served by Ollama. The app features query rewriting, LLM-based reranking, and a modern Streamlit UI.

---

## 🚀 Quick Start

### 1. **Set Up Python Virtual Environment**

It's recommended to use a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. **Pull or Load the Ollama Model**

Make sure you have [Ollama](https://ollama.com/) installed and running:

```bash
ollama serve
```

Pull the model you want to use (default: `llama3`):

```bash
ollama pull llama3
```

You can change the model in `config.py` (see below).

---

### 2. **Add Your Knowledge Base Files**

- Put your `.txt` files in the `knowledge_base/` directory (default: `./knowledge_base`).
- Example: `knowledge_base/company_info.txt`
- Each `.txt` file will be split into chunks and indexed for retrieval.

---

### 3. **Configure Embedding Model and Chunking**

Edit `config.py` to:
- Change the embedding model (default: `BAAI/bge-small-en-v1.5`)
- Adjust chunk size, overlap, and retrieval parameters:

```python
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "200"))   # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))
TOP_K = int(os.getenv("TOP_K", "5"))
```

---

### 4. **Build the Chroma Vector Database**

After adding or updating your `.txt` files, run:

```bash
python data_manager.py
```

This will index your knowledge base and create/update the ChromaDB database (`./chroma_db` by default).

---

### 5. **Start the Streamlit App**

Launch the chatbot UI:

```bash
streamlit run app.py
```

Visit [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🛠️ Configuration Reference (`config.py`)

- **Knowledge Base Directory:** `DATA_DIR = "./knowledge_base"`
- **ChromaDB Directory:** `DB_DIR = "./chroma_db"`
- **Embedding Model:** `EMBED_MODEL_NAME`
- **LLM Model Name:** `OLLAMA_MODEL_NAME`
- **Chunk Size:** `CHUNK_SIZE`
- **Chunk Overlap:** `CHUNK_OVERLAP`
- **Top-K Retrieval:** `TOP_K`

You can also set these via environment variables for flexibility.

---

## 💡 Sample Questions

Try asking:
- `Give a description about the company.`
- `What are the products of this company?`
- `What is the company's mission statement?`
- `List the core services provided by the company.`

---

## 🔍 How it Works
- User queries are rewritten for better retrieval (with minimal semantic drift).
- The vector DB retrieves the most relevant document chunks.
- Chunks are reranked by the LLM for answer quality.
- The LLM answers strictly from the retrieved context.

---

## ⚠️ IMPORTANT: Response Time & Patience
Depending on your query, the size of your knowledge base, and your system specifications, getting a result may take some time. **Please be patient—this does not mean the app is not working!**

If the operation takes too long, you may see a timeout error. In that case, try a simpler query, reduce the knowledge base size, or check your system resources.

---

## 📁 Project Structure

```
├── app.py               # Streamlit UI
├── config.py            # All configuration
├── data_manager.py      # Loads data, builds ChromaDB
├── rag_engine.py        # Query rewriting, engine setup
├── ranker.py            # LLM-based reranker
├── requirements.txt     # Python dependencies
├── knowledge_base/      # <--- Put your .txt files here
│   └── company_info.txt # Example knowledge file
└── chroma_db/           # Chroma vector DB (auto-generated)
```

---

## 📝 Tips
- If you update `.txt` files, re-run `python data_manager.py` to rebuild the index.
- You can clear the knowledge base from the Streamlit sidebar.
- For best results, keep each fact or topic in a separate paragraph in your `.txt` files.

---

## 📞 Need Help?
Open an issue or ask for help in the repository!
