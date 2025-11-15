# rag_engine.py
# Configures the LlamaIndex Settings (LLM, Embed Model) 
# and creates the query engine.

import config  # Import configuration

from llama_index.core import Settings, PromptTemplate
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

def configure_global_settings():
    """
    Configures the global LlamaIndex settings for the LLM and embedding model.
    """
    print("Configuring global LlamaIndex settings...")
    
    # Configure LLM (Ollama)
    Settings.llm = Ollama(
        model=config.OLLAMA_MODEL_NAME,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT
    )
    
    # Configure Embedding Model (local HuggingFace)
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=config.EMBED_MODEL_NAME
    )
    print("Global settings configured.")


def rewrite_query_with_llm(query, num_queries=3):
    """
    Uses the Ollama LLM to rewrite the user's query for better retrieval.
    Returns a list of rewritten queries (no explanations), and for backward compatibility, the first rewritten query as a string.
    """
    llm = Ollama(
        model=config.OLLAMA_MODEL_NAME,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT
    )
    prompt = (
        f"You are a cautious query rewriting assistant. Generate exactly {num_queries} alternative versions of the provided user query ONLY if they help improve retrieval for the same meaning. \n\n"
        f"Strict rules:\n"
        f"- Do NOT change the intent, facts, or meaning of the query.\n"
        f"- If the original query is already clear, keep one or more rewritten queries identical or nearly identical.\n"
        f"- Do NOT introduce any new information, assumptions, or examples.\n"
        f"- Changes should be minimal and only for clarity or retrieval effectiveness.\n"
        f"- Output ONLY the rewritten queries (one per line OR as a JSON array). No explanations.\n\n"
        f"User Query: {query}\n\nRewritten Queries:\n"
    )
    response = llm.complete(prompt)
    raw = response.text.strip()

    # Try to extract as JSON array first
    import re, json
    queries = []
    match = re.search(r'\[.*?\]', raw, re.DOTALL)
    if match:
        try:
            queries = json.loads(match.group(0))
            queries = [q.strip() for q in queries if q.strip()]
        except Exception:
            queries = []
    # If not JSON, parse as lines
    if not queries:
        lines = [l.strip('- ').strip() for l in raw.splitlines() if l.strip()]
        # Filter out lines that look like explanations (heuristic: skip lines with more than one sentence)
        queries = [l for l in lines if l and l.count('.') <= 1]
    # Fallback: just return the raw text
    if not queries:
        queries = [raw]
    # For legacy compatibility, return the first rewritten query as a string, but also return the full list
    return queries[0] if queries else '', queries


def create_query_engine(index):
    """
    Creates and returns a RAG query engine with a strict, domain-focused prompt.
    """
    print("Creating query engine...")
    
    # This is the most important part for "strict" RAG
    # We define a custom prompt template to force the LLM
    # to ONLY use the provided context.
    
    qa_prompt_tmpl_str = (
        "You are a helpful assistant for our company's knowledge base.\n"
        "Your role is to provide information *strictly* based on the context provided.\n"
        "If the answer is not found in the context, you MUST state: 'I do not have that information in the knowledge base.'\n"
        "Do not use any external knowledge or make up information.\n"
        "---------------------\n"
        "Context:\n"
        "{context_str}\n"
        "---------------------\n"
        "User Question: {query_str}\n"
        "Answer: "
    )
    qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

    # Create the query engine
    query_engine = index.as_query_engine(
        text_qa_template=qa_prompt_tmpl,
        similarity_top_k=3  # Retrieve the top 3 most relevant documents
    )
    print("Query engine created.")
    return query_engine