# ranker.py
# LLM-based re-ranking for RAG candidates

import config
from llama_index.llms.ollama import Ollama
import json

def llm_rerank(query, candidates, model=None):
    """
    Ask the LLM to score each candidate. Return candidates with 'llm_score' (0-100) and 'llm_note'.
    candidates: list of dicts with 'text' and optionally 'score' (vector sim)
    """
    snippets = []
    for i, c in enumerate(candidates):
        txt = c["text"].replace("\n", " ")
        max_len = 800
        if len(txt) > max_len:
            txt = txt[:max_len] + "..."
        snippets.append(f"[{i}] {txt}")

    prompt = f"You are a relevance assessor. The query is:\n\n{query}\n\n" \
             f"Below are {len(snippets)} candidate passages that might answer or contain relevant information for the query. " \
             f"For each candidate, provide a relevance score 0-100 (100 = perfectly relevant) and a one-line justification.\n\n"
    for s in snippets:
        prompt += s + "\n\n"
    prompt += "\nProvide result as JSON list of objects: [{\"index\": 0, \"score\": 87, \"note\": \"...\"}, ...]"

    llm = Ollama(
        model=config.OLLAMA_MODEL_NAME,
        base_url=config.OLLAMA_BASE_URL,
        request_timeout=config.OLLAMA_REQUEST_TIMEOUT
    )
    resp = llm.complete(prompt).text
    import re
    try:
        # Extract the first JSON array from the response
        match = re.search(r'\[\s*{.*?}\s*\]', resp, re.DOTALL)
        if match:
            json_str = match.group(0)
            parsed = json.loads(json_str)
        else:
            raise ValueError("No JSON array found in LLM response")
    except Exception as e:
        print(f"Failed to parse LLM response: {resp}")
        print("Exception: ", e)
        parsed = [{"index": i, "score": 50, "note": ""} for i in range(len(candidates))]
    # attach scores
    for p in parsed:
        idx = int(p["index"])
        candidates[idx]["llm_score"] = float(p["score"])
        candidates[idx]["llm_note"] = p.get("note", "")
    candidates.sort(key=lambda x: x.get("llm_score", 0), reverse=True)
    return candidates
