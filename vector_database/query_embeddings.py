"""
Phase 7 — Query Embeddings
============================
Retrieves top-K relevant chunks from ChromaDB using semantic search.
Also includes BM25 hybrid search.
"""

import re
import math
from typing import List, Dict, Optional
from chromadb_setup import get_client, get_or_create_collection


def semantic_query(query: str, collection=None, top_k: int = 5,
                   pdf_filter: str = None) -> List[Dict]:
    """
    Semantic search using ChromaDB's built-in vector search.

    Args:
        query:      Natural language query
        collection: ChromaDB collection
        top_k:      Number of results to return
        pdf_filter: Optional — restrict to specific PDF

    Returns:
        List of {text, metadata, distance, score}
    """
    if collection is None:
        client     = get_client()
        collection = get_or_create_collection(client)

    where = {"pdf_name": pdf_filter} if pdf_filter else None

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    docs   = results["documents"][0]
    metas  = results["metadatas"][0]
    dists  = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, dists):
        score = 1.0 - dist  # cosine distance → similarity
        chunks.append({
            "text":        doc,
            "pdf_name":    meta.get("pdf_name", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "page_approx": meta.get("page_approx", 1),
            "score":       round(score, 4),
            "distance":    round(dist, 4)
        })

    return sorted(chunks, key=lambda x: x["score"], reverse=True)


def bm25_score(query: str, text: str) -> float:
    """BM25-inspired TF-IDF scoring (k1=1.5, b=0.75)."""
    k1, b, avg_dl = 1.5, 0.75, 300
    query_words = set(re.findall(r'\b[a-z]{3,}\b', query.lower()))
    doc_words   = re.findall(r'\b[a-z]{3,}\b', text.lower())
    dl = len(doc_words)
    freq = {}
    for w in doc_words:
        freq[w] = freq.get(w, 0) + 1

    score = 0.0
    for word in query_words:
        tf = freq.get(word, 0)
        tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_dl))
        # IDF approximation (assume N=1000, df=1 for unseen words)
        idf = math.log((1000 - 1 + 0.5) / (1 + 0.5) + 1)
        score += idf * tf_norm
        # Bonus for exact phrase
        if word in text.lower():
            score += 0.5

    return score


def hybrid_query(query: str, collection=None, top_k: int = 5,
                 alpha: float = 0.5, pdf_filter: str = None) -> List[Dict]:
    """
    Hybrid semantic + BM25 search.
    alpha=1.0 → pure semantic, alpha=0.0 → pure BM25
    """
    # Get semantic candidates (larger pool)
    sem_results = semantic_query(query, collection, top_k=top_k * 3, pdf_filter=pdf_filter)
    if not sem_results:
        return []

    # Compute BM25 scores
    for chunk in sem_results:
        chunk["bm25"] = bm25_score(query, chunk["text"])

    # Normalize and combine
    max_sem  = max(c["score"] for c in sem_results) or 1
    max_bm25 = max(c["bm25"]  for c in sem_results) or 1

    for chunk in sem_results:
        norm_sem  = chunk["score"] / max_sem
        norm_bm25 = chunk["bm25"] / max_bm25
        chunk["hybrid_score"] = alpha * norm_sem + (1 - alpha) * norm_bm25

    return sorted(sem_results, key=lambda x: x["hybrid_score"], reverse=True)[:top_k]


if __name__ == "__main__":
    try:
        results = semantic_query("What is deep learning?", top_k=3)
        print(f"Semantic results: {len(results)}")
        for r in results:
            print(f"  [{r['pdf_name']} p.{r['page_approx']}] score={r['score']:.3f}  {r['text'][:80]}")
    except Exception as e:
        print(f"Query error: {e}")
