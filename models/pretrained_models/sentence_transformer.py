"""
Phase 6 — Sentence Transformer Integration
============================================
Generates semantic embeddings for chunks and queries.
Used for dense retrieval in the RAG pipeline.
"""

import numpy as np
from typing import List, Union
from pathlib import Path


class SentenceEmbedder:
    """
    Wraps SentenceTransformer for chunk embedding and semantic search.
    Model: all-MiniLM-L6-v2 (fast, 384-dim, great for RAG)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dim   = self.model.get_sentence_embedding_dimension()
            self.ready = True
            print(f"Loaded: {model_name} ({self.dim}d)")
        except ImportError:
            print("sentence-transformers not installed. Run: pip install sentence-transformers")
            self.model = None
            self.dim   = 384
            self.ready = False

    def embed(self, texts: Union[str, List[str]], normalize: bool = True) -> np.ndarray:
        """Embed one or more texts. Returns (N, dim) array."""
        if not self.ready:
            # Return random embeddings as fallback for testing
            n = 1 if isinstance(texts, str) else len(texts)
            return np.random.randn(n, self.dim).astype(np.float32)

        if isinstance(texts, str):
            texts = [texts]
        embs = self.model.encode(texts, normalize_embeddings=normalize, show_progress_bar=False)
        return embs

    def semantic_search(self, query: str, chunk_texts: List[str], top_k: int = 5) -> List[dict]:
        """
        Find top-k most semantically similar chunks to a query.

        Returns:
            List of {text, score, index} sorted by score descending
        """
        query_emb  = self.embed(query)                # (1, dim)
        chunk_embs = self.embed(chunk_texts)          # (N, dim)
        scores = np.dot(chunk_embs, query_emb.T).squeeze()  # cosine similarity

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"text": chunk_texts[i], "score": float(scores[i]), "index": int(i)}
            for i in top_indices
        ]

    def hybrid_search(self, query: str, chunk_texts: List[str],
                      bm25_scores: np.ndarray, top_k: int = 5,
                      alpha: float = 0.5) -> List[dict]:
        """
        Hybrid BM25 + semantic search.
        alpha: weight for semantic (1-alpha for BM25)
        """
        query_emb  = self.embed(query)
        chunk_embs = self.embed(chunk_texts)
        sem_scores = np.dot(chunk_embs, query_emb.T).squeeze()

        # Normalize both score arrays to [0,1]
        def norm(x):
            r = x.max() - x.min()
            return (x - x.min()) / r if r > 0 else x

        combined = alpha * norm(sem_scores) + (1 - alpha) * norm(bm25_scores)
        top_indices = np.argsort(combined)[::-1][:top_k]
        return [
            {"text": chunk_texts[i], "sem_score": float(sem_scores[i]),
             "bm25_score": float(bm25_scores[i]), "combined": float(combined[i]), "index": int(i)}
            for i in top_indices
        ]


if __name__ == "__main__":
    embedder = SentenceEmbedder()
    chunks = [
        "Machine learning is a subset of AI.",
        "Python is a programming language.",
        "Neural networks learn from data patterns."
    ]
    results = embedder.semantic_search("What is deep learning?", chunks, top_k=2)
    for r in results:
        print(f"  [{r['index']}] score={r['score']:.3f}  {r['text'][:60]}")
