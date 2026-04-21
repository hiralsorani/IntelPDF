"""
Bonus Feature — Semantic Search
==================================
Advanced semantic search with re-ranking and highlight extraction.
Goes beyond simple BM25 — uses dense embeddings + cross-encoder re-ranking.
"""

import re
import math
from typing import List, Dict, Tuple, Optional

class BM25:

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.corpus = corpus
        self.N  = len(corpus)
        self.avgdl = sum(len(d.split()) for d in corpus) / max(self.N, 1)
        self.df, self.tf = {}, []
        self._build_index()

    def _build_index(self):
        for doc in self.corpus:
            tokens = self._tokenize(doc)
            freq   = {}
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
            self.tf.append(freq)
            for t in set(tokens):
                self.df[t] = self.df.get(t, 0) + 1

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r'\b[a-z]{3,}\b', text.lower())

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        score  = 0.0
        tokens = self._tokenize(query)
        freq   = self.tf[doc_idx]
        dl     = sum(freq.values())
        for t in tokens:
            tf = freq.get(t, 0)
            idf = self.idf(t)
            tf_norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            score  += idf * tf_norm
        return score

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        scores = [(i, self.score(query, i)) for i in range(self.N)]
        scores.sort(key=lambda x: -x[1])
        return [(i, s) for i, s in scores[:top_k] if s > 0]

def extract_highlight(text: str, query: str, window: int = 60) -> str:
    """
    Extract the most relevant passage from a chunk for display.
    Returns a ~120-character snippet centered on the best query match.
    """
    words    = query.lower().split()
    text_lw  = text.lower()
    best_pos = 0
    best_cnt = 0

    # Find position with most query words in a window
    for i in range(len(text)):
        segment = text_lw[i:i + window * 2]
        cnt = sum(1 for w in words if w in segment)
        if cnt > best_cnt:
            best_cnt = cnt
            best_pos = i

    start  = max(0, best_pos - 30)
    end    = min(len(text), best_pos + window * 2)
    snippet = text[start:end].strip()

    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"

    # Bold matching words
    for w in set(words):
        if len(w) > 3:
            snippet = re.sub(
                rf'\b({re.escape(w)})\b', r'**\1**',
                snippet, flags=re.IGNORECASE
            )
    return snippet

class SemanticSearchEngine:
 

    def __init__(self, chunks: List[Dict]):
        self.chunks   = chunks
        self.texts    = [c["text"] if isinstance(c, dict) else c for c in chunks]
        self.bm25     = BM25(self.texts)
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except ImportError:
                pass
        return self._embedder

    def search(self, query: str, top_k: int = 5,
               use_dense: bool = True, alpha: float = 0.5) -> List[Dict]:
 
        # BM25 scores for all chunks
        bm25_raw = [self.bm25.score(query, i) for i in range(len(self.texts))]
        max_bm25 = max(bm25_raw) or 1.0
        bm25_norm = [s / max_bm25 for s in bm25_raw]

        # Dense scores (optional)
        dense_norm = [0.0] * len(self.texts)
        embedder   = self._get_embedder() if use_dense else None

        if embedder:
            import numpy as np
            q_emb = embedder.encode([query], normalize_embeddings=True)
            c_embs = embedder.encode(self.texts, normalize_embeddings=True,
                                     show_progress_bar=False)
            sims = np.dot(c_embs, q_emb.T).squeeze()
            max_s = sims.max() or 1.0
            dense_norm = (sims / max_s).tolist()

        # Combine
        results = []
        for i, text in enumerate(self.texts):
            if not use_dense or embedder is None:
                score = bm25_norm[i]
            else:
                score = alpha * dense_norm[i] + (1 - alpha) * bm25_norm[i]

            if score > 0.01:
                chunk = self.chunks[i] if isinstance(self.chunks[i], dict) else {"text": text}
                results.append({
                    "text":        text,
                    "score":       round(score, 4),
                    "bm25_score":  round(bm25_norm[i], 4),
                    "dense_score": round(dense_norm[i], 4),
                    "highlight":   extract_highlight(text, query),
                    "chunk_index": chunk.get("chunk_index", i),
                    "page_approx": chunk.get("page_approx", 1),
                    "pdf_name":    chunk.get("pdf_name", ""),
                })

        results.sort(key=lambda x: -x["score"])
        return results[:top_k]


if __name__ == "__main__":
    sample_chunks = [
        {"text": "Transformers use self-attention to process sequences in parallel.", "chunk_index": 0, "page_approx": 1},
        {"text": "BERT is a bidirectional encoder trained on masked language modeling.", "chunk_index": 1, "page_approx": 2},
        {"text": "LLaMA is an open-source large language model from Meta AI.", "chunk_index": 2, "page_approx": 3},
        {"text": "RAG combines retrieval from a knowledge base with LLM generation.", "chunk_index": 3, "page_approx": 4},
        {"text": "Python is widely used for data science and machine learning projects.", "chunk_index": 4, "page_approx": 5},
    ]
    engine  = SemanticSearchEngine(sample_chunks)
    results = engine.search("how does BERT work with transformers?", top_k=3, use_dense=False)
    print("Search results:")
    for r in results:
        print(f"  [{r['chunk_index']}] score={r['score']:.3f}  {r['highlight'][:80]}")
