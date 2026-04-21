"""
Phase 7 — Inference Pipeline
==============================
Full RAG pipeline: PDF → Chunks → Embeddings → Retrieval → LLM → Answer
"""

import os
import sys
import re
from typing import List, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.pdf_extraction   import extract_pdf
from preprocessing.text_cleaning    import clean_text
from preprocessing.chunking         import chunk_text, get_strategy
from api_clients.groq_api           import GroqClient
from api_clients.ollama_api         import OllamaClient
from api_clients.wikipedia_api      import WikipediaSearcher
from api_clients.duckduckgo_api     import DuckDuckGoSearcher


class InferencePipeline:
    """
    Orchestrates the full Chat-with-PDF pipeline.

    Flow:
        upload_pdf()  →  PDF → text → chunks → in-memory index
        answer()      →  query → BM25 → context → LLM → response
    """

    def __init__(self):
        self.pdf_store: Dict[str, Dict] = {}   # pdf_name → {chunks, metadata}
        self.groq    = GroqClient()
        self.ollama  = OllamaClient()
        self.wiki    = WikipediaSearcher()
        self.ddg     = DuckDuckGoSearcher()
        print("InferencePipeline ready")

    # ── PDF Processing ────────────────────────────────────────
    def process_pdf(self, file_path: str, original_name: str) -> Dict:
        """Extract, clean, chunk, and index a PDF."""
        # 1. Extract
        extracted = extract_pdf(file_path)
        full_text = clean_text(extracted["full_text"])

        # 2. Chunk
        file_size = os.path.getsize(file_path)
        strategy  = get_strategy(file_size)
        chunks    = chunk_text(full_text, strategy, original_name, extracted["total_pages"])

        # 3. Keywords
        keywords = self._extract_keywords(full_text, n=12)

        # 4. Store in memory (+ optionally ChromaDB)
        self.pdf_store[original_name] = {
            "name":     original_name,
            "pages":    extracted["total_pages"],
            "words":    extracted["total_words"],
            "chunks":   chunks,
            "keywords": keywords,
            "strategy": strategy,
            "full_text": full_text
        }

        return {
            "name":     original_name,
            "pages":    extracted["total_pages"],
            "words":    extracted["total_words"],
            "chunks":   len(chunks),
            "keywords": keywords[:5],
            "strategy": strategy["label"]
        }

    # ── Answer Generation ─────────────────────────────────────
    def answer(self, query: str, history: List[Dict] = None,
               model: str = "groq", mode: str = "all") -> Dict:
        """Full RAG answer pipeline."""
        history = history or []
        pdf_chunks, web_results = [], []

        # 1. PDF retrieval
        if mode != "web":
            for pdf_name, pdf in self.pdf_store.items():
                hits = self._bm25_retrieve(query, pdf["chunks"], top_k=5)
                for h in hits:
                    h["pdf_name"] = pdf_name
                pdf_chunks.extend(hits)
            pdf_chunks = sorted(pdf_chunks, key=lambda x: x["score"], reverse=True)[:5]

        # 2. Web search
        if mode != "pdf":
            web_results = self._web_search(query)

        # 3. Build context
        context = self._build_context(pdf_chunks, web_results)

        # 4. Generate answer
        system_prompt = f"""You are ChatPDF, an expert document AI assistant.

RULES:
1. Answer ONLY from the document content below
2. Use **bold** for key terms
3. Quote the document when relevant
4. If not found: "This is not mentioned in the document"

{context}"""

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history[-6:])
        messages.append({"role": "user", "content": query})

        if model == "ollama":
            answer_text = self.ollama.chat(messages)
        else:
            answer_text = self.groq.chat(messages)

        # 5. Build sources
        sources = self._format_sources(pdf_chunks, web_results)

        return {
            "answer":  answer_text,
            "sources": sources,
            "model":   model,
            "chunks_used": len(pdf_chunks),
            "web_used":    len(web_results)
        }

    # ── BM25 Retrieval ────────────────────────────────────────
    def _bm25_retrieve(self, query: str, chunks: List, top_k: int = 5) -> List[Dict]:
        query_words = set(re.findall(r'\b[a-z]{3,}\b', query.lower()))
        scored = []
        for i, chunk in enumerate(chunks):
            text = chunk.text if hasattr(chunk, "text") else chunk.get("text", "")
            word_list = re.findall(r'\b[a-z]{3,}\b', text.lower())
            freq = {}
            for w in word_list:
                freq[w] = freq.get(w, 0) + 1
            score = sum(
                (1 + freq[w]) * 0.5 if w in freq else 0
                for w in query_words
            )
            if query.lower()[:20] in text.lower():
                score += 3.0
            scored.append({
                "text":        text,
                "score":       score,
                "chunk_index": getattr(chunk, "chunk_index", i),
                "page_approx": getattr(chunk, "page_approx", 1)
            })
        return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]

    # ── Web Search ────────────────────────────────────────────
    def _web_search(self, query: str) -> List[Dict]:
        results = []
        try:
            results.extend(self.ddg.search(query, max_results=3))
        except Exception:
            pass
        try:
            w = self.wiki.search(query)
            if w:
                results.append(w)
        except Exception:
            pass
        return results[:5]

    # ── Context Builder ───────────────────────────────────────
    def _build_context(self, pdf_chunks: List[Dict], web_results: List[Dict]) -> str:
        parts = []
        if pdf_chunks:
            parts.append("=== PDF DOCUMENT CONTENT ===\n" +
                "\n\n---\n\n".join(
                    f"[PDF {i+1}: {c.get('pdf_name','')} p.{c.get('page_approx',1)}]\n{c['text'][:800]}"
                    for i, c in enumerate(pdf_chunks)
                ))
        if web_results:
            parts.append("=== WEB RESULTS ===\n" +
                "\n\n---\n\n".join(
                    f"[Web {i+1}: {r.get('title','')} | {r.get('source','')}]\n{r.get('snippet','')}"
                    for i, r in enumerate(web_results)
                ))
        if not parts:
            return "No context available. Use general knowledge."
        return "\n\n".join(parts)

    # ── Sources ───────────────────────────────────────────────
    def _format_sources(self, pdf_chunks: List[Dict], web_results: List[Dict]) -> List[Dict]:
        sources = []
        for i, c in enumerate(pdf_chunks[:3]):
            sources.append({
                "type":    "pdf",
                "num":     i + 1,
                "title":   f"📄 {c.get('pdf_name', 'Document')}",
                "snippet": c["text"][:130] + "…",
                "meta":    f"Page ~{c.get('page_approx', 1)}"
            })
        for i, r in enumerate(web_results[:3]):
            sources.append({
                "type":    "web",
                "num":     len(sources) + 1,
                "title":   f"🌐 {r.get('title', '')}",
                "snippet": r.get("snippet", "")[:130] + "…",
                "meta":    r.get("source", "")
            })
        return sources

    # ── Keywords ─────────────────────────────────────────────
    def _extract_keywords(self, text: str, n: int = 10) -> List[str]:
        stop = {"the","a","an","and","or","but","in","on","at","to","for","of",
                "with","by","from","is","was","are","were","be","have","has",
                "do","does","this","that","it","as","not","so","which","who",
                "what","when","all","some","more","most","very","just","also"}
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        freq  = {}
        for w in words:
            if w not in stop:
                freq[w] = freq.get(w, 0) + 1
        return [w.capitalize() for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:n] if freq[w] >= 3]

    # ── Utility ──────────────────────────────────────────────
    def list_pdfs(self) -> List[Dict]:
        return [{"name": v["name"], "pages": v["pages"], "chunks": len(v["chunks"])}
                for v in self.pdf_store.values()]

    def delete_pdf(self, pdf_name: str):
        if pdf_name in self.pdf_store:
            del self.pdf_store[pdf_name]

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        results = []
        for pdf in self.pdf_store.values():
            hits = self._bm25_retrieve(query, pdf["chunks"], top_k=top_k)
            for h in hits:
                h["pdf_name"] = pdf["name"]
            results.extend(hits)
        return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    def get_stats(self) -> Dict:
        total_chunks = sum(len(v["chunks"]) for v in self.pdf_store.values())
        total_words  = sum(v["words"] for v in self.pdf_store.values())
        return {
            "pdfs": len(self.pdf_store),
            "total_chunks": total_chunks,
            "total_words":  total_words,
            "pdf_list": self.list_pdfs()
        }
