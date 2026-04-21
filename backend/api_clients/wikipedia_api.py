"""
Phase 7 — Wikipedia API Client
================================
Fetches Wikipedia summaries for web-augmented RAG.
"""

import requests
from typing import Optional, Dict


class WikipediaSearcher:
    BASE = "https://en.wikipedia.org/api/rest_v1/page/summary"

    def search(self, query: str, words: int = 5) -> Optional[Dict]:
        """
        Fetch Wikipedia summary for query.
        Uses first 5 words for best disambiguation.
        """
        term = " ".join(query.split()[:words])
        try:
            r = requests.get(f"{self.BASE}/{requests.utils.quote(term)}", timeout=6)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            data = r.json()
            if data.get("type") == "disambiguation" or not data.get("extract"):
                return None
            return {
                "title":   data["title"],
                "snippet": data["extract"][:400],
                "source":  "Wikipedia",
                "url":     data.get("content_urls", {}).get("desktop", {}).get("page", "")
            }
        except Exception:
            return None


if __name__ == "__main__":
    searcher = WikipediaSearcher()
    result   = searcher.search("machine learning deep learning")
    if result:
        print(f"Title:   {result['title']}")
        print(f"Snippet: {result['snippet'][:120]}...")
    else:
        print("No result found")
