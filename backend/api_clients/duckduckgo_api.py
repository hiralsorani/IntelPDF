"""
Phase 7 — DuckDuckGo API Client
=================================
Fetches web search results from DuckDuckGo Instant Answers API.
"""

import requests
from typing import List, Dict

class DuckDuckGoSearcher:
    BASE = "https://api.duckduckgo.com/"

    def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """
        Search DuckDuckGo Instant Answers API.
        Returns list of {title, snippet, source, url}.
        """
        params = {
            "q":             query,
            "format":        "json",
            "no_html":       "1",
            "skip_disambig": "1"
        }
        results = []
        try:
            r = requests.get(self.BASE, params=params, timeout=6)
            r.raise_for_status()
            data = r.json()

            # Abstract (main result)
            if data.get("AbstractText"):
                results.append({
                    "title":   data.get("Heading", query),
                    "snippet": data["AbstractText"][:400],
                    "source":  "DuckDuckGo",
                    "url":     data.get("AbstractURL", "")
                })

            # Direct answer
            if data.get("Answer"):
                results.append({
                    "title":   "Quick Answer",
                    "snippet": str(data["Answer"])[:200],
                    "source":  "DuckDuckGo",
                    "url":     ""
                })

            # Related topics
            for topic in data.get("RelatedTopics", []):
                if len(results) >= max_results:
                    break
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append({
                        "title":   topic["Text"][:60],
                        "snippet": topic["Text"][:300],
                        "source":  "DuckDuckGo",
                        "url":     topic.get("FirstURL", "")
                    })

        except Exception as e:
            print(f"DuckDuckGo search error: {e}")

        return results[:max_results]


if __name__ == "__main__":
    searcher = DuckDuckGoSearcher()
    results  = searcher.search("what is retrieval augmented generation")
    for i, r in enumerate(results):
        print(f"[{i+1}] {r['title']}")
        print(f"     {r['snippet'][:100]}...")
