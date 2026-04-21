"""
Phase 6 — LLaMA Integration
==============================
Unified interface for LLaMA via Groq (cloud) and Ollama (local).
Handles retries, rate limits, and context management.
"""

import os
import time
import json
import requests
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()


class LLaMAClient:

    def __init__(self, backend: str = "groq"):
        self.backend = backend.lower()
        assert self.backend in ("groq", "ollama"), "backend must be 'groq' or 'ollama'"

        # Groq config
        self.groq_key      = os.getenv("GROQ_API_KEY", "")
        self.groq_model    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.groq_endpoint = "https://api.groq.com/openai/v1/chat/completions"

        # Ollama config
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")
        self.ollama_url   = f"{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}/api/chat"

    def chat(self, messages: List[Dict], max_tokens: int = 1500,
             temperature: float = 0.3, retries: int = 3) -> str:
        """
        Send messages to LLaMA and return response string.

        Args:
            messages:    [{"role": "user"|"assistant"|"system", "content": str}]
            max_tokens:  Max tokens to generate
            temperature: Sampling temperature
            retries:     Number of retry attempts on failure
        """
        for attempt in range(retries):
            try:
                if self.backend == "groq":
                    return self._call_groq(messages, max_tokens, temperature)
                else:
                    return self._call_ollama(messages, max_tokens, temperature)
            except RateLimitError as e:
                wait = 8 * (attempt + 1)
                print(f"Rate limited. Waiting {wait}s... (attempt {attempt+1}/{retries})")
                time.sleep(wait)
            except Exception as e:
                if attempt == retries - 1:
                    raise
                time.sleep(2)
        raise RuntimeError(f"Failed after {retries} attempts")

    def _call_groq(self, messages, max_tokens, temperature) -> str:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.groq_key}"
        }
        body = {
            "model": self.groq_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages
        }
        r = requests.post(self.groq_endpoint, headers=headers, json=body, timeout=30)
        if r.status_code == 429:
            raise RateLimitError("Groq rate limit hit")
        if r.status_code == 401:
            raise AuthError("Invalid Groq API key")
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _call_ollama(self, messages, max_tokens, temperature) -> str:
        body = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature}
        }
        r = requests.post(self.ollama_url, json=body, timeout=120)
        if r.status_code == 404:
            raise ModelNotFoundError(f"Ollama model '{self.ollama_model}' not found. Run: ollama pull {self.ollama_model}")
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("content", "") or data.get("response", "")

    def rag_query(self, question: str, chunks: List[str],
                  web_results: List[Dict] = None, history: List[Dict] = None) -> str:
        """
        Full RAG query: inject chunks + web results → generate answer.
        """
        ctx_parts = []
        if chunks:
            ctx_parts.append("=== PDF DOCUMENT CONTENT ===\n" +
                "\n\n---\n\n".join(f"[Chunk {i+1}]\n{c[:800]}" for i, c in enumerate(chunks)))
        if web_results:
            ctx_parts.append("=== WEB RESULTS ===\n" +
                "\n\n---\n\n".join(f"[{r.get('source','Web')}] {r.get('title','')}\n{r.get('snippet','')}" for r in web_results))
        if not ctx_parts:
            ctx_parts.append("No document provided. Answer from general knowledge.")

        system = f"""You are ChatPDF, an expert document AI assistant.
RULES:
1. Answer ONLY from the document content below
2. Use **bold** for key terms
3. If not in document: say "This is not mentioned in the document"

{chr(10).join(ctx_parts)}"""

        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(history[-6:])
        messages.append({"role": "user", "content": question})
        return self.chat(messages)


class RateLimitError(Exception): pass
class AuthError(Exception): pass
class ModelNotFoundError(Exception): pass


if __name__ == "__main__":
    # Test Groq connection
    client = LLaMAClient(backend="groq")
    try:
        resp = client.chat([{"role": "user", "content": "Say hello in one sentence."}], max_tokens=50)
        print(f"Groq response: {resp}")
    except Exception as e:
        print(f"Groq error: {e}")

    # Test Ollama connection
    client2 = LLaMAClient(backend="ollama")
    try:
        resp2 = client2.chat([{"role": "user", "content": "Say hello in one sentence."}], max_tokens=50)
        print(f"Ollama response: {resp2}")
    except Exception as e:
        print(f"Ollama error: {e}")
