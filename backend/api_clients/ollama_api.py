"""
Phase 7 — Ollama API Client
=============================
Handles local LLaMA 3.2 via Ollama (http://localhost:11434).
"""

import os
import requests
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


class OllamaClient:
    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (base_url or OLLAMA_URL).rstrip("/")
        self.model    = model or OLLAMA_MODEL
        self.chat_url = f"{self.base_url}/api/chat"

    def chat(self, messages: List[Dict], max_tokens: int = 1500,
             temperature: float = 0.4) -> str:
        body = {
            "model":   self.model,
            "messages": messages,
            "stream":   False,
            "options":  {"num_predict": max_tokens, "temperature": temperature}
        }
        try:
            r = requests.post(self.chat_url, json=body, timeout=120)
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Cannot reach Ollama at {self.base_url}.\n"
                "Setup: 1) Install from ollama.com  2) Run: ollama serve  "
                f"3) Pull: ollama pull {self.model}"
            )

        if r.status_code == 404:
            raise ValueError(f"Model '{self.model}' not found. Run: ollama pull {self.model}")
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("content", "") or data.get("response", "")

    def list_models(self) -> List[str]:
        """List available Ollama models."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False


if __name__ == "__main__":
    client = OllamaClient()
    if client.is_available():
        models = client.list_models()
        print(f"Ollama available. Models: {models}")
        if OLLAMA_MODEL in models or any(OLLAMA_MODEL in m for m in models):
            resp = client.chat([{"role": "user", "content": "Say hi in 5 words."}], max_tokens=20)
            print(f"Ollama: {resp}")
    else:
        print(f"Ollama not running at {OLLAMA_URL}")
        print("Start with: ollama serve")
