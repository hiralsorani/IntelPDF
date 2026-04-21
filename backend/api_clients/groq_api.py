"""
Phase 7 — Groq API Client
===========================
Handles LLaMA 3.3 70B via Groq cloud API.
"""

import os
import time
import requests
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL    = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY  = os.getenv("GROQ_API_KEY", "")


class GroqClient:
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or GROQ_API_KEY
        self.model   = model   or GROQ_MODEL

    def chat(self, messages: List[Dict], max_tokens: int = 1500,
             temperature: float = 0.3, retries: int = 3) -> str:
        headers = {
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        body = {
            "model":       self.model,
            "max_tokens":  max_tokens,
            "temperature": temperature,
            "messages":    messages
        }

        for attempt in range(retries):
            try:
                r = requests.post(GROQ_ENDPOINT, headers=headers, json=body, timeout=30)
                if r.status_code == 429:
                    wait = 8 * (attempt + 1)
                    print(f"Groq rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                if r.status_code == 401:
                    raise ValueError("Invalid Groq API key. Get one at console.groq.com")
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except requests.exceptions.Timeout:
                if attempt == retries - 1:
                    raise TimeoutError("Groq API timeout")
                time.sleep(2)
            except Exception as e:
                if attempt == retries - 1:
                    raise
                time.sleep(2)

        raise RuntimeError("Groq API failed after retries")

    def is_available(self) -> bool:
        try:
            self.chat([{"role": "user", "content": "ping"}], max_tokens=5)
            return True
        except Exception:
            return False


if __name__ == "__main__":
    client = GroqClient()
    if GROQ_API_KEY:
        resp = client.chat([{"role": "user", "content": "Say hi in 5 words."}], max_tokens=20)
        print(f"Groq: {resp}")
    else:
        print("Set GROQ_API_KEY in .env to test")
