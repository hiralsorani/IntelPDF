"""
Phase 7 — Flask Backend Entry Point
=====================================
Run: python backend/app.py
"""

import os
import sys

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask
from flask_cors import CORS
from dotenv import load_dotenv
from routes import register_routes

load_dotenv()

app = Flask(__name__)
CORS(app, origins=["*"])   # Allow frontend (file://, localhost)

# Register all API routes
register_routes(app)


@app.route("/health")
def health():
    return {"status": "ok", "version": "2.0", "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")}


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_ENV", "development") == "development"
    print(f"\*** Chat-with-PDF backend starting on http://localhost:{port}")
    print(f"   Model: {os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}")
    print(f"   Ollama: {os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
