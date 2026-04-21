"""
Phase 7 — API Routes
======================
Defines all REST endpoints for the Chat-with-PDF backend.
"""

import os
import sys
import tempfile
from pathlib import Path
from flask import request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference_pipeline import InferencePipeline


# Single shared pipeline instance
_pipeline = None

def get_pipeline() -> InferencePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = InferencePipeline()
    return _pipeline


def register_routes(app):

    # ── Upload PDF ──────────────────────────────────────────────
    @app.route("/api/upload", methods=["POST"])
    def upload_pdf():
        """Accept PDF file, extract text, chunk, store embeddings."""
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        f = request.files["file"]
        if not f.filename.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files supported"}), 400

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            f.save(tmp.name)
            tmp_path = tmp.name

        try:
            result = get_pipeline().process_pdf(tmp_path, f.filename)
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    # ── Chat ────────────────────────────────────────────────────
    @app.route("/api/chat", methods=["POST"])
    def chat():
        """
        RAG chat endpoint.
        Body: {query, history, pdf_names, mode, model}
        """
        data = request.get_json(silent=True) or {}
        query   = data.get("query", "").strip()
        history = data.get("history", [])
        model   = data.get("model", "groq")
        mode    = data.get("mode", "all")        # all | pdf | web

        if not query:
            return jsonify({"error": "Empty query"}), 400

        try:
            result = get_pipeline().answer(
                query=query,
                history=history,
                model=model,
                mode=mode
            )
            return jsonify(result)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ── List PDFs ────────────────────────────────────────────────
    @app.route("/api/pdfs", methods=["GET"])
    def list_pdfs():
        """List all indexed PDFs."""
        try:
            pdfs = get_pipeline().list_pdfs()
            return jsonify({"pdfs": pdfs})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ── Delete PDF ───────────────────────────────────────────────
    @app.route("/api/pdfs/<pdf_name>", methods=["DELETE"])
    def delete_pdf(pdf_name):
        """Remove a PDF and its chunks from the index."""
        try:
            get_pipeline().delete_pdf(pdf_name)
            return jsonify({"message": f"Deleted: {pdf_name}"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ── Analytics ────────────────────────────────────────────────
    @app.route("/api/analytics", methods=["GET"])
    def analytics():
        """Return document and chat analytics."""
        try:
            stats = get_pipeline().get_stats()
            return jsonify(stats)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ── Search ───────────────────────────────────────────────────
    @app.route("/api/search", methods=["POST"])
    def search():
        """Semantic chunk search without generation."""
        data  = request.get_json(silent=True) or {}
        query = data.get("query", "")
        top_k = data.get("top_k", 5)
        try:
            chunks = get_pipeline().search(query, top_k=top_k)
            return jsonify({"chunks": chunks})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
