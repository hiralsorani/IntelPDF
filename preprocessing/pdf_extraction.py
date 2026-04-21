"""
Phase 2 — PDF Extraction
========================
Extracts text from PDF files using pdfplumber (primary)
with PyPDF2 as fallback. Preserves page structure.
"""

import pdfplumber
import PyPDF2
from pathlib import Path
from typing import List, Dict
import re


def extract_with_pdfplumber(pdf_path: str) -> List[Dict]:
    """Extract text page-by-page using pdfplumber (best quality)."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = re.sub(r'\s+', ' ', text).strip()
            pages.append({
                "page": i + 1,
                "text": text,
                "word_count": len(text.split()),
                "char_count": len(text)
            })
    return pages


def extract_with_pypdf2(pdf_path: str) -> List[Dict]:
    """Fallback extraction using PyPDF2."""
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = re.sub(r'\s+', ' ', text).strip()
            pages.append({
                "page": i + 1,
                "text": text,
                "word_count": len(text.split()),
                "char_count": len(text)
            })
    return pages


def extract_pdf(pdf_path: str) -> Dict:
    """
    Main extraction function with quality check and fallback.

    Returns:
        {
            "path": str,
            "total_pages": int,
            "total_words": int,
            "pages": [{"page": int, "text": str, ...}],
            "full_text": str,
            "method": str
        }
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    # Try pdfplumber first
    try:
        pages = extract_with_pdfplumber(pdf_path)
        method = "pdfplumber"
    except Exception as e:
        print(f"pdfplumber failed ({e}), falling back to PyPDF2")
        pages = extract_with_pypdf2(pdf_path)
        method = "pypdf2"

    full_text = "\n\n".join(p["text"] for p in pages if p["text"])
    total_words = sum(p["word_count"] for p in pages)

    return {
        "path": str(path),
        "name": path.name,
        "total_pages": len(pages),
        "total_words": total_words,
        "pages": pages,
        "full_text": full_text,
        "method": method
    }


def save_extracted(result: Dict, output_dir: str = "dataset/extracted_text"):
    """Save extracted text to output directory."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(result["path"]).stem
    with open(out / f"{name}.txt", "w", encoding="utf-8") as f:
        f.write(result["full_text"])
    print(f"Saved: {out / name}.txt ({result['total_words']} words, {result['total_pages']} pages)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = extract_pdf(sys.argv[1])
        save_extracted(result)
        print(f"Extracted: {result['total_pages']} pages, {result['total_words']} words via {result['method']}")
