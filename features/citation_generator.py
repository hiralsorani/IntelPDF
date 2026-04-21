"""
Bonus Feature — Citation Generator
=====================================
Generates formatted academic citations from retrieved chunks.
Supports APA, MLA, Chicago formats.
"""

import re
from datetime import datetime
from typing import List, Dict, Optional


def extract_metadata(pdf_name: str, text_sample: str) -> Dict:
    """
    Heuristically extract metadata from PDF name and text sample.
    In production, use a PDF metadata parser.
    """
    # Try to extract year from text
    year_match = re.search(r'\b(19|20)\d{2}\b', text_sample)
    year = year_match.group() if year_match else str(datetime.now().year)

    # Try to extract author-like patterns (e.g., "Smith et al.")
    author_match = re.search(r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:et al\.?|and)', text_sample)
    author = author_match.group(1) if author_match else "Unknown Author"

    # Clean filename as title
    title = pdf_name.replace(".pdf", "").replace("_", " ").replace("-", " ").title()

    return {"title": title, "author": author, "year": year, "filename": pdf_name}


def cite_apa(meta: Dict, page: Optional[int] = None) -> str:
    """APA 7th edition citation."""
    author = meta.get("author", "Unknown")
    year   = meta.get("year",   str(datetime.now().year))
    title  = meta.get("title",  "Untitled Document")
    page_s = f", p. {page}" if page else ""
    return f"{author}. ({year}). *{title}*{page_s}."


def cite_mla(meta: Dict, page: Optional[int] = None) -> str:
    """MLA 9th edition citation."""
    author = meta.get("author", "Unknown")
    title  = meta.get("title",  "Untitled Document")
    year   = meta.get("year",   str(datetime.now().year))
    page_s = f" {page}" if page else ""
    return f'{author}. "{title}." {year}{page_s}.'


def cite_chicago(meta: Dict, page: Optional[int] = None) -> str:
    """Chicago 17th edition (notes-bibliography)."""
    author = meta.get("author", "Unknown")
    title  = meta.get("title",  "Untitled Document")
    year   = meta.get("year",   str(datetime.now().year))
    page_s = f", {page}" if page else ""
    return f'{author}. *{title}*. {year}{page_s}.'


def generate_citations(chunks: List[Dict], style: str = "apa") -> List[Dict]:
    """
    Generate citations for a list of retrieved chunks.

    Args:
        chunks: List of {text, pdf_name, page_approx, ...}
        style:  'apa' | 'mla' | 'chicago'

    Returns:
        List of {chunk_index, citation, page, text_snippet}
    """
    cite_fn = {"apa": cite_apa, "mla": cite_mla, "chicago": cite_chicago}.get(
        style.lower(), cite_apa
    )
    results = []
    seen    = set()

    for chunk in chunks:
        pdf_name = chunk.get("pdf_name", "document.pdf")
        page     = chunk.get("page_approx", 1)
        text     = chunk.get("text", "")

        key = (pdf_name, page)
        if key in seen:
            continue
        seen.add(key)

        meta     = extract_metadata(pdf_name, text)
        citation = cite_fn(meta, page=page)
        results.append({
            "citation":     citation,
            "pdf_name":     pdf_name,
            "page":         page,
            "text_snippet": text[:120] + "…",
            "style":        style.upper()
        })

    return results


def format_references(citations: List[Dict]) -> str:
    """Format citations as a References / Works Cited section."""
    if not citations:
        return ""
    style = citations[0].get("style", "APA")
    header = {"APA": "References", "MLA": "Works Cited", "CHICAGO": "Bibliography"}.get(style, "References")
    lines  = [f"\n## {header}\n"]
    for c in citations:
        lines.append(f"- {c['citation']}")
    return "\n".join(lines)


if __name__ == "__main__":
    sample_chunks = [
        {"pdf_name": "attention_is_all_you_need.pdf", "page_approx": 3,
         "text": "Vaswani et al. (2017) introduced the Transformer architecture."},
        {"pdf_name": "bert_paper.pdf", "page_approx": 1,
         "text": "Devlin et al. (2018) proposed BERT for language representation."},
    ]
    for style in ["apa", "mla", "chicago"]:
        print(f"\n=== {style.upper()} ===")
        cites = generate_citations(sample_chunks, style=style)
        print(format_references(cites))
