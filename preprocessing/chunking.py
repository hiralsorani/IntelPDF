"""
Phase 2 — Adaptive Semantic Chunking
=====================================
Splits cleaned PDF text into overlapping chunks.
Strategy adapts to document size for optimal retrieval.
"""

import re
import json
from dataclasses import dataclass, asdict
from typing import List
from pathlib import Path


@dataclass
class Chunk:
    text: str
    word_count: int
    chunk_index: int
    page_approx: int
    source_pdf: str = ""
    score: float = 0.0


def get_strategy(file_size_bytes: int) -> dict:
    """Choose chunk size based on document size."""
    pages_est = file_size_bytes / 5000
    if pages_est <= 5:
        return {"label": "Small",  "target": 200, "overlap": 30,  "desc": "150–250 words"}
    elif pages_est <= 50:
        return {"label": "Medium", "target": 300, "overlap": 50,  "desc": "250–350 words"}
    else:
        return {"label": "Large",  "target": 425, "overlap": 70,  "desc": "350–500 words"}


def chunk_text(text: str, strategy: dict, source_pdf: str = "", total_pages: int = 1) -> List[Chunk]:
    """
    Sentence-boundary-aware chunking with overlap.

    Args:
        text: Full cleaned document text
        strategy: From get_strategy()
        source_pdf: Source filename
        total_pages: For page approximation

    Returns:
        List[Chunk]
    """
    target = strategy["target"]
    overlap = strategy["overlap"]

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip() and len(s.split()) > 3]

    chunks = []
    buffer, word_count = [], 0

    for sentence in sentences:
        sw = len(sentence.split())
        if word_count >= target * 1.1 and buffer:
            chunk_text_str = " ".join(buffer)
            page_approx = max(1, min(
                round(len(chunks) / max(1, len(sentences)) * total_pages) + 1,
                total_pages
            ))
            chunks.append(Chunk(
                text=chunk_text_str,
                word_count=word_count,
                chunk_index=len(chunks),
                page_approx=page_approx,
                source_pdf=source_pdf
            ))
            # Overlap: carry last N words into next chunk
            ow = " ".join(buffer).split()[-overlap:]
            buffer = [" ".join(ow)] if ow else []
            word_count = len(ow)

        buffer.append(sentence)
        word_count += sw

    # Remaining buffer
    if buffer and word_count > 10:
        chunks.append(Chunk(
            text=" ".join(buffer),
            word_count=word_count,
            chunk_index=len(chunks),
            page_approx=total_pages,
            source_pdf=source_pdf
        ))

    if not chunks:
        chunks = [Chunk(text=text, word_count=len(text.split()), chunk_index=0, page_approx=1, source_pdf=source_pdf)]

    return chunks


def save_chunks(chunks: List[Chunk], output_path: str = "dataset/processed_text/cleaned_text.json"):
    """Save chunks to JSON for later retrieval."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(c) for c in chunks]
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(chunks)} chunks to {output_path}")


if __name__ == "__main__":
    sample = ("Natural language processing is a subfield of AI. " * 30)
    strategy = get_strategy(50_000)
    chunks = chunk_text(sample, strategy, "test.pdf", 10)
    print(f"Strategy: {strategy['label']}")
    print(f"Chunks: {len(chunks)}")
    for c in chunks[:3]:
        print(f"  [{c.chunk_index}] {c.word_count} words, page ~{c.page_approx}")
