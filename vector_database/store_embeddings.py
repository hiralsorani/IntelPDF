"""
Phase 7 — Store Embeddings
============================
Stores PDF chunks and their embeddings in ChromaDB.
"""

import uuid
import json
from typing import List, Dict
from pathlib import Path
from chromadb_setup import get_client, get_or_create_collection


def store_chunks(chunks: List[Dict], pdf_name: str,
                 collection=None, batch_size: int = 64) -> int:
    """
    Store text chunks in ChromaDB.

    Args:
        chunks:      List of {"text": str, "chunk_index": int, "page_approx": int, ...}
        pdf_name:    Source PDF filename
        collection:  ChromaDB collection (created if None)
        batch_size:  Batch size for insertion

    Returns:
        Number of chunks stored
    """
    if collection is None:
        client     = get_client()
        collection = get_or_create_collection(client)

    texts     = [c["text"] if isinstance(c, dict) else c for c in chunks]
    metadatas = []
    ids       = []

    for i, chunk in enumerate(chunks):
        chunk_idx = chunk.get("chunk_index", i) if isinstance(chunk, dict) else i
        page      = chunk.get("page_approx", 1)  if isinstance(chunk, dict) else 1

        metadatas.append({
            "pdf_name":    pdf_name,
            "chunk_index": chunk_idx,
            "page_approx": page,
            "word_count":  len(texts[i].split())
        })
        ids.append(f"{pdf_name}_{chunk_idx}_{uuid.uuid4().hex[:8]}")

    # Insert in batches
    stored = 0
    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        collection.add(
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end]
        )
        stored += len(texts[start:end])

    print(f"Stored {stored} chunks from '{pdf_name}' in ChromaDB")
    return stored


def delete_pdf_chunks(pdf_name: str, collection=None):
    """Remove all chunks for a given PDF from the collection."""
    if collection is None:
        client     = get_client()
        collection = get_or_create_collection(client)

    results = collection.get(where={"pdf_name": pdf_name})
    if results["ids"]:
        collection.delete(ids=results["ids"])
        print(f"Deleted {len(results['ids'])} chunks for '{pdf_name}'")
    else:
        print(f"No chunks found for '{pdf_name}'")


if __name__ == "__main__":
    sample_chunks = [
        {"text": "Deep learning is a type of machine learning.", "chunk_index": 0, "page_approx": 1},
        {"text": "Transformers use self-attention mechanisms.",   "chunk_index": 1, "page_approx": 1},
        {"text": "BERT is a bidirectional transformer model.",   "chunk_index": 2, "page_approx": 2},
    ]
    try:
        n = store_chunks(sample_chunks, "sample.pdf")
        print(f"Stored {n} sample chunks")
    except Exception as e:
        print(f"Error: {e}")
