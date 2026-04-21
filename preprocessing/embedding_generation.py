"""
Phase 2 — Embedding Generation
================================
Generates dense vector embeddings for chunks using
Sentence-BERT. Saves embeddings as .npy for fast loading.
"""

import numpy as np
from pathlib import Path
from typing import List
from tqdm import tqdm


def load_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load Sentence-BERT model."""
    from sentence_transformers import SentenceTransformer
    print(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def generate_embeddings(texts: List[str], model=None, batch_size: int = 32) -> np.ndarray:
    """
    Generate embeddings for a list of text chunks.

    Args:
        texts: List of chunk strings
        model: SentenceTransformer instance (loads default if None)
        batch_size: Processing batch size

    Returns:
        numpy array of shape (n_chunks, embed_dim)
    """
    if model is None:
        model = load_model()

    print(f"Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # unit vectors for cosine similarity
    )
    return embeddings


def save_embeddings(embeddings: np.ndarray, path: str = "dataset/processed_text/embeddings.npy"):
    """Save embeddings to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)
    print(f"Saved embeddings: {embeddings.shape} → {path}")


def load_embeddings(path: str = "dataset/processed_text/embeddings.npy") -> np.ndarray:
    """Load embeddings from disk."""
    return np.load(path)


def cosine_similarity(query_emb: np.ndarray, chunk_embs: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between query and all chunks."""
    # Both should be normalized
    return np.dot(chunk_embs, query_emb)


if __name__ == "__main__":
    sample_texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks with many layers.",
        "Transformers revolutionized natural language processing."
    ]
    try:
        embs = generate_embeddings(sample_texts)
        save_embeddings(embs)
        print(f"Embedding shape: {embs.shape}")
        # Test similarity
        query = embs[0]
        sims = cosine_similarity(query, embs)
        print(f"Similarities: {sims}")
    except ImportError:
        print("sentence-transformers not installed. Run: pip install sentence-transformers")
