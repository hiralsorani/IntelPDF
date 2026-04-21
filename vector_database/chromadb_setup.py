"""
Phase 7 — ChromaDB Setup
==========================
Initializes ChromaDB for persistent vector storage.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PERSIST_DIR  = os.getenv("CHROMA_PERSIST_DIR", "./vector_database/chroma_store")
COLLECTION   = os.getenv("CHROMA_COLLECTION",  "pdf_chunks")


def get_client(persist_dir: str = PERSIST_DIR):
    """Return a persistent ChromaDB client."""
    try:
        import chromadb
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=persist_dir)
        print(f"ChromaDB client ready: {persist_dir}")
        return client
    except ImportError:
        raise ImportError("chromadb not installed. Run: pip install chromadb")


def get_or_create_collection(client=None, name: str = COLLECTION,
                              embedding_fn=None):
    if client is None:
        client = get_client()

    try:
        import chromadb.utils.embedding_functions as ef
        if embedding_fn is None:
            try:
                emb_fn = ef.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2"
                )
            except Exception:
                emb_fn = ef.DefaultEmbeddingFunction()
        else:
            emb_fn = embedding_fn

        collection = client.get_or_create_collection(
            name=name,
            embedding_function=emb_fn,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"Collection '{name}': {collection.count()} documents")
        return collection
    except Exception as e:
        print(f"Collection setup error: {e}")
        raise


def reset_collection(name: str = COLLECTION):
    """Delete and recreate collection (clears all data)."""
    client = get_client()
    try:
        client.delete_collection(name)
        print(f"Deleted collection: {name}")
    except Exception:
        pass
    return get_or_create_collection(client, name)


def collection_stats(collection) -> dict:
    """Return basic stats about a collection."""
    count = collection.count()
    return {
        "name": collection.name,
        "count": count,
        "metadata": collection.metadata
    }


if __name__ == "__main__":
    try:
        client = get_client()
        col    = get_or_create_collection(client)
        stats  = collection_stats(col)
        print(f"Stats: {stats}")
    except Exception as e:
        print(f"ChromaDB error: {e}")
        print("Install: pip install chromadb sentence-transformers")
