"""
ingest/embed_store.py

Embeds policy chunks with OpenAI text-embedding-3-small and persists
them in a local ChromaDB collection.  Idempotent: skips chunks whose
IDs already exist.
"""

import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

COLLECTION_NAME  = "northwind_policies"
EMBEDDING_MODEL  = "text-embedding-3-small"
BATCH_SIZE       = 100


def _get_client(persist_dir: str | None = None) -> chromadb.ClientAPI:
    persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def get_collection(persist_dir: str | None = None) -> chromadb.Collection:
    client = _get_client(persist_dir)
    ef = OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name=EMBEDDING_MODEL,
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(
    chunks: list[dict[str, Any]],
    persist_dir: str | None = None,
) -> int:
    """
    Upsert chunks into ChromaDB.  Returns the number of new chunks added.
    """
    col = get_collection(persist_dir)
    existing_ids = set(col.get(ids=[c["id"] for c in chunks])["ids"])

    new_chunks = [c for c in chunks if c["id"] not in existing_ids]
    if not new_chunks:
        print("[embed_store] All chunks already present — nothing to add.")
        return 0

    # Build separate lists expected by Chroma
    ids       = [c["id"]   for c in new_chunks]
    documents = [c["text"] for c in new_chunks]
    metadatas = [
        {k: v for k, v in c.items() if k not in ("id", "text")}
        for c in new_chunks
    ]

    # Batch to avoid hitting embedding API rate limits
    total = 0
    for i in range(0, len(new_chunks), BATCH_SIZE):
        col.upsert(
            ids       = ids[i : i + BATCH_SIZE],
            documents = documents[i : i + BATCH_SIZE],
            metadatas = metadatas[i : i + BATCH_SIZE],
        )
        total += len(ids[i : i + BATCH_SIZE])
        print(f"[embed_store] Upserted {total}/{len(new_chunks)} chunks …")

    print(f"[embed_store] Done. {total} new chunks stored.")
    return total


def collection_stats(persist_dir: str | None = None) -> dict:
    col = get_collection(persist_dir)
    return {"count": col.count(), "name": col.name}
