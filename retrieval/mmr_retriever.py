"""
retrieval/mmr_retriever.py

Maximal Marginal Relevance (MMR) retrieval over ChromaDB.

MMR balances relevance (similarity to query) with diversity
(dissimilarity among returned chunks) so the LLM sees a richer
set of policy clauses instead of near-duplicate passages.

  λ = 1  →  pure similarity (standard top-k)
  λ = 0  →  pure diversity
  λ = 0.6 (default) →  good balance for policy retrieval
"""

from __future__ import annotations
import os
import numpy as np
from typing import Any

import openai
from dotenv import load_dotenv

load_dotenv()

from ingest.embed_store import get_collection

EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TOP_K   = 6
DEFAULT_LAMBDA  = 0.6
FETCH_FACTOR    = 5          # fetch top_k * FETCH_FACTOR candidates, then re-rank


def _embed_query(text: str) -> list[float]:
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def mmr_retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    mmr_lambda: float = DEFAULT_LAMBDA,
    persist_dir: str | None = None,
    filter_doc_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Returns up to `top_k` chunks selected via MMR.

    Each returned dict has:
      text, doc_id, title, section_num, section_title,
      filename, mmr_score, similarity_score
    """
    col = get_collection(persist_dir)

    if col.count() == 0:
        return []

    q_emb = np.array(_embed_query(query))
    n_candidates = min(top_k * FETCH_FACTOR, col.count())

    where = None
    if filter_doc_ids:
        where = {"doc_id": {"$in": filter_doc_ids}}

    results = col.query(
        query_embeddings=[q_emb.tolist()],
        n_results=n_candidates,
        where=where,
        include=["documents", "metadatas", "embeddings", "distances"],
    )

    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]
    embeddings = results["embeddings"][0]

    if not docs:
        return []

    # Convert Chroma cosine distance → similarity score
    similarities = [1.0 - d for d in distances]
    doc_embs = [np.array(e) for e in embeddings]

    # ── MMR greedy selection ──────────────────────────────────────────────────
    selected_indices: list[int] = []
    candidate_indices = list(range(len(docs)))

    for _ in range(min(top_k, len(docs))):
        best_idx = -1
        best_score = -float("inf")

        for idx in candidate_indices:
            if idx in selected_indices:
                continue
            rel_score = similarities[idx]

            if not selected_indices:
                redundancy = 0.0
            else:
                redundancy = max(
                    _cosine(doc_embs[idx], doc_embs[s]) for s in selected_indices
                )

            score = mmr_lambda * rel_score - (1 - mmr_lambda) * redundancy
            if score > best_score:
                best_score = score
                best_idx   = idx

        if best_idx == -1:
            break
        selected_indices.append(best_idx)

    # ── Build output ──────────────────────────────────────────────────────────
    output = []
    for rank, idx in enumerate(selected_indices):
        output.append({
            "text":           docs[idx],
            "doc_id":         metas[idx].get("doc_id", ""),
            "title":          metas[idx].get("title", ""),
            "filename":       metas[idx].get("filename", ""),
            "section_num":    metas[idx].get("section_num", ""),
            "section_title":  metas[idx].get("section_title", ""),
            "similarity_score": round(similarities[idx], 4),
            "mmr_rank":       rank + 1,
        })
    return output
