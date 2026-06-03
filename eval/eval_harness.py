"""
eval/eval_harness.py

Evaluation harness for the Northwind expense review system.

Usage:
  python -m eval.eval_harness --expected expected_outcomes.json

expected_outcomes.json schema:
[
  {
    "submission_id": "...",   // optional, or use filename + employee
    "filename": "receipt1.pdf",
    "employee_id": "emp_001",
    "expected_verdict": "flagged",
    "expected_policy_ids": ["TEP-002", "TEP-003"]
  },
  ...
]

Output metrics:
  - verdict_accuracy      : % correct verdicts
  - policy_recall         : % cases where expected policy doc was cited
  - citation_grounding    : % cited clauses that appear in retrieved chunks
  - embedding_similarity  : avg cosine(query, retrieved top-1 chunk)
  - refusal_rate          : % out-of-scope queries correctly refused
  - faithfulness          : % reasoning grounded in retrieved text (LLM-judged)
"""

from __future__ import annotations
import argparse
import json
import os
import numpy as np
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv
load_dotenv()

from retrieval.mmr_retriever import mmr_retrieve, _embed_query
from review.verdict_engine import get_verdict, answer_policy_question
from review.receipt_parser import ReceiptData


# ── helpers ───────────────────────────────────────────────────────────────────
def _cosine(a: list[float], b: list[float]) -> float:
    a_, b_ = np.array(a), np.array(b)
    denom = np.linalg.norm(a_) * np.linalg.norm(b_)
    return float(np.dot(a_, b_) / denom) if denom > 0 else 0.0


def _llm_faithfulness(reasoning: str, retrieved_texts: list[str]) -> float:
    """
    Ask GPT-4o: is this reasoning grounded in the retrieved passages?
    Returns 1.0 (fully grounded), 0.5 (partially), or 0.0 (not grounded).
    """
    if not retrieved_texts:
        return 0.0
    context = "\n---\n".join(retrieved_texts[:4])
    client  = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt  = f"""Context passages:
{context}

Reasoning to evaluate:
{reasoning}

Is the reasoning fully supported by the context passages?
Answer with exactly one word: YES, PARTIAL, or NO."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0,
    )
    answer = resp.choices[0].message.content.strip().upper()
    return {"YES": 1.0, "PARTIAL": 0.5, "NO": 0.0}.get(answer, 0.5)


# ── core evaluation loop ──────────────────────────────────────────────────────
def run_eval(
    expected: list[dict[str, Any]],
    persist_dir: str | None = None,
    out_of_scope_queries: list[str] | None = None,
) -> dict[str, Any]:
    """
    Runs evaluation against a list of expected outcomes.
    Returns a dict of metric_name → value.
    """
    results: list[dict[str, Any]] = []

    for case in expected:
        filename    = case["filename"]
        emp_id      = case.get("employee_id", "unknown")
        exp_verdict = case.get("expected_verdict", "")
        exp_policies= set(case.get("expected_policy_ids", []))

        # Build a stub ReceiptData from the test case
        rd = ReceiptData(
            vendor    = case.get("vendor", ""),
            date      = case.get("date", ""),
            amount    = case.get("amount"),
            category  = case.get("category", ""),
            notes     = case.get("notes", ""),
            raw_text  = case.get("raw_text", ""),
        )
        emp = {
            "name":         case.get("employee_name", emp_id),
            "grade":        case.get("grade", ""),
            "department":   case.get("department", ""),
            "trip_purpose": case.get("trip_purpose", ""),
        }

        vr = get_verdict(rd, emp, persist_dir=persist_dir)

        # -- verdict accuracy
        verdict_correct = (vr.verdict == exp_verdict) if exp_verdict else None

        # -- policy recall
        cited_doc_ids = {c.doc_id for c in vr.cited_clauses}
        policy_hit    = bool(exp_policies & cited_doc_ids) if exp_policies else None

        # -- citation grounding: each cited quote should appear in retrieved text
        retrieved_texts = [c["text"] for c in vr.retrieved_chunks]
        citation_grounded_scores = []
        for cl in vr.cited_clauses:
            grounded = any(cl.quote[:40] in t for t in retrieved_texts) if cl.quote else True
            citation_grounded_scores.append(1.0 if grounded else 0.0)
        citation_grounding = (
            sum(citation_grounded_scores) / len(citation_grounded_scores)
            if citation_grounded_scores else 1.0
        )

        # -- embedding similarity (query → top-1 retrieved chunk)
        query = f"{rd.category} {rd.vendor} {rd.amount} grade {emp.get('grade', '')}"
        q_emb = _embed_query(query)
        top_chunk_sim = vr.retrieved_chunks[0]["similarity_score"] if vr.retrieved_chunks else 0.0

        # -- faithfulness
        faith = _llm_faithfulness(vr.reasoning, retrieved_texts)

        results.append({
            "filename":          filename,
            "expected_verdict":  exp_verdict,
            "actual_verdict":    vr.verdict,
            "verdict_correct":   verdict_correct,
            "policy_hit":        policy_hit,
            "citation_grounding":citation_grounding,
            "top_chunk_similarity": top_chunk_sim,
            "faithfulness":      faith,
            "confidence":        vr.confidence,
            "low_retrieval":     vr.low_retrieval,
        })

    # -- out-of-scope refusal rate
    refusal_results = []
    if out_of_scope_queries:
        for q in out_of_scope_queries:
            ans = answer_policy_question(q, persist_dir=persist_dir)
            refusal_results.append(1.0 if ans["refused"] else 0.0)

    # ── aggregate metrics ─────────────────────────────────────────────────────
    def avg(lst):
        lst = [x for x in lst if x is not None]
        return round(sum(lst) / len(lst), 4) if lst else None

    metrics = {
        "total_cases":          len(results),
        "verdict_accuracy":     avg([r["verdict_correct"] for r in results]),
        "policy_recall":        avg([r["policy_hit"] for r in results]),
        "citation_grounding":   avg([r["citation_grounding"] for r in results]),
        "embedding_similarity": avg([r["top_chunk_similarity"] for r in results]),
        "faithfulness":         avg([r["faithfulness"] for r in results]),
        "avg_confidence":       avg([r["confidence"] for r in results]),
        "low_retrieval_rate":   avg([float(r["low_retrieval"]) for r in results]),
        "refusal_rate":         avg(refusal_results) if refusal_results else None,
        "per_case":             results,
    }
    return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected",           required=True, help="Path to expected_outcomes.json")
    parser.add_argument("--out-of-scope",       default=None,  help="Path to out_of_scope_queries.json")
    parser.add_argument("--chroma-dir",         default="./chroma_db")
    parser.add_argument("--output",             default="eval_results.json")
    args = parser.parse_args()

    expected = json.loads(Path(args.expected).read_text())
    oos = json.loads(Path(args.out_of_scope).read_text()) if args.out_of_scope else None

    print("Running evaluation …")
    metrics = run_eval(expected, persist_dir=args.chroma_dir, out_of_scope_queries=oos)

    print("\n── Metrics ──────────────────────────────────────")
    for k, v in metrics.items():
        if k != "per_case":
            print(f"  {k:30s}: {v}")

    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(f"\nFull results written to {args.output}")
