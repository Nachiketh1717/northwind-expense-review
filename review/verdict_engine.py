"""
review/verdict_engine.py

For each receipt line item:
  1. Build a query from receipt fields + employee context
  2. MMR-retrieve relevant policy chunks
  3. Call GPT-4o with a structured-output prompt
  4. Return a VerdictResult with verdict, reasoning, cited clauses, confidence
"""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import openai
from dotenv import load_dotenv

load_dotenv()

from review.receipt_parser import ReceiptData
from retrieval.mmr_retriever import mmr_retrieve


# ── output schema ─────────────────────────────────────────────────────────────
@dataclass
class CitedClause:
    doc_id:  str
    section: str
    quote:   str          # verbatim excerpt from policy


@dataclass
class VerdictResult:
    verdict:       str                    # compliant | flagged | rejected | ambiguous
    confidence:    float                  # 0.0–1.0
    category:      str                    # receipt category
    reasoning:     str                    # LLM's explanation
    cited_clauses: list[CitedClause]      = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    low_retrieval:    bool                = False  # True if no relevant chunks found
    error:            str                 = ""


# ── prompt builder ────────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are an AI expense pre-reviewer for Northwind Logistics.
Your job: given a receipt and relevant policy excerpts, decide whether the expense is:
  - compliant   : clearly allowed by policy
  - flagged     : potentially problematic; needs human review
  - rejected    : clearly violates policy
  - ambiguous   : not enough information to determine

Rules:
1. ONLY reason from the provided policy excerpts. Do not invent rules.
2. If retrieval is weak (no clearly relevant policy text), set verdict=ambiguous and confidence≤0.4.
3. Always quote the exact policy clause that drives your verdict.
4. Be concise but complete in reasoning (2–5 sentences).

Respond ONLY with valid JSON matching this schema exactly:
{
  "verdict": "compliant|flagged|rejected|ambiguous",
  "confidence": 0.0,
  "category": "<expense category>",
  "reasoning": "<explanation>",
  "cited_clauses": [
    {
      "doc_id": "<e.g. TEP-002>",
      "section": "<e.g. §3.1>",
      "quote": "<verbatim policy text>"
    }
  ]
}"""


def _build_user_message(
    receipt: ReceiptData,
    employee: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> str:
    policy_block = ""
    for i, c in enumerate(chunks, 1):
        policy_block += (
            f"\n[{i}] {c['doc_id']} §{c['section_num']} — {c['section_title']}\n"
            f"{c['text']}\n"
        )

    return f"""## Employee Context
Name:       {employee.get('name', 'Unknown')}
Grade:      {employee.get('grade', 'Unknown')}
Department: {employee.get('department', 'Unknown')}
Trip purpose: {employee.get('trip_purpose', 'Unknown')}
Trip dates:   {employee.get('trip_start', '')} – {employee.get('trip_end', '')}

## Receipt
Vendor:    {receipt.vendor or 'Unknown'}
Date:      {receipt.date or 'Unknown'}
Amount:    {receipt.currency} {receipt.amount if receipt.amount is not None else 'Unknown'}
Category:  {receipt.category or 'Unknown'}
Attendees: {', '.join(receipt.attendees) if receipt.attendees else 'Not specified'}
Notes:     {receipt.notes or 'None'}
Raw text snippet:
{receipt.raw_text[:800] if receipt.raw_text else '(no raw text)'}

## Relevant Policy Excerpts
{policy_block if policy_block.strip() else '(No relevant policy chunks retrieved — treat as ambiguous)'}

Analyze this expense against the policy excerpts and return your verdict as JSON."""


# ── public API ────────────────────────────────────────────────────────────────
def get_verdict(
    receipt: ReceiptData,
    employee: dict[str, Any],
    persist_dir: str | None = None,
    top_k: int = 6,
    mmr_lambda: float = 0.6,
) -> VerdictResult:
    """
    Full pipeline: retrieve → prompt → parse → return VerdictResult.
    """
    # 1. Build a targeted retrieval query
    query_parts = []
    if receipt.category:
        query_parts.append(receipt.category)
    if receipt.vendor:
        query_parts.append(f"vendor: {receipt.vendor}")
    if receipt.amount:
        query_parts.append(f"amount: {receipt.amount}")
    if receipt.notes:
        query_parts.append(receipt.notes[:200])
    query_parts.append(f"employee grade {employee.get('grade', '')}")
    query = " ".join(query_parts)

    # 2. MMR retrieval
    chunks = mmr_retrieve(
        query      = query,
        top_k      = top_k,
        mmr_lambda = mmr_lambda,
        persist_dir= persist_dir,
    )
    print(f"DEBUG: query={query[:80]}, chunks={len(chunks)}, top_sim={chunks[0]['similarity_score'] if chunks else 'NO CHUNKS'}")
    low_retrieval = (
        not chunks or
        (chunks and chunks[0]["similarity_score"] < 0.15)
    )

    # 3. Call GPT-4o
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    user_msg = _build_user_message(receipt, employee, chunks)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=800,
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"^```json?\s*|```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
    except Exception as exc:
        return VerdictResult(
            verdict="ambiguous",
            confidence=0.0,
            category=receipt.category,
            reasoning="Error calling LLM.",
            low_retrieval=low_retrieval,
            retrieved_chunks=chunks,
            error=str(exc),
        )

    # 4. Parse structured response
    cited = [
        CitedClause(
            doc_id  = c.get("doc_id", ""),
            section = c.get("section", ""),
            quote   = c.get("quote", ""),
        )
        for c in data.get("cited_clauses", [])
    ]

    return VerdictResult(
        verdict          = data.get("verdict", "ambiguous"),
        confidence       = float(data.get("confidence", 0.5)),
        category         = data.get("category", receipt.category),
        reasoning        = data.get("reasoning", ""),
        cited_clauses    = cited,
        retrieved_chunks = chunks,
        low_retrieval    = low_retrieval,
    )


# ── policy Q&A (ad-hoc questions) ────────────────────────────────────────────
_QA_SYSTEM = """You are a policy assistant for Northwind Logistics.
Answer questions ONLY using the provided policy excerpts.
If the answer is not in the excerpts, say "I cannot find that in the policy library."
Always cite the specific document and section. Be concise."""


def answer_policy_question(
    question: str,
    persist_dir: str | None = None,
    top_k: int = 6,
) -> dict[str, Any]:
    chunks = mmr_retrieve(question, top_k=top_k, persist_dir=persist_dir)

    if not chunks or chunks[0]["similarity_score"] < 0.2:
        return {
            "answer": "I cannot find that in the policy library.",
            "chunks": [],
            "refused": True,
        }

    policy_block = "\n\n".join(
        f"[{c['doc_id']} §{c['section_num']}]\n{c['text']}"
        for c in chunks
    )

    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": _QA_SYSTEM},
            {"role": "user", "content": f"Policy excerpts:\n{policy_block}\n\nQuestion: {question}"},
        ],
        max_tokens=600,
        temperature=0,
    )
    return {
        "answer":  resp.choices[0].message.content.strip(),
        "chunks":  chunks,
        "refused": False,
    }
