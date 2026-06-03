# Northwind Logistics — AI Expense Pre-Review System

> AI-assisted expense pre-reviewer that ingests receipts, retrieves relevant policy clauses via RAG, and produces cited verdicts (compliant / flagged / rejected / ambiguous) for human reviewers to act on.

**Live URL:** `https://northwind-expense-review-ivgq5zcfmaztc824ab9t4y.streamlit.app/  
**GitHub:** `https://github.com/Nachiketh1717/northwind-expense-review`

---

## Quick Start (Local)

```bash
git clone https://github.com/<you>/northwind-expense-review
cd northwind-expense-review
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Set up environment
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY

# 2. Place policy PDFs
cp /path/to/policies/*.pdf data/policies/

# 3. Place submission folders
cp -r /path/to/submissions/* data/submissions/

# 4. Ingest policies (one-time)
python run_ingest.py --policies-dir data/policies --chroma-dir ./chroma_db

# 5. Run the app
streamlit run app.py
```

**Required API keys:**
| Key | Purpose |
|-----|---------|
| `OPENAI_API_KEY` | Embeddings (text-embedding-3-small), GPT-4o for verdicts + vision |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Streamlit UI (app.py)                    │
│  New Submission │ History │ Policy Q&A │ Admin               │
└────────────────────────────┬────────────────────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │          Review Pipeline              │
          │                                       │
          │  Receipt Parser (PDF/image/text)      │
          │       ↓                               │
          │  MMR Retriever (ChromaDB)             │
          │       ↓                               │
          │  Verdict Engine (GPT-4o)              │
          │       ↓                               │
          │  VerdictResult (structured JSON)      │
          └──────────────────┬──────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │        Persistence Layer             │
          │  SQLite: employees, submissions,     │
          │          line_items, overrides       │
          └─────────────────────────────────────┘
                             │
          ┌──────────────────▼──────────────────┐
          │      Vector Store (ChromaDB)         │
          │  ~800-1200 chunks, cosine space      │
          │  text-embedding-3-small (1536-dim)   │
          └─────────────────────────────────────┘
```

### Ingestion Pipeline

```
policy PDFs
    │
    ▼ pdfplumber text extraction
    │
    ▼ Document metadata extraction
    │  (doc_id, version, owner, title)
    │
    ▼ Hierarchical section splitting
    │  Regex on numbered headers: "3.1. Topic"
    │
    ▼ Semantic paragraph chunking
    │  ≤400 tokens per chunk, 60-token overlap
    │
    ▼ OpenAI text-embedding-3-small
    │
    ▼ ChromaDB upsert (idempotent)
```

---

## Design Decisions and Tradeoffs

### Chunking: Hierarchical + Semantic

**Why:** Policy documents are structured (numbered sections), so hierarchical splitting preserves the logical unit — a clause. Pure sentence chunking would split "Subject to §3.1, the cap is $75. This includes tax." across two chunks losing the reference context. Pure document chunking produces chunks too large for precise citation.

**Tradeoff:** If a policy cross-references another doc (e.g. "see TEP-002 §3"), the referenced content is in a different chunk. Mitigated by retrieving top-6 chunks with MMR, which naturally pulls in related content.

**Overlap:** 60-token overlap between paragraph chunks prevents a sentence that straddles a boundary from being lost.

### Retrieval: MMR (Maximal Marginal Relevance)

**Why:** A meal receipt might match both "TEP-002 §3 meal caps" and "TEP-002 §3.1 meal caps for domestic travel" — two near-duplicate chunks. Pure top-k returns both; MMR penalizes redundancy (λ=0.6) so the second slot goes to a diverse chunk (e.g., alcohol policy, per-diem rates) that might catch a different violation.

**Tradeoff:** MMR is greedy — it doesn't guarantee the globally optimal diverse set. In practice it's much better than top-k for policy retrieval where documents have repetitive phrasing.

**λ=0.6:** Weighted toward relevance. Policy Q&A needs precision; λ could be lowered to 0.4 for exploratory questions.

### Verdict Model: GPT-4o with JSON mode

**Why:** GPT-4o's structured output (response_format: json_object) guarantees parseable verdicts. Free-text parsing is fragile with policy language full of conditionals and cross-references.

**Tradeoff:** GPT-4o is ~10x more expensive than GPT-4o-mini. For verdicts, this is the right call — a wrong verdict erodes reviewer trust. For the Q&A faithfulness eval loop we use gpt-4o-mini to save cost.

**Confidence calibration:** We don't force the model to be confident. Low-retrieval cases (top similarity < 0.25) return verdict=ambiguous with confidence ≤ 0.4, flagging the reviewer to investigate manually. This is more valuable than a confident wrong answer.

### Vision: GPT-4o for image receipts

**Why:** Many real receipts are photos or scanned PDFs with no selectable text. pdfplumber silently returns empty strings. We detect this (< 80 chars extracted) and fall back to GPT-4o vision.

**Tradeoff:** Vision calls are the most expensive per-receipt (~$0.01 each for a high-detail image). For high volume, a cheaper OCR service (Google Vision, AWS Textract) would pre-extract text and hand off to GPT-4o-mini for structured parsing.

### Receipt Parser: Multi-format

Handles PDF (text + scanned), JPG/PNG, and TXT. The parser extracts: vendor, date, amount, currency, category, attendees, notes. Category detection is critical because the retrieval query is category-anchored.

### Persistence: SQLite

**Why:** Zero infrastructure, survives restarts, auditable. Submissions processed yesterday are visible today. The override table gives a full audit trail of who changed what, when.

**Tradeoff:** Not suited for high concurrency or multi-instance deployments. At 10,000 submissions/day (see scaling section), migrate to PostgreSQL with a connection pool.

### When to Flag vs Reject vs Ambiguous

| State | Meaning |
|-------|---------|
| **compliant** | Receipt clearly within policy bounds, citation found |
| **flagged** | Potentially over limit, unusual category, or context-dependent (needs human) |
| **rejected** | Clear policy violation (alcohol solo trip, first class, personal expense) |
| **ambiguous** | Retrieval weak OR policy silent on this case — human must decide |

The system never marks something rejected unless a clear, cited clause supports it. When in doubt: flag or ambiguous.

---

## Evaluation Harness

```bash
# Prepare expected outcomes file (see eval/eval_harness.py for schema)
python -m eval.eval_harness \
  --expected expected_outcomes.json \
  --out-of-scope out_of_scope_queries.json \
  --chroma-dir ./chroma_db \
  --output eval_results.json
```

### Metrics

| Metric | What it measures |
|--------|-----------------|
| `verdict_accuracy` | % verdicts matching expected outcomes |
| `policy_recall` | % cases where the correct policy doc was cited |
| `citation_grounding` | % cited quotes that appear verbatim in retrieved chunks |
| `embedding_similarity` | Avg cosine(query, top retrieved chunk) — retrieval quality |
| `faithfulness` | % reasoning grounded in retrieved text (LLM-judged) |
| `refusal_rate` | % out-of-scope queries correctly refused (target: 1.0) |

**Why these metrics:** Verdict accuracy is the obvious one, but it's insufficient alone. A system can get right verdicts for wrong reasons (e.g., hallucinated policy). Citation grounding catches this: if the cited quote doesn't appear in retrieved text, the model invented it. Refusal rate is specifically tested because the brief requires the system to "decline questions outside the policy library rather than fabricate."

---

## Cost Estimates

### Per submission (5 receipts, mixed PDF/image)

| Step | Model | Approx cost |
|------|-------|------------|
| Receipt parsing — 3 text PDFs | pdfplumber | $0.00 |
| Receipt parsing — 2 image receipts | GPT-4o vision | $0.02 |
| 5 × verdict queries (embeddings) | text-embedding-3-small | $0.001 |
| 5 × verdict completions | GPT-4o (800 tok in/out) | $0.05 |
| **Total** | | **~$0.07 / submission** |

### Scale to 10,000 submissions/day

| Item | Daily cost |
|------|-----------|
| 50,000 receipt parsings | ~$200 (assuming 30% images) |
| 50,000 verdict completions | ~$500 |
| Embedding queries | ~$10 |
| **Total** | **~$710/day** |

**To reduce cost at scale:**
1. Use GPT-4o-mini for verdict generation when confidence from retrieval is high (>0.8 similarity score). Route to GPT-4o only for ambiguous/flagged cases.
2. Use a dedicated OCR service (Textract, $1.50/1000 pages) instead of GPT-4o vision for receipt extraction.
3. Cache embeddings for common vendor names.
4. Batch receipt processing asynchronously with a queue (Celery + Redis).

---

## What I'd Do Next

1. **Fine-tune embedding model** on policy documents + receipt text pairs for better domain alignment.
2. **Re-ranking** — add a cross-encoder reranker (BGE, Cohere) between MMR retrieval and LLM prompt to improve precision.
3. **Policy version tracking** — when a policy is updated, re-chunk and re-embed only the changed sections, and mark old verdicts as based on superseded policy version.
4. **Structured receipt schema validation** — validate extracted fields against expected ranges (e.g., amount > $0, date within trip window) before sending to LLM.
5. **Streamed verdicts** — use OpenAI streaming to show reasoning as it's generated.
6. **Feedback loop** — reviewer overrides feed back into evaluation data to continuously improve accuracy.
7. **Multi-tenant** — isolate ChromaDB collections and SQLite databases per company for SaaS deployment.

---

## File Structure

```
northwind-expense-review/
├── app.py                     # Streamlit UI
├── run_ingest.py              # One-shot ingestion script
├── requirements.txt
├── .env.example
├── .streamlit/config.toml
├── ingest/
│   ├── chunk_policies.py      # Hierarchical + semantic chunking
│   └── embed_store.py         # ChromaDB upsert
├── retrieval/
│   └── mmr_retriever.py       # MMR over ChromaDB
├── review/
│   ├── receipt_parser.py      # PDF / image / text extraction
│   └── verdict_engine.py      # GPT-4o verdict + policy Q&A
├── eval/
│   └── eval_harness.py        # Evaluation script
├── db/
│   └── persistence.py         # SQLite layer
└── data/
    ├── policies/              # Place policy PDFs here
    └── submissions/           # Place submission folders here
```

---

## Deployment (Streamlit Cloud)

1. Push repo to GitHub (include `chroma_db/` directory after running `run_ingest.py`)
2. Go to share.streamlit.io → New app → select repo → `app.py`
3. Add secret: `OPENAI_API_KEY = sk-...`
4. Deploy

> **Note:** Streamlit Cloud has a read-only filesystem for the app directory. SQLite writes to `/tmp` or a mounted volume. For production persistence, set `SQLITE_DB_PATH=/tmp/northwind.db` and add a note that it resets on dyno restart — or use a hosted Postgres (Supabase free tier).
