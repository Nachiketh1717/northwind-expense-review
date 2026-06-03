"""
ingest/chunk_policies.py

Hierarchical + semantic chunking for Northwind policy PDFs.

Strategy:
  1. Document-level metadata extracted first (doc_id, title, version, owner)
  2. Sections detected by header patterns → section-level chunks
  3. Long sections split further by semantic paragraph boundaries
  4. Each chunk carries full provenance: doc_id, section, page range
"""

import re
import os
from pathlib import Path
from typing import Any
import pdfplumber


# ── tuneable knobs ────────────────────────────────────────────────────────────
SECTION_HEADER_RE = re.compile(
    r"^(\d+(?:\.\d+)*)\.\s+(.+)$", re.MULTILINE
)
MAX_CHUNK_TOKENS = 400   # ~300 words; keeps chunks inside embedding context
OVERLAP_TOKENS   = 60    # sentence overlap between adjacent paragraph chunks
APPROX_CHARS_PER_TOKEN = 4


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // APPROX_CHARS_PER_TOKEN)


# ── metadata extraction ───────────────────────────────────────────────────────
_META_PATTERNS = {
    "doc_id":  re.compile(r"Document[:\s]+([A-Z]+-\d+)", re.IGNORECASE),
    "version": re.compile(r"Version[:\s]+([\d.]+)", re.IGNORECASE),
    "owner":   re.compile(r"Owner[:\s]+(.+)", re.IGNORECASE),
    "effective": re.compile(r"Effective Date[:\s]+(.+)", re.IGNORECASE),
}

def _extract_doc_metadata(first_page_text: str, filename: str) -> dict[str, str]:
    meta: dict[str, str] = {"filename": filename}
    for key, pat in _META_PATTERNS.items():
        m = pat.search(first_page_text)
        meta[key] = m.group(1).strip() if m else ""
    # derive a short title from first non-empty line
    for line in first_page_text.splitlines():
        line = line.strip()
        if line and not any(line.startswith(k) for k in ("Document", "Version", "Owner", "Effective")):
            meta["title"] = line[:120]
            break
    meta.setdefault("title", filename)
    return meta


# ── section splitting ─────────────────────────────────────────────────────────
def _split_into_sections(full_text: str) -> list[dict[str, Any]]:
    """
    Returns list of {section_num, section_title, text} dicts.
    Falls back to treating the whole doc as one section if no headers found.
    """
    matches = list(SECTION_HEADER_RE.finditer(full_text))
    if not matches:
        return [{"section_num": "0", "section_title": "Document", "text": full_text}]

    sections = []
    for i, m in enumerate(matches):
        start = m.start()
        end   = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        sections.append({
            "section_num":   m.group(1),
            "section_title": m.group(2).strip(),
            "text":          full_text[start:end].strip(),
        })
    return sections


# ── paragraph splitting ───────────────────────────────────────────────────────
def _split_paragraphs_with_overlap(text: str) -> list[str]:
    """
    Split text into ≤MAX_CHUNK_TOKENS chunks at paragraph boundaries,
    with OVERLAP_TOKENS of leading context from the previous chunk.
    """
    # Split on double-newline or bullet markers
    raw_paras = re.split(r"\n{2,}|(?<=\n)(?=•|\*|–|-\s)", text)
    raw_paras = [p.strip() for p in raw_paras if p.strip()]

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0
    overlap_buffer = ""

    for para in raw_paras:
        pt = _rough_tokens(para)
        if current_tokens + pt > MAX_CHUNK_TOKENS and current_parts:
            chunk_text = (overlap_buffer + " " + " ".join(current_parts)).strip()
            chunks.append(chunk_text)
            # build overlap: last ~OVERLAP_TOKENS chars of current chunk
            tail = " ".join(current_parts)
            overlap_buffer = tail[-(OVERLAP_TOKENS * APPROX_CHARS_PER_TOKEN):]
            current_parts = [para]
            current_tokens = pt
        else:
            current_parts.append(para)
            current_tokens += pt

    if current_parts:
        chunk_text = (overlap_buffer + " " + " ".join(current_parts)).strip()
        chunks.append(chunk_text)

    return chunks if chunks else [text]


# ── public API ────────────────────────────────────────────────────────────────
def chunk_policy_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """
    Main entry point.  Returns a flat list of chunk dicts, each with:
      id, text, doc_id, title, filename, version, owner, effective,
      section_num, section_title, page_hint, chunk_index
    """
    pdf_path = Path(pdf_path)
    chunks: list[dict[str, Any]] = []

    with pdfplumber.open(pdf_path) as pdf:
        pages_text: list[str] = []
        for page in pdf.pages:
            t = page.extract_text() or ""
            pages_text.append(t)

    full_text = "\n\n".join(pages_text)
    doc_meta  = _extract_doc_metadata(pages_text[0] if pages_text else "", pdf_path.name)

    sections = _split_into_sections(full_text)

    chunk_index = 0
    for sec in sections:
        para_chunks = _split_paragraphs_with_overlap(sec["text"])
        for para_text in para_chunks:
            if len(para_text.strip()) < 40:          # skip tiny fragments
                continue
            chunk_id = f"{doc_meta['doc_id'] or pdf_path.stem}_s{sec['section_num']}_c{chunk_index}"
            chunks.append({
                "id":            chunk_id,
                "text":          para_text,
                "doc_id":        doc_meta.get("doc_id", ""),
                "title":         doc_meta.get("title", ""),
                "filename":      doc_meta.get("filename", ""),
                "version":       doc_meta.get("version", ""),
                "owner":         doc_meta.get("owner", ""),
                "effective":     doc_meta.get("effective", ""),
                "section_num":   sec["section_num"],
                "section_title": sec["section_title"],
                "page_hint":     "",   # optional: wire up if needed
                "chunk_index":   chunk_index,
            })
            chunk_index += 1

    return chunks


def chunk_all_policies(policies_dir: str | Path) -> list[dict[str, Any]]:
    """Chunk every PDF in a directory."""
    policies_dir = Path(policies_dir)
    all_chunks: list[dict[str, Any]] = []
    pdf_files = sorted(policies_dir.glob("*.pdf"))
    print(f"[chunker] Found {len(pdf_files)} policy PDFs in {policies_dir}")
    for pdf in pdf_files:
        try:
            c = chunk_policy_pdf(pdf)
            all_chunks.extend(c)
            print(f"  ✓ {pdf.name} → {len(c)} chunks")
        except Exception as e:
            print(f"  ✗ {pdf.name} → ERROR: {e}")
    print(f"[chunker] Total chunks: {len(all_chunks)}")
    return all_chunks
