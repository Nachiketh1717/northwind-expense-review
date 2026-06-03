#!/usr/bin/env python3
"""
run_ingest.py

Run once locally to chunk all policies and load them into ChromaDB.
  python run_ingest.py --policies-dir data/policies

The resulting chroma_db/ directory should be committed or uploaded
alongside the app so Streamlit Cloud has it available.
"""

import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from ingest.chunk_policies import chunk_all_policies
from ingest.embed_store import upsert_chunks, collection_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies-dir", default="data/policies")
    parser.add_argument("--chroma-dir",   default="./chroma_db")
    args = parser.parse_args()

    policies_dir = Path(args.policies_dir)
    if not policies_dir.exists():
        print(f"ERROR: {policies_dir} does not exist.")
        return

    chunks = chunk_all_policies(policies_dir)
    if not chunks:
        print("No chunks produced — check your PDF files.")
        return

    added = upsert_chunks(chunks, persist_dir=args.chroma_dir)
    stats = collection_stats(persist_dir=args.chroma_dir)
    print(f"\n✅ Ingestion complete. Collection has {stats['count']} total chunks.")
    print(f"   New chunks added this run: {added}")


if __name__ == "__main__":
    main()
