#!/usr/bin/env python3
"""
AgriSarthi AI — Knowledge Base Ingestion CLI

Usage (run from ANY directory):
    python scripts/ingest_kb.py --dir backend/data/knowledge_base --language en
    python scripts/ingest_kb.py --file backend/data/knowledge_base/sample_kb.json
"""
import asyncio
import argparse
import sys
import os

# ── Path setup ────────────────────────────────────────────────
# Works regardless of CWD — resolves backend/ relative to this script file
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

sys.path.insert(0, BACKEND_DIR)

# ── Load .env from backend/ before importing settings ─────────
from dotenv import load_dotenv
env_path = os.path.join(BACKEND_DIR, ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)
    print(f"✅ Loaded .env from {env_path}")
else:
    print(f"⚠️  No .env found at {env_path} — using defaults (fine for local ingestion)")

from app.core.config import settings
from app.services.rag.vector_store import VectorStoreService
from app.services.rag.ingestion_service import KnowledgeBaseIngestionService


async def main():
    parser = argparse.ArgumentParser(
        description="Ingest JSON/PDF documents into AgriSarthi knowledge base"
    )
    parser.add_argument("--dir", type=str, help="Directory of JSON/PDF files to ingest")
    parser.add_argument("--file", type=str, help="Single JSON/PDF file to ingest")
    parser.add_argument(
        "--language", type=str, default="en",
        choices=["en", "hi", "mr", "gu"],
        help="Language of source documents (default: en)"
    )
    args = parser.parse_args()

    if not args.dir and not args.file:
        parser.error("Provide --dir <directory> or --file <filepath>")

    # Resolve paths relative to CWD if not absolute
    if args.file and not os.path.isabs(args.file):
        args.file = os.path.join(os.getcwd(), args.file)
    if args.dir and not os.path.isabs(args.dir):
        args.dir = os.path.join(os.getcwd(), args.dir)

    print(f"\n🌾 AgriSarthi KB Ingestion")
    print(f"   Vector DB : {settings.VECTOR_DB_TYPE}")
    print(f"   Index path: {settings.FAISS_INDEX_PATH}")
    print(f"   Language  : {args.language}\n")

    vs = VectorStoreService()
    await vs.initialize()

    svc = KnowledgeBaseIngestionService(vs)

    if args.file:
        if not os.path.exists(args.file):
            print(f"❌ File not found: {args.file}")
            sys.exit(1)
        count = await svc.ingest_file(args.file, args.language)
        print(f"\n✅ Ingested {count} chunks from {os.path.basename(args.file)}")

    elif args.dir:
        if not os.path.exists(args.dir):
            print(f"❌ Directory not found: {args.dir}")
            sys.exit(1)
        results = await svc.ingest_directory(args.dir, args.language)
        total = sum(results.values())
        if not results:
            print("⚠️  No .json or .pdf files found in directory.")
        else:
            print("✅ Ingestion complete:")
            for fname, n in results.items():
                print(f"   {fname}: {n} chunks")
            print(f"   ─────────────────")
            print(f"   Total: {total} chunks")


if __name__ == "__main__":
    asyncio.run(main())