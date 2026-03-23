"""
AgriSarthi AI — Knowledge Base Ingestion Service (Layer 4)
Parses PDF/JSON documents into ChunkSchema objects and ingests into vector DB.
All field extraction is dynamic — no hardcoded crop/disease/product values.
"""
from __future__ import annotations
import json
import os
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import ChunkSchema
from app.services.rag.vector_store import VectorStoreService

logger = get_logger(__name__)


class DocumentParser:
    """
    Parses source documents into structured chunk dicts.
    Supports: JSON (structured KB), PDF (via PyMuPDF + LLM extraction).
    """

    async def parse_json(self, filepath: str) -> List[Dict[str, Any]]:
        with open(filepath, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "chunks" in data:
            return data["chunks"]
        return [data]

    async def parse_pdf(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Extract structured chunks from PDF using PyMuPDF + LLM-assisted extraction.
        The LLM extracts fields dynamically — no hardcoded schema mapping.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF not installed — pip install pymupdf")
            return []

        doc = fitz.open(filepath)
        full_text = "\n".join(page.get_text() for page in doc)
        doc.close()

        # Split into sections and extract each as a chunk
        chunks = self._split_into_sections(full_text, filepath)
        return chunks

    def _split_into_sections(self, text: str, source: str) -> List[Dict[str, Any]]:
        """
        Naive section splitter — splits on double newlines.
        In production: use LLM-based structured extraction.
        """
        sections = [s.strip() for s in text.split("\n\n") if len(s.strip()) > 100]
        chunks = []
        for i, section in enumerate(sections):
            chunks.append({
                "chunk_id": f"{os.path.basename(source)}_{i:04d}",
                "source_document": os.path.basename(source),
                "raw_content": section,
                # Fields below should be filled by LLM extraction in production
                "crop": "",
                "crop_botanical_family": "",
                "growth_stage": "",
                "pest_or_disease": "",
                "disease_aliases": [],
                "symptom_keywords": [],
                "product_name": "",
                "active_ingredient": "",
                "dose_per_acre": "",
                "water_volume": "",
                "timing": "",
                "spray_day": None,
                "safety_interval_days": 0,
                "application_method": "",
                "yield_loss_if_untreated": "",
                "language": "en",
                "advisory_text_native": None,
            })
        return chunks


def _infer_problem_type(pest_or_disease: str, symptom_keywords: list) -> str:
    """
    Infer problem_type from disease name and symptoms when not explicitly provided.
    Used as fallback during ingestion of older KB files without problem_type field.
    """
    name = (pest_or_disease or "").lower()
    symptoms = " ".join(symptom_keywords or []).lower()
    combined = name + " " + symptoms

    insect_keywords = ["aphid", "borer", "mite", "thrips", "whitefly", "caterpillar",
                       "larva", "moth", "beetle", "bug", "fly", "pest", "insect",
                       "worm", "leafhopper", "jassid", "helicoverpa", "spodoptera"]
    fungal_keywords = ["blight", "rot", "mold", "mildew", "rust", "wilt", "fusarium",
                       "alternaria", "cercospora", "anthracnose", "scab", "damping",
                       "smut", "botrytis", "pythium", "phytophthora", "downy", "powdery"]
    bacterial_keywords = ["bacterial", "ralstonia", "xanthomonas", "pseudomonas",
                          "erwinia", "canker", "ooze", "slime"]
    viral_keywords = ["virus", "viral", "mosaic", "curl", "tungro", "streak",
                      "yellows", "dwarf", "necrosis"]
    nematode_keywords = ["nematode", "root knot", "cyst", "meloidogyne"]

    for kw in nematode_keywords:
        if kw in combined:
            return "nematode"
    for kw in viral_keywords:
        if kw in combined:
            return "viral"
    for kw in bacterial_keywords:
        if kw in combined:
            return "bacterial"
    for kw in insect_keywords:
        if kw in combined:
            return "insect"
    for kw in fungal_keywords:
        if kw in combined:
            return "fungal"
    return "fungal"  # safe default


class KnowledgeBaseIngestionService:
    """
    Layer 4 — KB Ingestion.
    Ingests documents into vector DB with full ChunkSchema validation.
    """

    def __init__(self, vector_store: VectorStoreService):
        self.vector_store = vector_store
        self.parser = DocumentParser()

    def _build_embedding_text(self, chunk: Dict[str, Any]) -> str:
        """
        Build the text used for embedding generation.
        This is the most important field for retrieval quality.
        Combines all searchable fields dynamically.
        """
        parts = [
            chunk.get("crop", ""),
            chunk.get("growth_stage", ""),
            chunk.get("pest_or_disease", ""),
            " ".join(chunk.get("disease_aliases", [])),
            " ".join(chunk.get("symptom_keywords", [])),
            chunk.get("product_name", ""),
            chunk.get("raw_content", "")[:256],
        ]
        return " ".join(p for p in parts if p).strip()

    async def ingest_file(self, filepath: str, language: str = "en") -> int:
        """Ingest a single file. Returns count of chunks ingested."""
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".json":
            raw_chunks = await self.parser.parse_json(filepath)
        elif ext == ".pdf":
            raw_chunks = await self.parser.parse_pdf(filepath)
        else:
            logger.warning(f"Unsupported file type: {ext}")
            return 0

        count = 0
        for raw in raw_chunks:
            try:
                embedding_text = self._build_embedding_text(raw)
                if not embedding_text.strip():
                    logger.warning(f"Skipping empty chunk: {raw.get('chunk_id')}")
                    continue

                chunk = ChunkSchema(
                    chunk_id=raw.get("chunk_id") or f"{os.path.basename(filepath)}_{uuid.uuid4().hex[:8]}",
                    source_document=raw.get("source_document", os.path.basename(filepath)),
                    ingestion_timestamp=datetime.now(timezone.utc).isoformat(),
                    crop=raw.get("crop", ""),
                    crop_botanical_family=raw.get("crop_botanical_family", ""),
                    growth_stage=raw.get("growth_stage", ""),
                    pest_or_disease=raw.get("pest_or_disease", ""),
                    problem_type=raw.get("problem_type", _infer_problem_type(raw.get("pest_or_disease",""), raw.get("symptom_keywords",[]))),
                    disease_aliases=raw.get("disease_aliases", []),
                    symptom_keywords=raw.get("symptom_keywords", []),
                    product_name=raw.get("product_name", ""),
                    active_ingredient=raw.get("active_ingredient", ""),
                    dose_per_acre=raw.get("dose_per_acre", ""),
                    water_volume=raw.get("water_volume", ""),
                    timing=raw.get("timing", ""),
                    spray_day=raw.get("spray_day"),
                    safety_interval_days=int(raw.get("safety_interval_days", 0)),
                    application_method=raw.get("application_method", ""),
                    yield_loss_if_untreated=raw.get("yield_loss_if_untreated", ""),
                    language=language,
                    advisory_text_native=raw.get("advisory_text_native"),
                    embedding_text=embedding_text,
                )
                await self.vector_store.ingest_chunk(chunk)
                count += 1
            except Exception as e:
                logger.error(
                    f"Failed to ingest chunk {raw.get('chunk_id')}: {type(e).__name__}: {e}",
                    exc_info=True,
                )

        logger.info(f"Ingested {count} chunks from {filepath}")
        return count

    async def ingest_directory(self, directory: str, language: str = "en") -> Dict[str, int]:
        """Ingest all supported files from a directory."""
        results = {}
        for filename in os.listdir(directory):
            if filename.endswith((".json", ".pdf")):
                filepath = os.path.join(directory, filename)
                count = await self.ingest_file(filepath, language)
                results[filename] = count
        return results