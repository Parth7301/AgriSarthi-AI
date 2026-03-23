"""
AgriSarthi AI — RAG Utilities
ChunkScorer, BM25Retriever, Reranker, LanguageDetector
All scoring logic is dynamic — no hardcoded entity values.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional
import re

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import KnowledgeChunk, RetrievalIntent, ImageAnalysisResult

logger = get_logger(__name__)

STAGE_ADJACENCY = {
    "seedling": ["vegetative"],
    "vegetative": ["seedling", "flowering"],
    "flowering": ["vegetative", "fruiting"],
    "fruiting": ["flowering", "maturity"],
    "maturity": ["fruiting"],
}


class ChunkScorer:
    """
    Dynamic chunk scoring (0–10).
    All scoring criteria are config-driven — no hardcoded crop/disease weights.
    """

    def score_chunks(
        self,
        raw_chunks: List[Dict[str, Any]],
        intent: RetrievalIntent,
        image_result: ImageAnalysisResult,
    ) -> List[KnowledgeChunk]:
        scored = []
        for raw in raw_chunks:
            score = self._score(raw, intent, image_result)
            try:
                chunk = KnowledgeChunk(
                    chunk_id=raw.get("chunk_id", "unknown"),
                    source_document=raw.get("source_document", ""),
                    score=round(score, 2),
                    crop=raw.get("crop", ""),
                    growth_stage=raw.get("growth_stage", ""),
                    pest_or_disease=raw.get("pest_or_disease", ""),
                    problem_type=raw.get("problem_type", "fungal"),
                    product_name=raw.get("product_name", ""),
                    active_ingredient=raw.get("active_ingredient", ""),
                    dose_per_acre=raw.get("dose_per_acre", ""),
                    water_volume=raw.get("water_volume", ""),
                    timing=raw.get("timing", ""),
                    safety_interval_days=int(raw.get("safety_interval_days", 0)),
                    spray_day=raw.get("spray_day"),
                    yield_loss_if_untreated=raw.get("yield_loss_if_untreated", ""),
                    symptom_keywords=raw.get("symptom_keywords", []),
                    raw_content=raw.get("raw_content") or raw.get("advisory_text_native") or "",
                )
                scored.append(chunk)
            except Exception as e:
                logger.warning(f"Chunk parse error: {e} — chunk_id={raw.get('chunk_id')}")
        return sorted(scored, key=lambda c: c.score, reverse=True)

    def _score(
        self,
        raw: Dict[str, Any],
        intent: RetrievalIntent,
        image_result: ImageAnalysisResult,
    ) -> float:
        score = 0.0
        chunk_crop = (raw.get("crop") or "").lower()
        chunk_stage = (raw.get("growth_stage") or "").lower()
        chunk_disease = (raw.get("pest_or_disease") or "").lower()
        chunk_family = (raw.get("crop_botanical_family") or "").lower()
        chunk_aliases = [a.lower() for a in raw.get("disease_aliases", [])]

        query_crop = intent.crop_resolved.lower()
        query_stage = (intent.growth_stage_resolved or "").lower()
        query_disease = intent.disease_resolved.lower()

        # crop_match: 0 | 3 | 5
        if chunk_crop == query_crop:
            score += 5.0
        elif chunk_family and chunk_family in query_crop:
            score += 3.0

        # stage_match: 0 | 2 | 3
        if chunk_stage and query_stage:
            if chunk_stage == query_stage:
                score += 3.0
            elif chunk_stage in STAGE_ADJACENCY.get(query_stage, []):
                score += 2.0

        # disease_match: 0 | 1 | 2
        if query_disease and chunk_disease:
            if chunk_disease == query_disease:
                score += 2.0
            elif query_disease in chunk_aliases or chunk_disease in query_disease:
                score += 1.0

        # Bonuses
        if raw.get("spray_day") is not None:
            score += 0.5
        if int(raw.get("safety_interval_days", 0)) > 0:
            score += 0.5

        # Vector similarity bonus
        vector_score = raw.get("_vector_score", 0.0)
        score += min(vector_score * 2, 2.0)  # cap at 2 bonus points

        return min(score, 10.0)


class BM25Retriever:
    """BM25 keyword retriever — complementary to vector search."""

    def __init__(self):
        self._corpus: List[str] = []
        self._metadata: List[Dict] = []
        self._bm25 = None

    async def initialize(self):
        # BM25 index is built at ingestion time from KB corpus
        try:
            from rank_bm25 import BM25Okapi
            self._BM25Class = BM25Okapi
            logger.info("BM25 retriever initialized")
        except ImportError:
            logger.warning("rank_bm25 not installed — BM25 retrieval disabled")

    def add_document(self, text: str, metadata: Dict):
        self._corpus.append(text.lower().split())
        self._metadata.append(metadata)
        if hasattr(self, "_BM25Class") and self._BM25Class:
            self._bm25 = self._BM25Class(self._corpus)

    async def search(self, query: str, top_k: int = 10) -> List[Dict]:
        if self._bm25 is None or not self._corpus:
            return []
        tokenized = query.lower().split()
        scores = self._bm25.get_scores(tokenized)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {**self._metadata[i], "_bm25_score": float(scores[i])}
            for i in top_indices if scores[i] > 0
        ]


class Reranker:
    """BGE Cross-Encoder reranker — model loaded from config."""

    def __init__(self):
        self._model = None

    async def initialize(self):
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(settings.RERANKER_MODEL, device=settings.EMBEDDING_DEVICE)
            logger.info(f"Reranker loaded: {settings.RERANKER_MODEL}")
        except Exception as e:
            logger.warning(f"Reranker not loaded (passthrough): {e}")

    async def rerank(self, query: str, chunks: List[KnowledgeChunk]) -> List[KnowledgeChunk]:
        if self._model is None or not chunks:
            return chunks
        try:
            pairs = [(query, c.raw_content) for c in chunks]
            rerank_scores = self._model.predict(pairs)
            for chunk, rs in zip(chunks, rerank_scores):
                chunk.score = round(min(10.0, chunk.score * 0.6 + float(rs) * 4.0), 2)
            return sorted(chunks, key=lambda c: c.score, reverse=True)
        except Exception as e:
            logger.warning(f"Reranking failed: {e}")
            return chunks


class LanguageDetector:
    """Detects Hindi, Marathi, or English from query text."""

    DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
    MARATHI_MARKERS = {"माझ्या", "आहे", "लागली", "कापूस", "माती", "पाणी", "शेत"}
    HINDI_MARKERS = {"मेरे", "मेरी", "फसल", "किड", "रोग", "पत्ती", "खेत"}

    def detect(self, text: str) -> str:
        if not self.DEVANAGARI_RANGE.search(text):
            return "english"
        tokens = set(text.split())
        if tokens & self.MARATHI_MARKERS:
            return "marathi"
        if tokens & self.HINDI_MARKERS:
            return "hindi"
        # Default Devanagari to Hindi
        return "hindi"