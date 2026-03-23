"""
AgriSarthi AI — RAG Retrieval Service (Layer 2)
Dynamic retrieval with BM25 + vector hybrid search + BGE reranker.
Zero hardcoded crop/disease/product names.
"""
from __future__ import annotations
import asyncio
from typing import List, Optional, Dict, Any

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import (
    ImageAnalysisResult,
    KnowledgeChunk,
    RAGContext,
    RetrievalIntent,
)
from app.services.rag.vector_store import VectorStoreService
from app.services.rag.language_detector import LanguageDetector
from app.services.rag.bm25_retriever import BM25Retriever
from app.services.rag.chunk_scorer import ChunkScorer
from app.services.rag.reranker import Reranker

logger = get_logger(__name__)


class RAGRetrievalService:
    """
    Layer 2 — RAG Retrieval Engine.
    Four-step strategy: primary → secondary → fallback → crop-only broad.
    """

    def __init__(self, vector_store: VectorStoreService):
        self.vector_store = vector_store
        self.language_detector = LanguageDetector()
        self.bm25 = BM25Retriever()
        self.scorer = ChunkScorer()
        self.reranker = Reranker()

    async def initialize(self):
        await self.bm25.initialize()
        await self.reranker.initialize()

    async def retrieve(
        self,
        raw_query: str,
        image_result: ImageAnalysisResult,
        crop_hint: Optional[str],
        growth_stage_hint: Optional[str],
        language: Optional[str],
        query_symptom_hint: Optional[dict] = None,
    ) -> RAGContext:
        detected_lang = language or self.language_detector.detect(raw_query)
        crop_resolved = crop_hint or self._extract_crop_from_query(raw_query)
        symptoms = self._extract_symptoms(raw_query)
        stage_resolved = growth_stage_hint or self._extract_stage(raw_query)

        intent = RetrievalIntent(
            crop_resolved=crop_resolved or "unknown",
            disease_resolved=image_result.standardized_disease_name,
            growth_stage_resolved=stage_resolved,
            query_language=detected_lang,
            symptoms_extracted=symptoms,
        )

        strategy_used, scored_chunks = await self._run_retrieval_strategy(
            intent, image_result
        )

        if not scored_chunks:
            return RAGContext(
                retrieval_intent=intent,
                retrieval_strategy_used=strategy_used,
                top_chunks=[],
                retrieval_confidence=0.0,
                low_confidence_reason="No matching chunks found in knowledge base",
            )

        # Rerank
        reranked = await self.reranker.rerank(
            query=f"{intent.crop_resolved} {intent.disease_resolved} {' '.join(symptoms)}",
            chunks=scored_chunks,
        )

        top_chunks = reranked[: settings.RAG_TOP_K_CHUNKS]
        confidence = self._compute_confidence(top_chunks, strategy_used)

        return RAGContext(
            retrieval_intent=intent,
            retrieval_strategy_used=strategy_used,
            top_chunks=top_chunks,
            retrieval_confidence=confidence,
            low_confidence_reason=(
                "Fallback retrieval used — symptom-only match"
                if strategy_used == "fallback" else None
            ),
        )

    async def _run_retrieval_strategy(
        self,
        intent: RetrievalIntent,
        image_result: ImageAnalysisResult,
    ) -> tuple[str, List[KnowledgeChunk]]:
        """
        Execute retrieval in order. Returns scored KnowledgeChunk list directly.
        Thresholds are checked AFTER scoring so nothing gets lost.
        """

        # STEP 1 — Primary: crop + disease exact match
        if intent.crop_resolved != "unknown" and intent.disease_resolved:
            primary_query = f"{intent.crop_resolved} {intent.disease_resolved}"
            raw = await self._search_all(primary_query)
            if raw:
                scored = self.scorer.score_chunks(raw, intent, image_result)
                above = [c for c in scored if c.score >= settings.RAG_PRIMARY_SCORE_THRESHOLD]
                logger.info(f"RAG STEP1: {len(scored)} chunks, {len(above)} above threshold {settings.RAG_PRIMARY_SCORE_THRESHOLD}")
                if len(above) >= 3:
                    return "primary", above
                if above:  # even 1-2 above threshold — use them
                    return "primary", above

        # STEP 2 — Secondary: crop + stage + symptoms
        if intent.crop_resolved != "unknown":
            parts = [intent.crop_resolved]
            if intent.growth_stage_resolved:
                parts.append(intent.growth_stage_resolved)
            parts.extend(intent.symptoms_extracted[:3])
            secondary_query = " ".join(parts)
            raw = await self._search_all(secondary_query)
            if raw:
                scored = self.scorer.score_chunks(raw, intent, image_result)
                above = [c for c in scored if c.score >= settings.RAG_SECONDARY_SCORE_THRESHOLD]
                logger.info(f"RAG STEP2: {len(scored)} chunks, {len(above)} above threshold {settings.RAG_SECONDARY_SCORE_THRESHOLD}")
                if above:
                    return "secondary", above
                # Even if nothing above threshold, use top scored results
                if scored:
                    return "secondary", scored[:5]

        # STEP 3 — Fallback: symptom keywords
        if intent.symptoms_extracted:
            fallback_query = " ".join(intent.symptoms_extracted)
            raw = await self._search_all(fallback_query)
            if raw:
                scored = self.scorer.score_chunks(raw, intent, image_result)
                logger.info(f"RAG STEP3 fallback: {len(scored)} chunks")
                if scored:
                    return "fallback", scored[:5]

        # STEP 4 — Broad crop-only search with problem_type filter
        if intent.crop_resolved and intent.crop_resolved != "unknown":
            raw = await self._search_all(intent.crop_resolved)
            if raw:
                # If we have a symptom hint, prefer chunks matching that problem_type
                hint_type = (query_symptom_hint or {}).get("problem_type_hint")
                if hint_type:
                    type_filtered = [r for r in raw if r.get("problem_type") == hint_type]
                    if type_filtered:
                        raw = type_filtered
                        logger.info(f"RAG STEP4: filtered to {len(raw)} '{hint_type}' chunks by symptom hint")
                scored = self.scorer.score_chunks(raw, intent, image_result)
                logger.info(f"RAG STEP4 crop-only: {len(scored)} chunks for '{intent.crop_resolved}'")
                if scored:
                    return "fallback", scored[:5]

        return "fallback", []

    async def _search_all(self, query: str) -> List[Dict[str, Any]]:
        """Run vector + BM25 search and merge results."""
        vector_chunks = await self.vector_store.search(query, top_k=10)
        bm25_chunks = await self.bm25.search(query, top_k=10)
        return self._merge_results(vector_chunks, bm25_chunks)

    def _merge_results(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict],
    ) -> List[Dict]:
        seen = set()
        merged = []
        for item in vector_results + bm25_results:
            cid = item.get("chunk_id")
            if cid and cid not in seen:
                seen.add(cid)
                merged.append(item)
        return merged

    def _compute_confidence(
        self,
        chunks: List[KnowledgeChunk],
        strategy: str,
    ) -> float:
        if not chunks:
            return 0.0
        avg_score = sum(c.score for c in chunks) / len(chunks)
        base = avg_score / 10.0
        penalty = {"primary": 0.0, "secondary": 0.1, "fallback": 0.3}
        return round(max(0.0, min(1.0, base - penalty.get(strategy, 0.3))), 3)

    def _extract_crop_from_query(self, query: str) -> Optional[str]:
        query_lower = query.lower()
        kb_crops = getattr(self.vector_store, "_known_crops", set())
        for crop in kb_crops:
            if crop in query_lower:
                return crop
        return None

    def _extract_symptoms(self, query: str) -> List[str]:
        stop_words = {"mere", "meri", "mera", "ki", "ko", "hai", "the", "a", "an", "is", "my"}
        tokens = query.lower().replace("।", " ").split()
        return [t for t in tokens if len(t) > 3 and t not in stop_words][:5]

    def _extract_stage(self, query: str) -> Optional[str]:
        stage_keywords = {
            "seedling": ["seedling", "sprout", "germination", "अंकुर"],
            "vegetative": ["vegetative", "growth", "leaves", "पत्ती", "वनस्पति"],
            "flowering": ["flower", "bloom", "फूल", "blooming"],
            "fruiting": ["fruit", "pod", "boll", "फल", "बोंड"],
            "maturity": ["harvest", "maturity", "ready", "पकना", "कटाई"],
        }
        query_lower = query.lower()
        for stage, keywords in stage_keywords.items():
            if any(kw in query_lower for kw in keywords):
                return stage
        return None