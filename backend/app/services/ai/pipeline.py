"""
AgriSarthi AI — Diagnosis Pipeline Orchestrator v2
Wires: Symptom Extraction → Image Analysis → RAG Retrieval → LLM Advisory
Symptom hints from farmer query now flow into every layer.
"""
from __future__ import annotations
import time
from typing import Optional

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import DiagnoseRequest, DiagnoseResponse, DebugInfo, ImageAnalysisResult
from app.services.image.image_analysis_service import ImageAnalysisService
from app.services.rag.rag_service import RAGRetrievalService
from app.services.rag.vector_store import VectorStoreService
from app.services.rag.language_detector import LanguageDetector
from app.services.ai.llm_service import LLMAdvisoryService

logger = get_logger(__name__)


class DiagnosisPipeline:
    """
    Orchestrates: Symptom Extraction → Layer 3 → Layer 2 → Layer 1.
    Symptom hints from farmer query improve every downstream layer.
    """

    def __init__(self, vector_store: VectorStoreService):
        self.image_service = ImageAnalysisService()
        self.rag_service = RAGRetrievalService(vector_store)
        self.llm_service = LLMAdvisoryService()
        self.language_detector = LanguageDetector()
        self.vector_store = vector_store

    async def initialize(self):
        await self.image_service.initialize()
        await self.rag_service.initialize()

    def _extract_query_symptom_hint(self, query: str) -> dict:
        """
        Extract a symptom hint from farmer query text.
        Used to supplement visual analysis when query has clear symptom descriptors.
        Fully dynamic — no hardcoded disease names.
        """
        q = query.lower()
        # Fungal signals in query
        fungal_words = ["rot", "blight", "mold", "mildew", "rust", "spot", "lesion",
                        "patch", "fungus", "brown", "black spot", "wet", "spreading"]
        # Insect signals in query
        insect_words = ["hole", "eaten", "borer", "worm", "caterpillar", "insect",
                        "pest", "larva", "frass", "bug", "cut", "bitten"]
        # Viral signals in query
        viral_words = ["curl", "yellow", "mosaic", "distort", "crinkle", "dwarf",
                       "streak", "virus"]
        # Bacterial signals in query
        bacterial_words = ["ooze", "slime", "smell", "soft rot", "bacterial", "wilt sudden"]

        fungal_score = sum(1 for w in fungal_words if w in q)
        insect_score = sum(1 for w in insect_words if w in q)
        viral_score = sum(1 for w in viral_words if w in q)
        bacterial_score = sum(1 for w in bacterial_words if w in q)

        scores = {
            "fungal": fungal_score,
            "insect": insect_score,
            "viral": viral_score,
            "bacterial": bacterial_score,
        }
        best_type = max(scores, key=scores.__getitem__)
        best_score = scores[best_type]

        if best_score == 0:
            return {"problem_type_hint": None, "confidence": 0.0}

        total = sum(scores.values()) or 1
        confidence = round(min(0.80, best_score / total), 3)

        return {
            "problem_type_hint": best_type,
            "confidence": confidence,
        }

    async def run(self, request: DiagnoseRequest, debug: bool = False) -> DiagnoseResponse:
        latency: dict = {}
        debug_info = DebugInfo() if debug else None

        # ─── STEP 0: Extract symptom hints from query ─────────────────────
        # This runs before image analysis and improves ALL downstream layers
        query_symptom_hint = self._extract_query_symptom_hint(request.query)
        logger.info(
            f"Symptom extraction: hint={query_symptom_hint.get('problem_type_hint')} "
            f"confidence={query_symptom_hint.get('confidence')} "
            f"symptoms={query_symptom_hint.get('raw_symptoms')}"
        )

        # ─── LAYER 3: IMAGE ANALYSIS ───────────────────────────────────────
        t0 = time.monotonic()
        try:
            kb_taxonomy = self.vector_store.get_disease_taxonomy()
            image_result: ImageAnalysisResult = await self.image_service.analyze(
                images_b64=request.images,
                crop_hint=request.crop,
                kb_taxonomy=kb_taxonomy,
                query_symptom_hint=query_symptom_hint,  # ← NEW: symptom-aware
            )
        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            return DiagnoseResponse(
                request_id=request.request_id,
                status="error",
                pipeline_stage_reached="image_analysis",
                action_required=f"Image processing error: {str(e)}",
            )
        latency["image_analysis_ms"] = round((time.monotonic() - t0) * 1000, 2)

        if debug_info:
            debug_info.image_analysis = {
                **image_result.model_dump(),
                "symptom_hint": query_symptom_hint,
            }

        if not image_result.ready_for_rag:
            return DiagnoseResponse(
                request_id=request.request_id,
                status="low_confidence",
                pipeline_stage_reached="image_analysis",
                action_required=image_result.recommended_action_if_not_ready,
                debug=debug_info,
            )

        # ─── LAYER 2: RAG RETRIEVAL ────────────────────────────────────────
        t1 = time.monotonic()
        detected_language = request.language or self.language_detector.detect(request.query)
        try:
            rag_context = await self.rag_service.retrieve(
                raw_query=request.query,
                image_result=image_result,
                crop_hint=request.crop,
                growth_stage_hint=request.growth_stage,
                language=detected_language,
                query_symptom_hint=query_symptom_hint,  # ← NEW: symptom-aware retrieval
            )
        except Exception as e:
            logger.error(f"RAG retrieval failed: {e}")
            return DiagnoseResponse(
                request_id=request.request_id,
                status="error",
                pipeline_stage_reached="rag_retrieval",
                action_required="Knowledge base retrieval failed. Please try again.",
            )
        latency["rag_retrieval_ms"] = round((time.monotonic() - t1) * 1000, 2)

        if debug_info:
            debug_info.rag_result = rag_context.model_dump(exclude={"top_chunks"})
            debug_info.retrieval_strategy_used = rag_context.retrieval_strategy_used
            debug_info.retrieval_confidence = rag_context.retrieval_confidence

        if not rag_context.top_chunks:
            return DiagnoseResponse(
                request_id=request.request_id,
                status="no_kb_match",
                pipeline_stage_reached="rag_retrieval",
                action_required=(
                    "This crop/disease combination is not yet in the AgriSarthi knowledge base. "
                    "Please contact your local KVK or agriculture officer."
                ),
                debug=debug_info,
            )

        # ─── LAYER 1: LLM ADVISORY ────────────────────────────────────────
        t2 = time.monotonic()
        try:
            advisory = await self.llm_service.generate_advisory(
                request=request,
                rag_context=rag_context,
                image_result=image_result,
                detected_language=detected_language,
                query_symptom_hint=query_symptom_hint,  # ← NEW: passed to LLM context
            )
        except Exception as e:
            logger.error(f"LLM advisory failed: {e}")
            return DiagnoseResponse(
                request_id=request.request_id,
                status="error",
                pipeline_stage_reached="llm_advisory",
                action_required="Advisory generation failed. Please try again.",
            )
        latency["llm_advisory_ms"] = round((time.monotonic() - t2) * 1000, 2)
        latency["total_ms"] = round((time.monotonic() - t0) * 1000, 2)

        if debug_info:
            debug_info.latency_ms = latency

        return DiagnoseResponse(
            request_id=request.request_id,
            status="success",
            pipeline_stage_reached="llm_advisory",
            advisory=advisory,
            debug=debug_info if debug else None,
        )