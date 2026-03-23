"""
AgriSarthi AI — Pydantic Schemas
All schemas are fully dynamic — no hardcoded crop/disease/product values.
"""
from __future__ import annotations
from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field, field_validator
import base64
import uuid


# ─────────────────────────────────────────────
# REQUEST SCHEMAS
# ─────────────────────────────────────────────

class DiagnoseRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    images: List[str] = Field(..., min_length=1, max_length=5, description="Base64 encoded images")
    crop: Optional[str] = Field(None, description="Crop type from UI dropdown — None = auto-detect")
    growth_stage: Optional[str] = Field(None, description="Growth stage — None = auto-detect")
    language: Optional[Literal["hindi", "marathi", "english"]] = Field(
        None, description="Language preference — None = auto-detect from query"
    )
    location: Optional[str] = Field(None, description="City, State — for weather integration")
    query: str = Field(..., min_length=1, description="Farmer's free text query")

    @field_validator("images")
    @classmethod
    def validate_images(cls, v):
        for img in v:
            try:
                data = img.split(",")[-1]  # strip data:image/jpeg;base64, prefix if present
                base64.b64decode(data, validate=True)
            except Exception:
                raise ValueError("Invalid base64 image data")
        return v

    @field_validator("crop", "growth_stage", mode="before")
    @classmethod
    def normalize_string(cls, v):
        if v is not None:
            return v.strip().lower()
        return v


class IngestDocumentRequest(BaseModel):
    document_path: str
    language: Literal["en", "hi", "mr", "gu"] = "en"
    force_reindex: bool = False


# ─────────────────────────────────────────────
# CNN / IMAGE ANALYSIS SCHEMAS
# ─────────────────────────────────────────────

class CNNPrediction(BaseModel):
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class CNNImageResult(BaseModel):
    image_index: int
    predictions: List[CNNPrediction]
    segmentation_mask_available: bool = False
    affected_area_percent_from_mask: Optional[int] = Field(None, ge=0, le=100)
    image_quality_score: float = Field(..., ge=0.0, le=1.0)


class ImageAnalysisResult(BaseModel):
    standardized_disease_name: str
    cnn_label_raw: str
    aggregated_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("aggregated_confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v):
        """Clamp to [0.0, 1.0] — prevents overflow from scoring math."""
        try:
            return float(min(1.0, max(0.0, float(v))))
        except (TypeError, ValueError):
            return 0.0
    low_confidence: bool
    affected_area_percent: int = Field(..., ge=0, le=100)
    area_measurement_method: Literal["segmentation_mask", "confidence_proxy"]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    multi_image_agreement: Optional[bool] = None
    usable_image_count: int
    image_quality_note: Optional[str] = None
    quality_rejection_reason: Optional[str] = None
    ready_for_rag: bool
    recommended_action_if_not_ready: Optional[str] = None


# ─────────────────────────────────────────────
# RAG RETRIEVAL SCHEMAS
# ─────────────────────────────────────────────

class RetrievalIntent(BaseModel):
    crop_resolved: str
    disease_resolved: str
    growth_stage_resolved: Optional[str] = None
    query_language: str
    symptoms_extracted: List[str] = []


class KnowledgeChunk(BaseModel):
    chunk_id: str
    source_document: str
    score: float = Field(..., ge=0.0, le=10.0)
    crop: str
    growth_stage: str
    pest_or_disease: str
    problem_type: str = "fungal"  # insect | fungal | bacterial | viral | nematode
    product_name: str
    active_ingredient: str
    dose_per_acre: str
    water_volume: str
    timing: str
    safety_interval_days: int
    spray_day: Optional[int] = None
    yield_loss_if_untreated: str
    symptom_keywords: List[str] = []
    raw_content: str


class RAGContext(BaseModel):
    retrieval_intent: RetrievalIntent
    retrieval_strategy_used: Literal["primary", "secondary", "fallback"]
    top_chunks: List[KnowledgeChunk]
    retrieval_confidence: float = Field(..., ge=0.0, le=1.0)
    low_confidence_reason: Optional[str] = None

    def to_llm_context(self) -> dict:
        """Flatten top chunks into LLM-injectable rag_context dict."""
        if not self.top_chunks:
            return {}
        best = self.top_chunks[0]
        products = [
            {
                "product_name": c.product_name,
                "active_ingredient": c.active_ingredient,
                "problem_type": c.problem_type,
                "dose_per_acre": c.dose_per_acre,
                "water_volume": c.water_volume,
                "timing": c.timing,
                "safety_waiting_period_days": c.safety_interval_days,
                "application_method": getattr(c, "application_method", "foliar spray"),
            }
            for c in self.top_chunks if c.product_name
        ]
        spray_calendar = [
            {"day": c.spray_day, "product": c.product_name, "dose": c.dose_per_acre, "purpose": c.pest_or_disease}
            for c in self.top_chunks if c.spray_day is not None
        ]
        return {
            "crop": best.crop,
            "growth_stage": best.growth_stage,
            "detected_pest_or_disease": best.pest_or_disease,
            "problem_type": best.problem_type,
            "recommended_products": products,
            "spray_calendar": spray_calendar,
            "yield_loss_if_untreated": best.yield_loss_if_untreated,
            "retrieval_confidence": self.retrieval_confidence,
            "source_chunks": [c.chunk_id for c in self.top_chunks],
        }


# ─────────────────────────────────────────────
# ADVISORY / LLM OUTPUT SCHEMAS
# ─────────────────────────────────────────────

class ProductRecommendation(BaseModel):
    product_name: str
    active_ingredient: str
    problem_type_match: Optional[str] = None
    dose_per_acre: str
    water_volume: str
    timing: str
    safety_waiting_period: str = "Not specified — check product label"
    application_method: str

    @field_validator("safety_waiting_period", mode="before")
    @classmethod
    def coerce_safety_period(cls, v):
        """Accept int (21) or str ('21 days') — always store as string."""
        if v is None:
            return "Not specified — check product label"
        if isinstance(v, (int, float)):
            return f"{int(v)} days"
        return str(v)


class SprayCalendarEntry(BaseModel):
    day: int
    product: str
    dose: str
    purpose: str


class TreatmentPlan(BaseModel):
    immediate_action: str
    products: List[ProductRecommendation]
    spray_calendar: List[SprayCalendarEntry]
    spray_reminder: str


class YieldImpact(BaseModel):
    if_untreated: str
    if_treated: str


class AdvisoryResponse(BaseModel):
    request_id: str
    language_detected: str
    crop: str
    growth_stage: str
    disease_name: str
    problem_type: Optional[str] = None  # insect | fungal | bacterial | viral | nematode
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    severity_reason: str
    identification_confidence: float
    symptom_validation: Optional[str] = None  # confirmed | mismatch | uncertain
    treatment: TreatmentPlan
    yield_impact: YieldImpact
    prevention: Optional[str] = None
    safety_warnings: List[str] = []
    missing_context: List[str] = []
    advisory_text: str
    kvk_referral: Optional[str] = None


# ─────────────────────────────────────────────
# FULL API RESPONSE SCHEMA
# ─────────────────────────────────────────────

class DebugInfo(BaseModel):
    image_analysis: Optional[Dict[str, Any]] = None
    rag_result: Optional[Dict[str, Any]] = None
    retrieval_strategy_used: Optional[str] = None
    retrieval_confidence: Optional[float] = None
    latency_ms: Dict[str, float] = {}


class DiagnoseResponse(BaseModel):
    request_id: str
    status: Literal["success", "low_confidence", "no_kb_match", "error"]
    pipeline_stage_reached: Literal["image_analysis", "rag_retrieval", "llm_advisory"]
    advisory: Optional[AdvisoryResponse] = None
    action_required: Optional[str] = None
    debug: Optional[DebugInfo] = None


# ─────────────────────────────────────────────
# KNOWLEDGE BASE CHUNK SCHEMA
# ─────────────────────────────────────────────

class ChunkSchema(BaseModel):
    chunk_id: str
    source_document: str
    ingestion_timestamp: str
    crop: str
    crop_botanical_family: str
    growth_stage: str
    pest_or_disease: str
    problem_type: str = "fungal"  # insect | fungal | bacterial | viral | nematode
    disease_aliases: List[str] = []
    symptom_keywords: List[str] = []
    product_name: str
    active_ingredient: str
    dose_per_acre: str
    water_volume: str
    timing: str
    spray_day: Optional[int] = None
    safety_interval_days: int
    application_method: str
    yield_loss_if_untreated: str
    language: Literal["en", "hi", "mr", "gu"] = "en"
    advisory_text_native: Optional[str] = None
    embedding_text: str
    embedding_vector: Optional[List[float]] = None