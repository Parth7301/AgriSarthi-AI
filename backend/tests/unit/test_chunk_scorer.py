"""
Unit tests — ChunkScorer (dynamic scoring, no hardcoded values)
"""
import pytest
from app.services.rag.chunk_scorer import ChunkScorer
from app.schemas.schemas import RetrievalIntent, ImageAnalysisResult


def make_intent(crop="cotton", disease="aphid", stage="vegetative"):
    return RetrievalIntent(
        crop_resolved=crop,
        disease_resolved=disease,
        growth_stage_resolved=stage,
        query_language="english",
        symptoms_extracted=["yellowing", "curling"],
    )


def make_image_result(severity="MEDIUM", confidence=0.80, area=20):
    return ImageAnalysisResult(
        standardized_disease_name="aphid",
        cnn_label_raw="aphid",
        aggregated_confidence=confidence,
        low_confidence=False,
        affected_area_percent=area,
        area_measurement_method="confidence_proxy",
        severity=severity,
        usable_image_count=1,
        ready_for_rag=True,
    )


def make_raw_chunk(**kwargs):
    defaults = {
        "chunk_id": "test_001",
        "source_document": "test.json",
        "crop": "cotton",
        "crop_botanical_family": "malvaceae",
        "growth_stage": "vegetative",
        "pest_or_disease": "aphid",
        "disease_aliases": ["plant louse"],
        "product_name": "TestProduct",
        "active_ingredient": "imidacloprid",
        "dose_per_acre": "100ml",
        "water_volume": "200L",
        "timing": "morning",
        "safety_interval_days": 21,
        "spray_day": 20,
        "yield_loss_if_untreated": "20-30%",
        "symptom_keywords": ["yellowing", "curling"],
        "raw_content": "Cotton aphid control guide",
        "_vector_score": 0.85,
    }
    defaults.update(kwargs)
    return defaults


class TestChunkScorer:

    def setup_method(self):
        self.scorer = ChunkScorer()

    def test_perfect_match_scores_high(self):
        intent = make_intent()
        img = make_image_result()
        raw = make_raw_chunk()
        scored = self.scorer.score_chunks([raw], intent, img)
        assert len(scored) == 1
        assert scored[0].score >= 8.0

    def test_crop_mismatch_reduces_score(self):
        intent = make_intent(crop="wheat")
        img = make_image_result()
        raw = make_raw_chunk(crop="cotton")
        scored = self.scorer.score_chunks([raw], intent, img)
        assert scored[0].score < 6.0

    def test_exact_stage_match_adds_points(self):
        intent = make_intent(stage="flowering")
        img = make_image_result()
        raw_exact = make_raw_chunk(growth_stage="flowering")
        raw_adjacent = make_raw_chunk(growth_stage="vegetative")
        scored_exact = self.scorer.score_chunks([raw_exact], intent, img)[0].score
        scored_adj = self.scorer.score_chunks([raw_adjacent], intent, img)[0].score
        assert scored_exact > scored_adj

    def test_spray_day_bonus_applied(self):
        intent = make_intent()
        img = make_image_result()
        with_day = make_raw_chunk(spray_day=20)
        without_day = make_raw_chunk(spray_day=None)
        s_with = self.scorer.score_chunks([with_day], intent, img)[0].score
        s_without = self.scorer.score_chunks([without_day], intent, img)[0].score
        assert s_with > s_without

    def test_safety_interval_bonus_applied(self):
        intent = make_intent()
        img = make_image_result()
        with_si = make_raw_chunk(safety_interval_days=21)
        without_si = make_raw_chunk(safety_interval_days=0)
        s_with = self.scorer.score_chunks([with_si], intent, img)[0].score
        s_without = self.scorer.score_chunks([without_si], intent, img)[0].score
        assert s_with > s_without

    def test_score_capped_at_10(self):
        intent = make_intent()
        img = make_image_result()
        raw = make_raw_chunk(_vector_score=1.0)
        scored = self.scorer.score_chunks([raw], intent, img)
        assert scored[0].score <= 10.0

    def test_sorted_descending(self):
        intent = make_intent()
        img = make_image_result()
        chunks = [
            make_raw_chunk(chunk_id="a", crop="cotton", _vector_score=0.9),
            make_raw_chunk(chunk_id="b", crop="wheat", _vector_score=0.5),
            make_raw_chunk(chunk_id="c", crop="cotton", _vector_score=0.7),
        ]
        scored = self.scorer.score_chunks(chunks, intent, img)
        scores = [c.score for c in scored]
        assert scores == sorted(scores, reverse=True)

    def test_alias_match_gets_partial_score(self):
        intent = make_intent(disease="plant louse")
        img = make_image_result()
        raw = make_raw_chunk(pest_or_disease="aphid", disease_aliases=["plant louse"])
        scored = self.scorer.score_chunks([raw], intent, img)
        assert scored[0].score >= 1.0
