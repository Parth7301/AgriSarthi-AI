"""
Unit tests — ImageAnalysisService
"""
import pytest
from unittest.mock import AsyncMock, patch

from app.services.image.image_analysis_service import ImageAnalysisService
from app.schemas.schemas import CNNImageResult, CNNPrediction


@pytest.mark.asyncio
class TestImageAnalysisService:

    def setup_method(self):
        self.svc = ImageAnalysisService()

    def _make_image_result(self, label, confidence, quality=0.85, area_pct=None):
        return CNNImageResult(
            image_index=1,
            predictions=[CNNPrediction(label=label, confidence=confidence)],
            image_quality_score=quality,
            segmentation_mask_available=area_pct is not None,
            affected_area_percent_from_mask=area_pct,
        )

    def test_all_low_quality_images_rejected(self):
        results = [
            CNNImageResult(image_index=1, predictions=[], image_quality_score=0.1),
            CNNImageResult(image_index=2, predictions=[], image_quality_score=0.2),
        ]
        out = self.svc._process_results(results, {})
        assert out.ready_for_rag is False
        assert out.usable_image_count == 0
        assert out.quality_rejection_reason is not None

    def test_low_confidence_returns_not_ready(self):
        results = [self._make_image_result("aphid", 0.45)]
        out = self.svc._process_results(results, {})
        assert out.ready_for_rag is False
        assert out.low_confidence is True

    def test_high_confidence_returns_ready(self):
        kb = {"aphid": "Aphid infestation"}
        results = [self._make_image_result("aphid", 0.85)]
        out = self.svc._process_results(results, kb)
        assert out.ready_for_rag is True
        assert out.standardized_disease_name == "Aphid infestation"
        assert out.aggregated_confidence == pytest.approx(0.85, abs=0.01)

    def test_severity_derived_from_segmentation_mask(self):
        kb = {"blight": "Early blight"}
        results = [self._make_image_result("blight", 0.90, area_pct=55)]
        out = self.svc._process_results(results, kb)
        assert out.severity == "HIGH"
        assert out.area_measurement_method == "segmentation_mask"
        assert out.affected_area_percent == 55

    def test_severity_derived_from_confidence_proxy(self):
        kb = {"rust": "Wheat rust"}
        results = [self._make_image_result("rust", 0.92)]
        out = self.svc._process_results(results, kb)
        assert out.area_measurement_method == "confidence_proxy"
        assert out.severity == "CRITICAL"

    def test_multi_image_agreement_true(self):
        kb = {"mildew": "Powdery mildew"}
        results = [
            self._make_image_result("mildew", 0.88),
            self._make_image_result("mildew", 0.82),
            self._make_image_result("mildew", 0.79),
        ]
        out = self.svc._process_results(results, kb)
        assert out.multi_image_agreement is True
        assert out.usable_image_count == 3

    def test_multi_image_agreement_false(self):
        kb = {"mildew": "Powdery mildew", "rust": "Rust"}
        results = [
            self._make_image_result("mildew", 0.80),
            self._make_image_result("rust", 0.75),
            self._make_image_result("rust", 0.78),
        ]
        out = self.svc._process_results(results, kb)
        assert out.multi_image_agreement is False

    def test_unknown_label_flagged(self):
        results = [self._make_image_result("unknown_xyz", 0.80)]
        out = self.svc._process_results(results, {})
        assert "unverified" in out.standardized_disease_name.lower() or out.image_quality_note is not None

    @pytest.mark.parametrize("area,expected", [
        (5, "LOW"), (20, "MEDIUM"), (45, "HIGH"), (70, "CRITICAL")
    ])
    def test_area_to_severity_mapping(self, area, expected):
        assert self.svc._area_to_severity(area) == expected
