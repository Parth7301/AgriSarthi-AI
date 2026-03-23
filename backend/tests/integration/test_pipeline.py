"""
Integration tests — Full Diagnosis Pipeline (mocked LLM + CNN)
"""
import base64
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient, ASGITransport

from app.main import app
from app.schemas.schemas import DiagnoseRequest


def make_dummy_image_b64() -> str:
    """1x1 white PNG as base64."""
    import struct, zlib
    def png_chunk(name, data):
        c = zlib.crc32(name + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", c)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xFF\xFF\xFF")
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


DUMMY_IMAGE = make_dummy_image_b64()

MOCK_ADVISORY_JSON = json.dumps({
    "request_id": "test-req-001",
    "language_detected": "english",
    "crop": "cotton",
    "growth_stage": "vegetative",
    "disease_name": "Aphid infestation",
    "severity": "MEDIUM",
    "severity_reason": "20% leaf area affected based on image segmentation.",
    "identification_confidence": 0.82,
    "treatment": {
        "immediate_action": "Apply foliar spray immediately in the morning.",
        "products": [
            {
                "product_name": "Imidacloprid 17.8 SL",
                "active_ingredient": "Imidacloprid",
                "dose_per_acre": "100ml",
                "water_volume": "200L",
                "timing": "Early morning before 10am",
                "safety_waiting_period": "21 days before harvest",
                "application_method": "Foliar spray",
            }
        ],
        "spray_calendar": [{"day": 20, "product": "Imidacloprid 17.8 SL", "dose": "100ml", "purpose": "Aphid control"}],
        "spray_reminder": "Do not spray during rain or strong wind.",
    },
    "yield_impact": {
        "if_untreated": "15–25% loss expected",
        "if_treated": "Full recovery expected within 10–14 days",
    },
    "prevention": "Use resistant varieties. Monitor regularly at 7-day intervals.",
    "safety_warnings": ["Wear gloves and mask during application."],
    "missing_context": [],
    "advisory_text": "Your cotton crop has aphid infestation. Apply Imidacloprid 17.8 SL at 100ml/acre.",
})


@pytest.fixture
def mock_vector_store():
    vs = MagicMock()
    vs.get_disease_taxonomy.return_value = {"aphid": "Aphid infestation"}
    vs.search = AsyncMock(return_value=[
        {
            "chunk_id": "cotton_veg_aphid_001",
            "source_document": "cotton_ipm.json",
            "crop": "cotton",
            "crop_botanical_family": "malvaceae",
            "growth_stage": "vegetative",
            "pest_or_disease": "Aphid infestation",
            "disease_aliases": ["aphid", "plant louse"],
            "product_name": "Imidacloprid 17.8 SL",
            "active_ingredient": "Imidacloprid",
            "dose_per_acre": "100ml",
            "water_volume": "200L",
            "timing": "Early morning",
            "safety_interval_days": 21,
            "spray_day": 20,
            "yield_loss_if_untreated": "20-30%",
            "symptom_keywords": ["yellowing", "curling leaves", "honeydew"],
            "raw_content": "Cotton aphid control: apply Imidacloprid 17.8 SL at 100ml/acre",
            "_vector_score": 0.92,
        }
    ])
    return vs


@pytest.mark.asyncio
async def test_full_pipeline_success(mock_vector_store):
    app.state.vector_store = mock_vector_store

    with patch("app.services.ai.llm_service.LLMAdvisoryService._call_groq", new_callable=AsyncMock) as mock_llm, \
         patch("app.services.image.image_analysis_service.CNNModelWrapper.predict", new_callable=AsyncMock) as mock_cnn:

        from app.schemas.schemas import CNNPrediction
        mock_cnn.return_value = [CNNPrediction(label="aphid", confidence=0.85)]
        mock_llm.return_value = MOCK_ADVISORY_JSON

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/diagnose",
                json={
                    "images": [DUMMY_IMAGE],
                    "crop": "cotton",
                    "growth_stage": "vegetative",
                    "language": "english",
                    "query": "My cotton leaves are curling and yellow",
                },
            )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["pipeline_stage_reached"] == "llm_advisory"
    assert data["advisory"]["crop"] == "cotton"
    assert data["advisory"]["severity"] == "MEDIUM"
    assert len(data["advisory"]["treatment"]["products"]) >= 1


@pytest.mark.asyncio
async def test_low_confidence_early_exit(mock_vector_store):
    app.state.vector_store = mock_vector_store

    with patch("app.services.image.image_analysis_service.CNNModelWrapper.predict", new_callable=AsyncMock) as mock_cnn:
        from app.schemas.schemas import CNNPrediction
        mock_cnn.return_value = [CNNPrediction(label="aphid", confidence=0.40)]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/api/v1/diagnose",
                json={
                    "images": [DUMMY_IMAGE],
                    "crop": "cotton",
                    "query": "leaves are yellow",
                },
            )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "low_confidence"
    assert data["pipeline_stage_reached"] == "image_analysis"
    assert data["action_required"] is not None


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"
