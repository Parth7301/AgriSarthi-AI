"""
AgriSarthi AI — Diagnose Endpoint
Supports both:
  - multipart/form-data  (file upload — works in Swagger UI)
  - application/json     (base64 — works from frontend/API clients)
"""
import base64
import uuid
from typing import List, Optional, Annotated

from fastapi import APIRouter, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logger import get_logger
from app.schemas.schemas import DiagnoseRequest, DiagnoseResponse
from app.services.ai.pipeline import DiagnosisPipeline

router = APIRouter()
logger = get_logger(__name__)

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5MB


def get_pipeline(request: Request) -> DiagnosisPipeline:
    vs = request.app.state.vector_store
    return DiagnosisPipeline(vs)


# ── Multipart endpoint (Swagger file upload) ──────────────────
@router.post(
    "/upload",
    response_model=DiagnoseResponse,
    summary="Diagnose via file upload (Swagger-friendly)",
)
async def diagnose_upload(
    request: Request,
    images: Annotated[
        List[UploadFile],
        File(description="Upload 1–5 crop images (JPG, PNG, WEBP)"),
    ],
    query: Annotated[
        str,
        Form(description="Describe the problem e.g. 'leaves are curling and yellow'"),
    ],
    crop: Annotated[
        Optional[str],
        Form(description="Crop name e.g. cotton, wheat (optional — auto-detected)"),
    ] = None,
    growth_stage: Annotated[
        Optional[str],
        Form(description="seedling | vegetative | flowering | fruiting | maturity"),
    ] = None,
    language: Annotated[
        Optional[str],
        Form(description="hindi | marathi | english (optional — auto-detected)"),
    ] = None,
    location: Annotated[
        Optional[str],
        Form(description="e.g. Dhule, Maharashtra (optional)"),
    ] = None,
):
    # Validate count
    if len(images) == 0:
        raise HTTPException(status_code=422, detail="At least 1 image is required.")
    if len(images) > settings.MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=f"Maximum {settings.MAX_IMAGES_PER_REQUEST} images allowed.",
        )

    # Read + validate + convert to base64
    images_b64: List[str] = []
    for img in images:
        if img.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported image type: {img.content_type}. Use JPG, PNG, or WEBP.",
            )
        raw = await img.read()
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=422,
                detail=f"Image '{img.filename}' exceeds 5MB limit.",
            )
        images_b64.append(base64.b64encode(raw).decode("utf-8"))

    # Normalise language
    lang_map = {"hindi": "hindi", "marathi": "marathi", "english": "english",
                "हिंदी": "hindi", "मराठी": "marathi"}
    norm_language = lang_map.get((language or "").lower()) if language else None

    body = DiagnoseRequest(
        request_id=str(uuid.uuid4()),
        images=images_b64,
        crop=crop.strip().lower() if crop else None,
        growth_stage=growth_stage.strip().lower() if growth_stage else None,
        language=norm_language,
        location=location or None,
        query=query,
    )

    pipeline = get_pipeline(request)
    await pipeline.initialize()
    return await pipeline.run(request=body, debug=settings.DEBUG)


# ── JSON endpoint (frontend / API clients) ────────────────────
@router.post(
    "",
    response_model=DiagnoseResponse,
    summary="Diagnose via base64 JSON (frontend/API clients)",
)
async def diagnose_json(
    body: DiagnoseRequest,
    request: Request,
):
    pipeline = get_pipeline(request)
    await pipeline.initialize()
    return await pipeline.run(request=body, debug=settings.DEBUG)