"""
AgriSarthi AI — Health Check Endpoint
"""
from fastapi import APIRouter, Request
from app.core.config import settings

router = APIRouter()


@router.get("")
async def health(request: Request):
    vs = getattr(request.app.state, "vector_store", None)
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "vector_store": settings.VECTOR_DB_TYPE,
        "llm_model": settings.GROQ_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
        "kb_ready": vs is not None,
    }
