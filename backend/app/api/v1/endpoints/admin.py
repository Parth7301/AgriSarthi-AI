"""
AgriSarthi AI — Admin Endpoints
Knowledge base ingestion, index management.
"""
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.core.logger import get_logger
from app.services.rag.ingestion_service import KnowledgeBaseIngestionService
from app.services.rag.vector_store import VectorStoreService

router = APIRouter()
logger = get_logger(__name__)


class IngestRequest(BaseModel):
    document_path: str
    language: str = "en"
    force_reindex: bool = False


class IngestDirRequest(BaseModel):
    directory: str
    language: str = "en"


@router.post("/ingest/file")
async def ingest_file(body: IngestRequest, request: Request):
    vs: VectorStoreService = request.app.state.vector_store
    svc = KnowledgeBaseIngestionService(vs)
    try:
        count = await svc.ingest_file(body.document_path, body.language)
        return {"status": "success", "chunks_ingested": count, "file": body.document_path}
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest/directory")
async def ingest_directory(body: IngestDirRequest, request: Request):
    vs: VectorStoreService = request.app.state.vector_store
    svc = KnowledgeBaseIngestionService(vs)
    try:
        results = await svc.ingest_directory(body.directory, body.language)
        total = sum(results.values())
        return {"status": "success", "total_chunks": total, "per_file": results}
    except Exception as e:
        logger.error(f"Directory ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/kb/stats")
async def kb_stats(request: Request):
    vs: VectorStoreService = request.app.state.vector_store
    taxonomy = vs.get_disease_taxonomy()
    return {
        "total_disease_labels": len(taxonomy),
        "sample_labels": list(taxonomy.keys())[:10],
    }
