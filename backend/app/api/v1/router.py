"""
AgriSarthi AI — API Router
"""
from fastapi import APIRouter
from app.api.v1.endpoints import diagnose, admin, health

api_router = APIRouter()
api_router.include_router(diagnose.router, prefix="/diagnose", tags=["diagnosis"])
api_router.include_router(admin.router, prefix="/admin", tags=["admin"])
api_router.include_router(health.router, prefix="/health", tags=["health"])
