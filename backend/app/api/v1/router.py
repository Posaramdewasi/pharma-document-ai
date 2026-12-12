"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import admin, auth, documents, rag

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(auth.router)
api_v1_router.include_router(admin.router)
api_v1_router.include_router(documents.router)
api_v1_router.include_router(rag.router)
