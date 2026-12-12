"""FastAPI application entrypoint for the Pharma Document Intelligence API."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_v1_router
from app.core.config import settings
from app.core.exceptions import AppError

app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

if settings.CORS_ORIGINS:
    allow_creds = "*" not in settings.CORS_ORIGINS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=allow_creds,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.exception_handler(AppError)
def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
    """Convert domain exceptions into structured HTTP JSON responses."""
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


app.include_router(api_v1_router)


@app.get("/", summary="Root welcome endpoint")
def read_root() -> dict[str, str]:
    """Return a welcome message for the API root."""
    return {"message": f"Welcome to the {settings.APP_NAME}"}


@app.get("/health", summary="Health check endpoint")
def health_check() -> dict[str, str]:
    """Return service health status, name, and version."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }
