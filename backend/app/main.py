"""FastAPI application entrypoint for the Pharma Document Intelligence API."""

from fastapi import FastAPI

from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)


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
