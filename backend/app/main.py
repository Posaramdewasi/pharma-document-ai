"""FastAPI application entrypoint for the Pharma Document Intelligence API."""

from fastapi import FastAPI

APP_TITLE = "Pharma Document Intelligence API"
APP_DESCRIPTION = "Cloud-based AI document intelligence platform"
APP_VERSION = "1.0.0"

app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
)


@app.get("/", summary="Root welcome endpoint")
def read_root() -> dict[str, str]:
    """Return a welcome message for the API root."""
    return {"message": f"Welcome to the {APP_TITLE}"}


@app.get("/health", summary="Health check endpoint")
def health_check() -> dict[str, str]:
    """Return service health status, name, and version."""
    return {
        "status": "healthy",
        "service": APP_TITLE,
        "version": APP_VERSION,
    }
