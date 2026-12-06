"""Application entry point: `uvicorn embedding_service.main:app`."""

from importlib.metadata import version

from fastapi import FastAPI


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    return FastAPI(
        title="embedding-service",
        version=version("embedding-service"),
        description="Text embeddings over HTTP. The design is recorded in `docs/decisions/`.",
    )


app = create_app()
