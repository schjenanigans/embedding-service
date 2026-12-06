"""Application entry point: `uvicorn embedding_service.main:app`."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI

from embedding_service.loading import load_models


def create_app(load: Callable[[], dict] = load_models) -> FastAPI:
    """Build the FastAPI application. Tests pass a fake `load` to skip the real model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # uvicorn opens the port only after this finishes, so no request arrives before
        # the models are loaded. See docs/decisions/0002.
        app.state.models = load()
        yield

    app = FastAPI(
        title="embedding-service",
        version=version("embedding-service"),
        description="Text embeddings over HTTP. The design is recorded in `docs/decisions/`.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        """Answers once the models are loaded. Use it for liveness, readiness and startup probes."""
        return {"status": "ok"}

    return app


app = create_app()
