"""Application entry point: `uvicorn embedding_service.main:app`."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI, Request

from embedding_service.loading import load_models
from embedding_service.registry import MODELS
from embedding_service.schemas import EmbedRequest, EmbedResponse, Usage


def create_app(load: Callable[[], dict] = load_models) -> FastAPI:
    """Build the FastAPI application. `load` returns the models to serve, keyed by name."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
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

    @app.post("/v1/embed")
    def embed(body: EmbedRequest, request: Request) -> EmbedResponse:
        """Embed texts. `input_type` selects the prefix the model was trained with."""
        model = request.app.state.models[body.model]
        encode = model.encode_query if body.input_type == "query" else model.encode_document
        vectors = encode(body.texts)

        prefix = MODELS[body.model].prompts[body.input_type]
        token_ids = model.tokenizer([prefix + text for text in body.texts])["input_ids"]

        return EmbedResponse(
            model=body.model,
            embeddings=vectors.tolist(),
            usage=Usage(total_tokens=sum(len(ids) for ids in token_ids)),
        )

    return app


app = create_app()
