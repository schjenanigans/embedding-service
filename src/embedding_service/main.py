"""Application entry point: `uvicorn embedding_service.main:app`."""

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool

from embedding_service.errors import add_error_handlers
from embedding_service.load_shedding import inference_slot, inference_slots
from embedding_service.loading import load_models
from embedding_service.registry import MODELS
from embedding_service.schemas import (
    EmbedRequest,
    EmbedResponse,
    Problem,
    Usage,
    ValidationProblem,
)
from embedding_service.validation import check_texts, check_vectors, count_tokens


def create_app(load: Callable[[], dict] = load_models) -> FastAPI:
    """Build the FastAPI application. `load` returns the models to serve, keyed by name."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        """Load the models before the server accepts requests."""
        app.state.models = load()
        app.state.inference_slots = inference_slots()
        yield

    app = FastAPI(
        title="embedding-service",
        version=version("embedding-service"),
        description="Text embeddings over HTTP.",
        lifespan=lifespan,
    )
    add_error_handlers(app)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Answers once the models are loaded. Use it for liveness, readiness and startup probes."""
        return {"status": "ok"}

    @app.post(
        "/v1/embed",
        responses={
            422: {"model": ValidationProblem},
            500: {"model": Problem},
            503: {"model": Problem},
        },
    )
    async def embed(body: EmbedRequest, request: Request) -> EmbedResponse:
        """Embed texts. `input_type` selects the prefix the model was trained with."""
        model = request.app.state.models[body.model]
        spec = MODELS[body.model]
        prefix = spec.prompts[body.input_type]
        token_counts = await run_in_threadpool(count_tokens, model, prefix, body.texts)
        check_texts(body, spec, token_counts, model.max_seq_length)

        encode = model.encode_query if body.input_type == "query" else model.encode_document
        async with inference_slot(request.app.state.inference_slots):
            vectors = await run_in_threadpool(encode, body.texts)
        check_vectors(vectors)

        return EmbedResponse(
            model=body.model,
            embeddings=vectors.tolist(),
            usage=Usage(total_tokens=sum(min(n, model.max_seq_length) for n in token_counts)),
        )

    return app


app = create_app()
