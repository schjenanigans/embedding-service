"""Loads the registry's models once, at startup."""

import logging
import time

import torch
from sentence_transformers import SentenceTransformer
from transformers.utils import logging as transformers_logging

from embedding_service.registry import MODELS, ModelSpec

logger = logging.getLogger(__name__)


def load_models() -> dict[str, SentenceTransformer]:
    """Load every model in the registry, keyed by the name callers use, without progress bars."""
    transformers_logging.disable_progress_bar()
    return {name: load_model(spec) for name, spec in MODELS.items()}


def load_model(spec: ModelSpec) -> SentenceTransformer:
    """Load one model on the GPU if there is one, otherwise the CPU, and warm it up."""
    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = SentenceTransformer(
        spec.hf_id,
        revision=spec.revision,
        device=device,
        prompts=spec.prompts,
        model_kwargs={"dtype": dtype},
    )
    model.encode_query(["warm-up"], show_progress_bar=False)
    fields = {
        "model": spec.hf_id,
        "revision": spec.revision,
        "device": device,
        "dtype": str(dtype).removeprefix("torch."),
        "load_seconds": round(time.perf_counter() - started, 1),
    }
    logger.info("model loaded", extra={"fields": fields})
    return model
