"""Loads the registry's models once, at startup. See docs/decisions/0002."""

import torch
from sentence_transformers import SentenceTransformer

from embedding_service.registry import MODELS, ModelSpec


def load_models() -> dict[str, SentenceTransformer]:
    """Load every model in the registry, keyed by the name callers use."""
    return {name: load_model(spec) for name, spec in MODELS.items()}


def load_model(spec: ModelSpec) -> SentenceTransformer:
    """Load one model on the GPU if there is one, otherwise the CPU, and warm it up."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 halves GPU memory and speeds up inference. CPUs stay fp32, where fp16 is usually slower.
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = SentenceTransformer(
        spec.hf_id,
        revision=spec.revision,
        device=device,
        prompts=spec.prompts,
        model_kwargs={"dtype": dtype},
    )
    # The first encode pays one-off GPU set-up costs. Pay them here, not on a caller's request.
    model.encode_query(["warm-up"])
    return model
