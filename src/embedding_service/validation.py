"""Checks on the texts going into the model and the vectors coming out."""

import numpy as np
from fastapi.exceptions import RequestValidationError

from embedding_service.registry import ModelSpec
from embedding_service.schemas import MAX_TOKENS, EmbedRequest

UNIT_LENGTH_TOLERANCE = 0.01


class InvalidVectors(Exception):
    """The model returned vectors that are not finite or not unit length."""


def count_tokens(model, prefix: str, texts: list[str]) -> list[int]:
    """Tokens per text as the model sees them: prefix and special tokens included."""
    token_ids = model.tokenizer([prefix + text for text in texts], verbose=False)["input_ids"]
    return [len(ids) for ids in token_ids]


def check_texts(
    body: EmbedRequest, spec: ModelSpec, token_counts: list[int], token_limit: int
) -> None:
    """Raise a 422 that lists every text the model can't embed as sent."""
    errors = []
    prefixes = [prefix for prefix in spec.prompts.values() if prefix]

    for i, (text, count) in enumerate(zip(body.texts, token_counts, strict=True)):
        location = ("body", "texts", i)
        if not text.strip():
            message = "Text is empty or only whitespace. Remove it, or send the text you meant."
            errors.append(_error(location, "empty_text", message))
        for prefix in prefixes:
            if text.startswith(prefix):
                message = f"Text starts with {prefix!r}. Send it without: the service adds it."
                errors.append(_error(location, "prefix_included", message))
        if count > token_limit and not body.truncate:
            message = (
                f"Text is {count} tokens with the prefix, and the model's limit is {token_limit}. "
                'Shorten it, or send "truncate": true to cut it to fit.'
            )
            errors.append(_error(location, "text_too_long", message))

    total = sum(min(count, token_limit) for count in token_counts)
    if total > MAX_TOKENS:
        message = (
            f"Texts are {total} tokens in total, and the limit is {MAX_TOKENS} per request. "
            "Split them across requests."
        )
        errors.append(_error(("body", "texts"), "too_many_tokens", message))

    if errors:
        raise RequestValidationError(errors)


def check_vectors(vectors: np.ndarray) -> None:
    """Raise InvalidVectors unless every vector is finite and unit length."""
    vectors = vectors.astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or not np.allclose(lengths, 1.0, atol=UNIT_LENGTH_TOLERANCE):
        raise InvalidVectors


def _error(location: tuple, error_type: str, message: str) -> dict:
    """Build a validation error in Pydantic's format."""
    return {"type": error_type, "loc": location, "msg": message}
