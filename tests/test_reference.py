"""Tests that each model's vectors match its reference vectors, computed on the CPU in fp32."""

import json
from pathlib import Path

import numpy as np
import pytest

from embedding_service.loading import load_model
from embedding_service.registry import MODELS

MIN_SIMILARITY = 0.999


def load_reference(name: str) -> list[dict]:
    """The reference texts, their input types and their vectors, for a registry model."""
    return json.loads((Path(__file__).parent / "reference_vectors" / f"{name}.json").read_text())


def cosine(a, b) -> float:
    """Cosine similarity of two vectors, ignoring their lengths."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.mark.parametrize("name", MODELS)
def test_every_model_has_unit_length_reference_vectors(name: str) -> None:
    """Each registry model has reference vectors for both input types."""
    reference = load_reference(name)

    assert {entry["input_type"] for entry in reference} == set(MODELS[name].prompts)
    for entry in reference:
        assert np.linalg.norm(entry["vector"]) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.model
@pytest.mark.parametrize("name", MODELS)
def test_served_model_matches_its_reference_vectors(name: str) -> None:
    """Loaded as the service loads it, the model's vectors point the same way as the reference."""
    model = load_model(MODELS[name])

    for entry in load_reference(name):
        encode = model.encode_query if entry["input_type"] == "query" else model.encode_document
        [vector] = encode([entry["text"]], show_progress_bar=False)
        assert cosine(vector, entry["vector"]) >= MIN_SIMILARITY, entry["text"]
