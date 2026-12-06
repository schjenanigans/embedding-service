"""Tests for POST /v1/embed, against the fake model in conftest.py."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_service.main import create_app

REQUEST = {
    "model": "multilingual-e5-large",
    "input_type": "query",
    "texts": ["Hvad er hovedstaden i Danmark?"],
}


@pytest.mark.parametrize(
    ("input_type", "vector"), [("query", [1.0, 0.0]), ("document", [0.0, 1.0])]
)
def test_input_type_selects_how_texts_are_embedded(
    client: TestClient, input_type: str, vector: list[float]
) -> None:
    """Queries and documents go through their own encoder, one vector per text, in order."""
    response = client.post(
        "/v1/embed", json=REQUEST | {"input_type": input_type, "texts": ["a", "b"]}
    )

    assert response.status_code == 200
    assert response.json()["model"] == "multilingual-e5-large"
    assert response.json()["embeddings"] == [vector, vector]


def test_usage_counts_the_prefix_too(client: TestClient) -> None:
    """The fake model counts `query: Hvad er hovedstaden i Danmark?` as six tokens."""
    response = client.post("/v1/embed", json=REQUEST)

    assert response.json()["usage"] == {"total_tokens": 6}


def test_unknown_model_is_rejected_with_the_available_models(client: TestClient) -> None:
    """The 422 lists the models that exist."""
    response = client.post("/v1/embed", json=REQUEST | {"model": "text-embedding-3-small"})

    assert response.status_code == 422
    assert "multilingual-e5-large" in response.text


@pytest.mark.parametrize("field", ["model", "input_type"])
def test_model_and_input_type_are_required(client: TestClient, field: str) -> None:
    """A request without `model` or `input_type` gets a 422."""
    body = {key: value for key, value in REQUEST.items() if key != field}

    response = client.post("/v1/embed", json=body)

    assert response.status_code == 422


@pytest.mark.parametrize("vector", [[float("nan"), 0.0], [0.5, 0.0]], ids=["nan", "not-unit"])
def test_broken_vectors_are_a_500(model, vector: list[float]) -> None:
    """A vector that is not finite or not unit length is never returned."""
    model.encode_query = lambda texts, **kwargs: np.array([vector] * len(texts))
    app = create_app(load=lambda: {"multilingual-e5-large": model})

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/v1/embed", json=REQUEST)

    assert response.status_code == 500
    assert "embeddings" not in response.json()
