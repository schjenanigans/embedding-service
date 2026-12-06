"""Shared test setup. A fake model stands in for e5, so tests skip the 2.2 GB download."""

from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_service.main import create_app


class FakeModel:
    """Embeds queries as [1, 0] and documents as [0, 1], and counts one token per word."""

    def encode_query(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0]] * len(texts))

    def encode_document(self, texts: list[str]) -> np.ndarray:
        return np.array([[0.0, 1.0]] * len(texts))

    def tokenizer(self, texts: list[str]) -> dict:
        return {"input_ids": [text.split() for text in texts]}


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A client for the app, started with the fake model."""
    app = create_app(load=lambda: {"multilingual-e5-large": FakeModel()})
    with TestClient(app) as client:
        yield client
