"""Shared test setup: a fake model in place of e5, and a client for the app."""

from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from embedding_service.main import create_app


class FakeModel:
    """Embeds queries as [1, 0] and documents as [0, 1], counts one token per word,
    and takes at most 8 tokens per text."""

    max_seq_length = 8

    def encode_query(self, texts: list[str], **kwargs) -> np.ndarray:
        """Return [1, 0] for each text."""
        return np.array([[1.0, 0.0]] * len(texts))

    def encode_document(self, texts: list[str], **kwargs) -> np.ndarray:
        """Return [0, 1] for each text."""
        return np.array([[0.0, 1.0]] * len(texts))

    def tokenizer(self, texts: list[str], **kwargs) -> dict:
        """Return one token per word."""
        return {"input_ids": [text.split() for text in texts]}


@pytest.fixture
def model() -> FakeModel:
    """The fake model the app serves. A test can replace its methods."""
    return FakeModel()


@pytest.fixture
def client(model: FakeModel) -> Iterator[TestClient]:
    """A client for the app, started with the fake model."""
    app = create_app(load=lambda: {"multilingual-e5-large": model})
    with TestClient(app) as client:
        yield client
