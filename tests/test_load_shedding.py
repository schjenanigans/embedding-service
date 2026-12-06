"""Tests for load shedding, against the fake model in conftest.py."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from embedding_service import load_shedding

REQUEST = {"model": "multilingual-e5-large", "input_type": "query", "texts": ["fine"]}


@pytest.fixture
def busy_client(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A client for an app with no free inference slot, which waits 10 ms for one."""
    monkeypatch.setattr(load_shedding, "MAX_WAIT_SECONDS", 0.01)
    client.app.state.inference_slots = asyncio.Semaphore(0)
    return client


def test_busy_service_returns_503_with_retry_after(busy_client: TestClient) -> None:
    """A request that gets no slot in time gets a 503 that says when to retry."""
    response = busy_client.post("/v1/embed", json=REQUEST)

    assert response.status_code == 503
    assert response.headers["retry-after"] == str(load_shedding.RETRY_AFTER_SECONDS)
    assert response.headers["content-type"] == "application/problem+json"


def test_invalid_request_gets_its_422_without_waiting(busy_client: TestClient) -> None:
    """Validation runs before the wait for a slot."""
    response = busy_client.post("/v1/embed", json=REQUEST | {"texts": ["query: hi"]})

    assert response.status_code == 422
