"""Tests for request IDs and request logs, against the fake model in conftest.py."""

import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient

from embedding_service import load_shedding
from embedding_service.logs import JsonFormatter
from embedding_service.main import create_app

REQUEST = {"model": "multilingual-e5-large", "input_type": "query", "texts": ["fine"]}
SECRET = "CPR 010190-1234"


def fail(texts: list[str], **kwargs) -> None:
    """Stand in for an encoder that raises an unexpected error."""
    raise RuntimeError("unexpected")


def log_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    """Every captured record, as the JSON object written to stdout."""
    formatter = JsonFormatter()
    return [json.loads(formatter.format(record)) for record in caplog.records]


def request_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    """The captured request log lines."""
    return [line for line in log_lines(caplog) if line["logger"] == "embedding_service.requests"]


def test_every_response_has_a_request_id(client: TestClient) -> None:
    """Successes and errors both carry `X-Request-ID`."""
    for response in (client.get("/health"), client.post("/v1/embed", json={})):
        assert len(response.headers["x-request-id"]) == 32


def test_one_line_per_request_with_counts_and_timings(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """The line holds counts, tokens and timings, keyed by the request ID."""
    caplog.set_level(logging.INFO)

    response = client.post("/v1/embed", json=REQUEST)

    [line] = request_lines(caplog)
    assert line["request_id"] == response.headers["x-request-id"]
    assert line["level"] == "INFO"
    assert {key: line[key] for key in ("path", "status", "model", "texts", "tokens")} == {
        "path": "/v1/embed",
        "status": 200,
        "model": "multilingual-e5-large",
        "texts": 1,
        "tokens": 2,
    }
    assert {"duration_ms", "wait_ms", "compute_ms"} <= line.keys()


def test_caller_error_is_logged_at_info(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """A 422 is the caller's fault, not the service's."""
    caplog.set_level(logging.INFO)

    client.post("/v1/embed", json=REQUEST | {"texts": ["query: hi"]})

    [line] = request_lines(caplog)
    assert (line["status"], line["level"]) == (422, "INFO")


def test_overload_is_logged_at_warning(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A 503 means the service is at capacity, not broken."""
    monkeypatch.setattr(load_shedding, "MAX_WAIT_SECONDS", 0.01)
    client.app.state.inference_slots = asyncio.Semaphore(0)
    caplog.set_level(logging.INFO)

    client.post("/v1/embed", json=REQUEST)

    [line] = request_lines(caplog)
    assert (line["status"], line["level"]) == (503, "WARNING")


def test_server_fault_is_logged_at_error_with_traceback(
    model, caplog: pytest.LogCaptureFixture
) -> None:
    """A 500 is logged with the exception, which the caller never sees."""
    model.encode_query = fail
    caplog.set_level(logging.INFO)

    app = create_app(load=lambda: {"multilingual-e5-large": model})
    with TestClient(app, raise_server_exceptions=False) as client:
        client.post("/v1/embed", json=REQUEST)

    [line] = request_lines(caplog)
    assert (line["status"], line["level"]) == (500, "ERROR")
    assert "RuntimeError: unexpected" in line["exception"]


def test_texts_never_reach_the_logs(model, caplog: pytest.LogCaptureFixture) -> None:
    """Not on success, not in a 422, and not in a 500."""
    caplog.set_level(logging.DEBUG)
    long_text = f"{SECRET} " + "word " * 20

    app = create_app(load=lambda: {"multilingual-e5-large": model})
    with TestClient(app, raise_server_exceptions=False) as client:
        client.post("/v1/embed", json=REQUEST | {"texts": [SECRET]})
        client.post("/v1/embed", json=REQUEST | {"texts": [f"query: {SECRET}", long_text]})
        client.post("/v1/embed", json=REQUEST | {"texts": [" ", SECRET * 100_000]})

        model.encode_query = fail
        client.post("/v1/embed", json=REQUEST | {"texts": [SECRET]})

    lines = log_lines(caplog)
    assert len(request_lines(caplog)) == 4
    assert all(SECRET not in json.dumps(line) for line in lines)
