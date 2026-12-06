"""Tests for error responses: RFC 9457 problem details, for every error."""

from fastapi.testclient import TestClient

from embedding_service.main import create_app
from embedding_service.schemas import MAX_CHARACTERS

REQUEST = {"model": "multilingual-e5-large", "input_type": "query", "texts": ["fine"]}


def test_validation_error_is_problem_details(client: TestClient) -> None:
    """A 422 lists each error with a JSON Pointer into the request body."""
    response = client.post("/v1/embed", json=REQUEST | {"texts": ["fine", " "]})

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["type"] == "about:blank"
    assert body["status"] == 422
    assert body["errors"][0]["pointer"] == "#/texts/1"
    assert set(body["errors"][0]) == {"pointer", "type", "detail"}


def test_validation_error_does_not_echo_the_input(client: TestClient) -> None:
    """A 1 MB text gets a small error, not the text sent back."""
    response = client.post("/v1/embed", json=REQUEST | {"texts": ["a" * (MAX_CHARACTERS + 1)]})

    assert response.status_code == 422
    assert len(response.content) < 1_000


def test_unknown_path_is_problem_details(client: TestClient) -> None:
    """An unknown path gets a 404 in the same shape."""
    response = client.get("/v2/embed")

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["title"] == "Not Found"


def test_unexpected_error_is_a_500_without_internals(model) -> None:
    """The response says nothing about the exception."""

    def fail(texts: list[str], **kwargs) -> None:
        """Raise an error whose message must not reach the caller."""
        raise RuntimeError("secret internals")

    model.encode_query = fail
    app = create_app(load=lambda: {"multilingual-e5-large": model})

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/v1/embed", json=REQUEST)

    assert response.status_code == 500
    assert response.headers["content-type"] == "application/problem+json"
    assert "secret" not in response.text
