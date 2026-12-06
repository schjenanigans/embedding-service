"""Tests for the application setup."""

from fastapi.testclient import TestClient

from embedding_service.main import create_app


def test_openapi_schema_is_served() -> None:
    """The OpenAPI schema behind Swagger UI is served."""
    client = TestClient(create_app())

    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "embedding-service"
