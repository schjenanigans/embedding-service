"""Tests for the application setup."""

from fastapi.testclient import TestClient


def test_openapi_schema_is_served(client: TestClient) -> None:
    """The OpenAPI schema behind Swagger UI is served."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "embedding-service"


def test_models_are_loaded_before_health_answers(client: TestClient) -> None:
    """Startup loads the models, and /health answers after that."""
    response = client.get("/health")

    assert list(client.app.state.models) == ["multilingual-e5-large"]
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
