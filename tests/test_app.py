"""Tests for the application setup. A fake loader stands in for the real model."""

from fastapi.testclient import TestClient

from embedding_service.main import create_app


def fake_load() -> dict:
    return {"multilingual-e5-large": object()}


def test_openapi_schema_is_served() -> None:
    """The OpenAPI schema behind Swagger UI is served."""
    with TestClient(create_app(load=fake_load)) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "embedding-service"


def test_models_are_loaded_before_health_answers() -> None:
    """Startup loads the models, and /health answers after that."""
    app = create_app(load=fake_load)

    with TestClient(app) as client:
        response = client.get("/health")

        assert list(app.state.models) == ["multilingual-e5-large"]
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
