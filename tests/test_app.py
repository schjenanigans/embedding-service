"""Tests for the application setup."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

SPEC = Path(__file__).parents[1] / "docs" / "openapi.json"


def test_openapi_schema_is_served(client: TestClient) -> None:
    """The OpenAPI schema behind Swagger UI is served."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    assert response.json()["info"]["title"] == "embedding-service"


def test_committed_spec_matches_the_code(client: TestClient) -> None:
    """docs/openapi.json is the spec the service serves."""
    served = client.get("/openapi.json").json()

    assert served == json.loads(SPEC.read_text()), (
        "docs/openapi.json is out of date. Regenerate it with the command in AGENTS.md."
    )


def test_models_are_loaded_before_health_answers(client: TestClient) -> None:
    """Startup loads the models, and /health answers after that."""
    response = client.get("/health")

    assert list(client.app.state.models) == ["multilingual-e5-large"]
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
