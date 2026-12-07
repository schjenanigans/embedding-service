.PHONY: api tests benchmark spec

# Run the API on http://localhost:8000, with Swagger UI at /docs.
api:
	uv run uvicorn embedding_service.main:app --no-access-log

# Run the tests, with a fake model.
tests:
	uv run pytest

# Measure speed on CPU and GPU (slow).
benchmark:
	uv run python benchmarks/benchmark.py

# Regenerate docs/openapi.json from the code.
spec:
	uv run python -c "import json; from embedding_service.main import app; print(json.dumps(app.openapi(), indent=2))" > docs/openapi.json
