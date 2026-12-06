# embedding-service

A small, production-minded HTTP API for serving text embedding models.
The first (and currently only) model is
[`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large).

> **Status:** work in progress. The design is recorded in [`docs/decisions/`](docs/decisions/)
> before the code that implements it.

## Planned API

```http
POST /v1/embed
Content-Type: application/json

{
  "model": "multilingual-e5-large",
  "input_type": "query",
  "texts": ["Hvad er hovedstaden i Danmark?"]
}
```

- `model` and `input_type` are required. See [0001](docs/decisions/0001-api-contract.md) for why.
- Swagger UI will be served at `/docs`.
- Health endpoints: `/health/live` and `/health/ready`.

## Running locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
uv run uvicorn embedding_service.main:app
```

Swagger UI is at http://localhost:8000/docs. A GPU is optional. Note that on Linux the
install includes PyTorch's CUDA libraries (about 5.5 GB).

## Design decisions

| # | Decision |
|---|---|
| [0001](docs/decisions/0001-api-contract.md) | API contract: the caller states `model` and `input_type` explicitly |
