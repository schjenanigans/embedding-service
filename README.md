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
- Health check: `GET /health` answers once the model is loaded.

## Running locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
uv run uvicorn embedding_service.main:app --no-access-log
```

The first start downloads the model (about 2.2 GB) into the Hugging Face cache. Later starts
take about 10 seconds. Swagger UI is then at http://localhost:8000/docs.

A GPU is used if there is one. Note that on Linux the install includes PyTorch's CUDA
libraries (about 5.5 GB).

## Design decisions

| # | Decision |
|---|---|
| [0001](docs/decisions/0001-api-contract.md) | API contract: the caller states `model` and `input_type` explicitly |
| [0002](docs/decisions/0002-model-loading.md) | Load models at startup, before the port opens; one `/health` endpoint |
| [0003](docs/decisions/0003-input-validation.md) | Input validation: reject what the model can't embed as sent; `truncate` is opt-in |
| [0004](docs/decisions/0004-error-format.md) | Errors are RFC 9457 problem details |
| [0005](docs/decisions/0005-load-shedding.md) | One inference at a time, load shedding (`503`), and checked vectors |
| [0006](docs/decisions/0006-request-logs.md) | One structured log line per request, never the texts |
| [0007](docs/decisions/0007-reference-vectors.md) | Check each model against reference vectors in a test |
| [0008](docs/decisions/0008-benchmark.md) | Benchmark: the settings hold, and none change |
