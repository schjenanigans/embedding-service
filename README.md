# embedding-service

An HTTP API (FastAPI) for text embeddings. It serves
[`intfloat/multilingual-e5-large`](https://huggingface.co/intfloat/multilingual-e5-large),
and its model registry can hold more models.

## Running locally

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs
Python 3.12 if needed. The repository offers a Makefile target to run the API:

```bash
make api
```

This runs `uv run uvicorn embedding_service.main:app --no-access-log`, which also installs
the dependencies on first use.

The first start downloads the model (about 2.2 GB) into the Hugging Face cache. Later starts
take about 10 seconds. Swagger UI is then at http://localhost:8000/docs.

A GPU is used if there is one (in fp16), otherwise the CPU (in fp32). On Linux the install
includes PyTorch's CUDA libraries (about 5.5 GB).

## API

The full reference is Swagger UI at http://localhost:8000/docs, generated from the code.
The same spec is committed as [`docs/openapi.json`](docs/openapi.json).

| Endpoint | Purpose |
|---|---|
| `POST /v1/embed` | Embed texts as 1024-dimensional, unit-length vectors |
| `GET /health` | Answers once the model is loaded |

Example:

```
POST /v1/embed
{"model": "multilingual-e5-large", "input_type": "query", "texts": ["Hvad er hovedstaden i Danmark?"]}

200 OK
{"model": "multilingual-e5-large", "embeddings": [[0.0342, 0.0249, ...]], "usage": {"total_tokens": 12}}
```

Errors are [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) problem details. Every
response has an `X-Request-ID` header that matches the service's log line.

## Development commands

```bash
make api                # runs the API locally
make tests              # runs tests, with a fake model
make benchmark          # compares speed on CPU and GPU
make spec               # regenerates docs/openapi.json after changing the API
```

## Code overview

| File | What it does |
|---|---|
| `main.py` | The app and its endpoints |
| `registry.py` | The models: Hugging Face id, pinned revision, prefixes |
| `loading.py` | Loads the models at startup |
| `schemas.py` | Request and response bodies, and the request limits |
| `validation.py` | Token checks on texts, and checks on the vectors |
| `errors.py` | Error responses as problem details |
| `load_shedding.py` | One inference at a time, and `503` after a 10 s wait |
| `logs.py` | JSON logs and request IDs |

## Repository state and next steps
The embedding model works and runs locally on GPU/CPU, and all `make` commands work (benchmark output could be cleaned a bit but is functional).
For full production the app would need to be containerized and configured for e.g. Docker.
Should also integrate with OpenTelemetry, e.g. into AppInsights in Azure.
The repository itself should also have a proper CI/CD pipeline.
Settings should be migrated to .env and environment variables, currently they live as constants.
The tests were largely AI generated, so they definitely need a pass for overlap and case validity.