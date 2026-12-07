# AGENTS.md

Instructions for AI coding agents (and humans) working in this repository.

## Project

`embedding-service` is an HTTP API (FastAPI) that serves text embedding models.
The reasoning behind its behaviour lives in [`docs/decisions/`](docs/decisions/).
Read the relevant record before changing behaviour.

## Invariants: never break these

1. **Anything that changes what a vector means is stated explicitly by the caller.**
   `model` and `input_type` are required. No defaults that silently alter embeddings:
   never cut, strip or rewrite a text unless the caller asked for it (`truncate`).
2. **Model-specific knowledge lives only in the model registry**: prefixes, pinned
   revision, limits. No model-specific strings anywhere else in the code.
3. **Never log request texts or the vectors returned.** Log counts, lengths, timings and IDs.
4. **A change to the public API or to an invariant updates its decision record**
   in the same commit.

## How we work

- Small, reviewable steps: one concern per commit. Tests ship with the feature they cover.
- Commit messages say what the commit adds or changes, in plain words, and name the
  decision record that explains why.
- Every module, class and function has a short docstring that says *what* it does.
  The *why* lives in decision records, which code doesn't reference.
- Ask before adding a dependency, and say what it is needed for.
- Keep it simple, this repository is scoped as an interview case.
- If the decision records don't settle a behaviour, ask. Don't guess.

## Commands

```bash
uv sync                                                             # install
uv run uvicorn embedding_service.main:app --reload --no-access-log  # run; Swagger UI at http://localhost:8000/docs
uv run pytest                                                       # tests
uv run pytest -m model                                              # tests on the real model (slow)
uv run python benchmarks/benchmark.py                               # benchmark (slow)
uv run ruff format . && uv run ruff check .                         # format and lint
```

After changing the API, regenerate `docs/openapi.json`. A test fails until you do.

```bash
uv run python -c "import json; from embedding_service.main import app; print(json.dumps(app.openapi(), indent=2))" > docs/openapi.json
```
