# 0001: API contract: explicit `model` and `input_type`

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Embedding models are trained with role-specific input. `multilingual-e5-large` expects
every text to start with `query: ` or `passage: `, and its model card warns that leaving
the prefix out causes "a performance degradation". Other models use other conventions
(BGE adds an instruction to queries only, Nomic uses `search_query: ` / `search_document: `,
OpenAI uses none). No serving library knows e5's prefixes: its repository ships no prompt
configuration for sentence-transformers.

Vectors from different models, or from different versions of one model, are not
comparable. Mixing them in one index fails silently: every call succeeds, and search
quality just degrades. GitLab hit exactly this in 2024 with an unpinned hosted model
([gitlab#437923](https://gitlab.com/gitlab-org/gitlab/-/issues/437923)).

Both failures are silent, and this service is the only place that knows each model's
conventions.

## Decision

Principle: **anything that changes what a vector means must be stated explicitly by the caller.**

1. `POST /v1/embed` takes a required **`input_type`**: `"query"` or `"document"`. The
   service maps it to the model's prefix. We use "document" (sentence-transformers' and
   Voyage's term) rather than e5's "passage", so the API stays model-agnostic.
2. **`model`** is required, in the request body, and validated against a model registry.
   An unknown model returns `422` listing the available ones. The response names the
   model that produced the vectors.
3. **The registry is the single home for model-specific knowledge**: Hugging Face id,
   pinned revision and prompts. It starts with one entry (`multilingual-e5-large`).
   Adding a model means adding an entry, not writing new code.
4. The API is **versioned in the path** (`/v1/embed`). A gateway may add a service
   prefix, e.g. `/embedding-service/v1/embed`.
5. The response has `model`, `embeddings` (one vector per text, in input order) and
   `usage.total_tokens`, which counts the prefix and the model's special tokens.

## Alternatives considered

- **Pass-through** (the caller adds the prefix): every client must know every model's convention, and mistakes are silent.
- **Optional `input_type` with a `query` default:** a forgotten field on the indexing side silently mis-embeds a whole corpus.
- **OpenAI-compatible request shape:** has no field for the input's role.

## Consequences

- Callers send two fields a minimal API wouldn't need. Frameworks already separate the
  two roles (LangChain's `embed_documents()` / `embed_query()`), so a client adapter
  maps onto them directly.
- Not a drop-in replacement for OpenAI clients.
- Open: text that already starts with a prefix (e.g. `query: …` sent with
  `input_type: "query"`) would get it twice. To be settled with input validation.

## References

- [multilingual-e5-large model card](https://huggingface.co/intfloat/multilingual-e5-large)
- [Cohere Embed API: `input_type`](https://docs.cohere.com/reference/embed)
- [Voyage AI FAQ: `input_type`](https://docs.voyageai.com/docs/faq)
- [Vertex AI text embeddings: `task_type`](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text)
- [GitLab issue 437923: embeddings created with an old model version](https://gitlab.com/gitlab-org/gitlab/-/issues/437923)
