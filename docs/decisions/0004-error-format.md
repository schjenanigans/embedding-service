# 0004: Errors are RFC 9457 problem details

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

FastAPI's defaults give callers three error formats:

- `422`: `{"detail": [{"type", "loc", "msg", "input", "ctx"}]}`. `input` echoes the
  rejected value: a 1 MB text came back as a 1 MB error.
- `404`, `405`: `{"detail": "Not Found"}`.
- `500`: the plain text `Internal Server Error`.

Texts may contain personal data, and error bodies end up in callers' logs.

## Decision

1. **Every error is RFC 9457 problem details**, with the media type
   `application/problem+json`: `type`, `title`, `status` and `detail`. `type` is
   `about:blank`, so the status code carries the meaning and `title` is its status phrase.
2. **A `422` adds `errors`**, one entry per problem: `pointer` (a JSON Pointer into the
   request body, e.g. `#/texts/1`), `type` (machine-readable, e.g. `text_too_long`) and
   `detail` (what to change). This is the shape of the RFC's own validation example.
3. **Errors never echo the request's texts.**
4. **A `500` says only that the service failed.** The cause is for the logs, not the caller.

## Alternatives considered

- **FastAPI's defaults:** three formats, and a `422` echoes the input.
- **A problem-type URI per error:** needs hosted documentation for each type. The status code plus each error's `type` is enough here.

## Consequences

- Callers parse one shape for every error, and Swagger documents it.
- The validation `type` values (`text_too_long`, `prefix_included`, …) are part of the
  public API.

## References

- [RFC 9457: Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457)
- [RFC 6901: JSON Pointer](https://www.rfc-editor.org/rfc/rfc6901)
- [FastAPI: handling errors](https://fastapi.tiangolo.com/tutorial/handling-errors/)
