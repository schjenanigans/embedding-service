# 0006: One structured log line per request, never the texts

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Texts sent for embedding can hold personal data, such as names or CPR numbers.

uvicorn's access log is plain text, with no timings and no way to tie a line to a
response a caller complains about.

A slow response has two possible causes: the request waited for its turn (overload), or
the inference itself was slow. They need different fixes.

## Decision

1. **Every log line is one JSON object on stdout**, so a log collector can parse it
   without configuration.
2. **One line per request:** request ID, method, path, status and duration. `/v1/embed`
   adds the model, `input_type`, `truncate`, the number of texts, tokens, and the time
   spent waiting for a turn (`wait_ms`) and computing (`compute_ms`).
3. **Never the texts or the vectors**, not even in a `422` or a `500`. A test sends a
   recognisable text through every outcome and checks that it appears in no log line.
4. **Every response carries an `X-Request-ID` header** with a new ID, the same one as in
   the request's log line.
5. **The level follows whose problem it is:** `INFO` for success and caller errors (`4xx`),
   `WARNING` for load shedding (`503`), `ERROR` with the traceback for a `500`.
6. **Startup logs the model, revision, device, dtype and load time.**
7. **uvicorn runs with `--no-access-log`**, since the request line replaces it.

## Alternatives considered

- **structlog or python-json-logger:** an extra dependency for about 20 lines of code.
- **uvicorn's access log:** unstructured, without timings or a request ID.
- **Request ID in error bodies too:** the header covers every response, errors included.

## Consequences

- `wait_ms` and `compute_ms` are the signals to alert on: rising `wait_ms` means
  overload, rising `compute_ms` means slow inference.
- uvicorn's own startup lines stay plain text.
- Next steps: keep a gateway's incoming `X-Request-ID` so both logs share it, tracing
  (OpenTelemetry), and metrics.

## References

- [Twelve-Factor App: logs as event streams](https://12factor.net/logs)
- [OWASP Logging Cheat Sheet: data to exclude](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html#data-to-exclude)
