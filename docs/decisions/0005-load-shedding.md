# 0005: One inference at a time, load shedding, and checked vectors

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

One GPU runs one batch at a time. sentence-transformers already batches the texts within
a request, so running several requests' inferences at once mostly adds memory use and
contention. The benchmark will check whether two at a time helps.

FastAPI runs a plain `def` endpoint in a pool of 40 worker threads. Without a limit, a
burst of requests queues there with no bound on the wait, so latency grows until callers
time out and retry, which adds more load.

Tokenizing and validating a request is cheap next to inference.

fp16 can overflow to `inf` or `NaN` without raising an error.

## Decision

1. **At most one inference runs at a time per process.**
2. **A request waits at most 10 s for its turn, then is shed:** it gets
   `503 Service Unavailable` with `Retry-After: 5`. RFC 9110 defines `503` as a temporary
   overload.
3. **Requests are tokenized and validated before they wait**, so an invalid request gets
   its `422` at once.
4. **The endpoint is `async`:** a request waits for its turn on the event loop without
   holding a thread, and the model runs in a worker thread.
5. **Every vector is checked before it is returned:** finite and unit length (within
   0.01). Otherwise the response is a `500`. The API promises unit-length vectors, so the
   dot product of two vectors is their cosine similarity.

The limit, the wait and `Retry-After` are placeholders until the benchmark sets them.

## Alternatives considered

- **No limit:** unbounded queueing, and latency nobody chose.
- **`429 Too Many Requests`:** means a client exceeded its own rate. Here the server is overloaded, whoever is asking.
- **Waiting without a timeout:** callers time out instead, without a `Retry-After`.

## Consequences

- One process serves one GPU's worth of requests. Scaling means more processes or GPUs
  behind a load balancer, which can retry a `503` elsewhere.
- Measured on an RTX 5070 Ti with 60 maximum-size requests (16,384 tokens each) at once:
  59 were served one at a time, about 0.21 s each, and one got a `503` after its 10 s
  wait. 0.14 s of each request is the GPU's forward pass, about 117,000 tokens/s.

## References

- [AWS Builders' Library: using load shedding to avoid overload](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload)
- [Google SRE book: addressing cascading failures](https://sre.google/sre-book/addressing-cascading-failures/)
- [RFC 9110: 503 Service Unavailable](https://www.rfc-editor.org/rfc/rfc9110#name-503-service-unavailable) and [`Retry-After`](https://www.rfc-editor.org/rfc/rfc9110#name-retry-after)
- [RFC 6585: 429 Too Many Requests](https://www.rfc-editor.org/rfc/rfc6585#section-4)
- [FastAPI: concurrency and `async`/`await`](https://fastapi.tiangolo.com/async/)
