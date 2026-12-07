# 0008: Benchmark: the settings hold, and none change

- **Status:** Accepted
- **Date:** 2026-12-07

## Context

0002, 0003 and 0005 chose settings before measuring them. `benchmarks/benchmark.py`
measures them on an RTX 5070 Ti (16 GB) and an AMD Ryzen 7 7800X3D, under WSL2. Times are
the fastest of several runs. The largest request the API accepts is 32 texts of 512
tokens, 16,384 tokens in all.

**Device and dtype.** Similarity is to the reference vectors from 0007.

| Setup | Short text | Largest request | Tokens/s | Lowest similarity |
|---|---|---|---|---|
| CPU fp32 | 88 ms | 20.6 s | 797 | 1.000000 |
| CPU fp16 | 68 ms | 74.0 s | 221 | 1.000000 |
| GPU fp32 | 9 ms | 0.54 s | 30,113 | 1.000000 |
| GPU fp16 | 9 ms | 0.16 s | 103,526 | 0.999999 |

On the GPU, fp16 is 3.4× faster than fp32 on large requests and gives the same vectors.
On the CPU it is 3.6× slower. A short text takes about as long either way: the time goes
to fixed per-call overhead, not to computing.

**Requests at once, on the GPU in fp16.** The GPU runs one request's work at a time
either way. Two at once only interleaves it.

| | Short texts/s | Largest requests/s | Peak GPU memory |
|---|---|---|---|
| 1 at once | 86 | 6.0 | 1.5 GB |
| 2 at once | 58 | 6.4 | 1.9 GB |

**Short texts in one call, on the GPU in fp16.** The model runs 32 texts per batch.

| Texts | Time |
|---|---|
| 1 | 10 ms |
| 8 | 11 ms |
| 32 | 13 ms |
| 128 | 49 ms |

**Tokenizing one text of 1,000,000 characters** takes 219 ms, or 240 ms when cut to 512
tokens: the tokenizer reads the whole text before cutting it.

## Decision

The benchmark confirms the settings, and none change.

1. **fp16 on the GPU, fp32 on the CPU** (0002).
2. **One inference at a time** (0005). Two at once gains 7% on the largest requests, loses
   on short ones, and uses 0.4 GB more GPU memory. The limit keeps waiting requests in the
   service's own queue: in arrival order, logged as `wait_ms`, and cut off after the wait.
   Without it, every request would start at once, share the GPU, and finish late
   together, and GPU memory would grow with each one.
3. **Each per-request limit caps what one request can cost** (0003):
   - **256 texts** caps the response at about 5 MB, since each vector is about 20 KB of
     JSON. The token limit alone would allow about 3,000 very short texts.
   - **1,000,000 characters** caps the tokenizing done before tokens can be counted. With
     `"truncate": true`, the model call tokenizes the text again while holding the GPU's
     turn: about 0.25 s at most, against 0.16 s for the largest valid request.
   - **16,384 tokens** caps how long one request holds the GPU (0.16 s) and how much GPU
     memory it uses (1.5 GB at peak).
   - **512 tokens per text** is the model's own limit.
4. **Load shedding** (0005): the 10 s wait holds about 60 of the largest requests, or
   several hundred short ones, before a `503`. The wait and `Retry-After: 5` are policy,
   not measurements. The wait should stay below callers' own timeouts, so they get a `503`
   they can retry instead of a timeout.

## Alternatives considered

- **Two inferences at once:** measured above, and not worth the memory.
- **A lower character limit, such as 200,000:** cuts the worst case to about 45 ms, but
  callers sending long documents with `"truncate": true` would split one request into
  several, for the same total work. Per-request limits cap one request, and load shedding
  caps total load.
- **Batching different callers' requests together:** 32 callers sending one short text
  each take about 320 ms one after another, and 13 ms as one call: about 25× the
  throughput. It needs a queue that merges waiting requests, keeps queries, documents and
  `truncate` apart, stays within the token limit, and routes vectors and errors back to
  each caller. A serving engine such as TEI does this, so it is the next step if most
  traffic is single short texts.

## Consequences

- The limits fit the GPU. On the CPU the largest request takes 21 s, longer than the 10 s
  wait, so requests queued behind it are shed. The CPU is for local development.
- Limiting each client's request rate (`429`) belongs in the gateway in front of the
  service.
- Rerun the benchmark when the model, the hardware or a dependency changes.

## References

- [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference):
  token-based dynamic batching
