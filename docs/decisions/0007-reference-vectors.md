# 0007: Check each model against reference vectors in a test

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

A vector is only comparable with vectors from the same model, run the same way. Several
things can change vectors without raising an error: a library upgrade that changes how
prefixes or pooling are applied, a different dtype or GPU, or a corrupted download. The
vectors are still finite and unit length, so the check in 0005 passes, and search results
quietly get worse.

To see how far vectors move, the reference texts were embedded in several setups on an
RTX 5070 Ti. Each vector was compared with the reference vector for the same text,
computed on the CPU in fp32 with the model card's code. The table shows the lowest cosine
similarity:

| Setup | What changes | Similarity |
|---|---|---|
| fp32 on the CPU, sentence-transformers | Only the library | 1.0 |
| fp16 on the GPU, as served | Numbers rounded to about 3 digits | 0.999999 |
| bf16 on the GPU | Numbers rounded to about 2–3 digits | 0.99995 |
| No prefix | `query: ` and `passage: ` left out | 0.92 |
| Prefixes swapped | Queries embedded as passages, and the reverse | 0.90 |
| CLS pooling | The first token's vector instead of the mean of all tokens | 0.88 |

For scale, e5 scores a question and its answer 0.90, and unrelated texts about 0.7.
Rounding barely moves a vector. A mistake in the input format or pooling moves it about as
far as a question is from its answer.

## Decision

1. **Each registry model has reference vectors in `tests/reference_vectors/`:** Danish and
   English queries and documents, embedded on the CPU in fp32 with the model card's own
   code (transformers, mean pooling, normalisation). That code doesn't use
   sentence-transformers, so it doesn't share the code path it checks. The script that
   makes them, `make_reference_vectors.py`, sits next to them.
2. **A test loads each model as the service does and compares directions:** every cosine
   similarity must be at least 0.999. It runs with `uv run pytest -m model`. The default
   test run skips it, since it needs the model downloaded.
3. **Not checked while serving.** The model is pinned and runs in-process, so it can't
   change under a running service. A hosted model API can, and would need a periodic check.

## Alternatives considered

- **Reference vectors from sentence-transformers:** would test the code against itself.
- **Checking at startup:** also covers the production GPU, but ships test data in the
  service package.
- **Threshold 0.99:** also separates the measured setups, but leaves room for subtler
  errors. 0.999 is still well below bf16's 0.99995.

## Consequences

- An upgrade that changes vectors fails the test before it ships.
- The test only covers the hardware it runs on. A deploy pipeline can run it inside the
  built image on the target GPU before rollout.
- Pinning a new revision means regenerating the reference vectors and re-embedding stored
  documents.
- The script follows e5's model card. Another model's reference vectors come from its own
  model card.
