# 0003: Input validation: reject what the model can't embed as sent

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

`multilingual-e5-large` takes at most 512 tokens per text, counting the prefix and two
special tokens. sentence-transformers silently cuts longer input to fit
(`"truncation": "longest_first"` by default), so the tail of a long text would be dropped
without anyone knowing.

A request can also be too big for the service: too many texts, too many characters to
tokenize, or too many tokens to embed in reasonable time.

Decision 0001 left open what to do with a text that already starts with a prefix.

## Decision

1. **Every input error is a `422` that says what to change.** Errors are found in two
   passes. The first checks the request's shape: its fields, the number of texts and the
   characters. The second checks each text against the model: empty, prefix and token
   limits. It needs a valid `model`, so it runs once the first pass succeeds. Each pass
   reports all of its errors together.
2. **Per text:**
   - It must not be empty or only whitespace.
   - It must not start with one of the model's prefixes (`query: `, `passage: `). The
     service adds the prefix, so the text would get it twice. This usually means a client
     still adds prefixes itself. This settles 0001's open question.
   - It must fit the model's token limit, counting the prefix and special tokens. A longer
     text is rejected unless the caller sends `"truncate": true`. The default never cuts.
3. **Per request** (confirmed by the benchmark in 0008):
   - 1 to 256 texts. Bounds the response: each 1024-dim vector is about 20 KB of JSON.
   - At most 1,000,000 characters. Bounds tokenizer work, which comes before tokens are counted.
   - At most 16,384 tokens. Bounds inference time. The same as TEI's default `max-batch-tokens`.
4. Token limits are checked with the model's own tokenizer before inference, since Pydantic
   can't count tokens. `usage.total_tokens` counts what was embedded, after any truncation.

## Alternatives considered

- **Truncate by default,** as TEI does (`--auto-truncate` defaults to `true`): the caller never learns that part of a text wasn't embedded.
- **Strip a prefix the caller included:** a silent change to the input.
- **`400` for errors found after parsing:** FastAPI already returns `422` for schema errors, so one status for every input error is simpler for callers.

## Consequences

- Callers must chunk long documents to fit the limit, which they need to do for good
  retrieval anyway.
- Each text is tokenized twice: once to count, once inside sentence-transformers. The
  tokenizer is fast compared with inference.
- A real text that begins with exactly a lowercase prefix is rejected. That's rare, and the
  error says why.

## References

- [multilingual-e5-large model card](https://huggingface.co/intfloat/multilingual-e5-large)
- [TEI CLI arguments: `max-batch-tokens`, `auto-truncate`](https://huggingface.co/docs/text-embeddings-inference/cli_arguments)
