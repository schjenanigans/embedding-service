"""Benchmark the model on each device and dtype, then on the GPU: requests at once, texts per
call, and the tokenizer on the longest request the API accepts.

Measures speed, GPU memory, and the lowest cosine similarity to the reference vectors.
Usage:

    uv run python benchmarks/benchmark.py
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from embedding_service.registry import MODELS
from embedding_service.schemas import MAX_CHARACTERS

NAME = "multilingual-e5-large"
REFERENCE = json.loads(
    (Path(__file__).parents[1] / "tests" / "reference_vectors" / f"{NAME}.json").read_text()
)
SENTENCE = "København er Danmarks hovedstad og største by. "
SHORT = ["Hvad er hovedstaden i Danmark?"]
# The largest request the API accepts: 32 texts that the model cuts to 512 tokens each.
FULL = [SENTENCE * 200] * 32
FULL_TOKENS = 32 * 512
LONGEST = (SENTENCE * (MAX_CHARACTERS // len(SENTENCE) + 1))[:MAX_CHARACTERS]


def load(device: str, dtype: torch.dtype) -> SentenceTransformer:
    """Load the model as the service does, on the given device and dtype."""
    spec = MODELS[NAME]
    return SentenceTransformer(
        spec.hf_id,
        revision=spec.revision,
        device=device,
        prompts=spec.prompts,
        model_kwargs={"dtype": dtype},
    )


def fastest(run, repeats: int) -> float:
    """Fastest time in seconds of `repeats` calls to `run`, after an untimed one."""
    times = []
    for _ in range(repeats + 1):
        started = time.perf_counter()
        run()
        times.append(time.perf_counter() - started)
    return min(times[1:])


def seconds(model: SentenceTransformer, texts: list[str], repeats: int) -> float:
    """Fastest time to embed the texts in one call."""
    return fastest(lambda: model.encode_document(texts, show_progress_bar=False), repeats)


def tokenizing_seconds(**kwargs) -> float:
    """Fastest time to tokenize the longest text the API accepts."""
    spec = MODELS[NAME]
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    return fastest(lambda: tokenizer([LONGEST], verbose=False, **kwargs), 5)


def lowest_similarity(model: SentenceTransformer) -> float:
    """The lowest cosine similarity between the model's vectors and the reference vectors."""
    similarities = []
    for entry in REFERENCE:
        encode = model.encode_query if entry["input_type"] == "query" else model.encode_document
        [vector] = encode([entry["text"]], show_progress_bar=False)
        vector, expected = vector.astype(np.float32), np.array(entry["vector"], dtype=np.float32)
        similarities.append(vector @ expected / (np.linalg.norm(vector) * np.linalg.norm(expected)))
    return float(min(similarities))


def requests_per_second(model: SentenceTransformer, texts: list[str], requests: int, at_once: int):
    """Requests per second, and peak GPU memory in GB, with `at_once` requests running together."""
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with ThreadPoolExecutor(at_once) as pool:
        list(
            pool.map(
                lambda _: model.encode_document(texts, show_progress_bar=False), range(requests)
            )
        )
    rate = requests / (time.perf_counter() - started)
    return rate, torch.cuda.max_memory_allocated() / 1e9


def main() -> None:
    """Print the results as Markdown tables."""
    setups = [("cpu", torch.float32), ("cpu", torch.float16)]
    if torch.cuda.is_available():
        setups += [("cuda", torch.float32), ("cuda", torch.float16)]

    print("| Setup | Short text | Largest request | Tokens/s | Lowest similarity |")
    print("|---|---|---|---|---|")
    for device, dtype in setups:
        model = load(device, dtype)
        repeats = 20 if device == "cuda" else 2
        short = seconds(model, SHORT, repeats * 5)
        full = seconds(model, FULL, repeats)
        name = f"{device} {str(dtype).removeprefix('torch.')}"
        print(
            f"| {name} | {short * 1000:.0f} ms | {full:.2f} s | {FULL_TOKENS / full:,.0f} "
            f"| {lowest_similarity(model):.6f} |",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    if torch.cuda.is_available():
        model = load("cuda", torch.float16)
        print("\n| GPU fp16 | Short texts/s | Largest requests/s | Peak GPU memory |")
        print("|---|---|---|---|")
        for at_once in (1, 2):
            short, _ = requests_per_second(model, SHORT, 400, at_once)
            full, memory = requests_per_second(model, FULL, 40, at_once)
            print(f"| {at_once} at once | {short:.0f} | {full:.1f} | {memory:.1f} GB |", flush=True)

        print("\n| GPU fp16: short texts in one call | Time |")
        print("|---|---|")
        for count in (1, 8, 32, 128):
            print(f"| {count} | {seconds(model, SHORT * count, 20) * 1000:.0f} ms |", flush=True)

    print(f"\n| Tokenizing one text of {MAX_CHARACTERS:,} characters | Time |")
    print("|---|---|")
    print(f"| Whole text | {tokenizing_seconds() * 1000:.0f} ms |")
    cut = tokenizing_seconds(truncation=True, max_length=512)
    print(f"| Cut to 512 tokens | {cut * 1000:.0f} ms |")


if __name__ == "__main__":
    main()
