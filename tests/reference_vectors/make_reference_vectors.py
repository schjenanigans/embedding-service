"""Compute reference vectors for a registry model, on the CPU in fp32.

Uses the model card's own code (transformers, mean pooling, normalisation), not
sentence-transformers. Usage:

    uv run python tests/reference_vectors/make_reference_vectors.py <model name>
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from embedding_service.registry import MODELS

TEXTS = [
    ("query", "Hvad er hovedstaden i Danmark?"),
    ("document", "København er Danmarks hovedstad og største by."),
    ("query", "How do I reset my password?"),
    (
        "document",
        "To reset your password, open Settings, choose Security and follow the link we email you.",
    ),
]


def main(name: str) -> None:
    """Write the reference texts and their vectors next to this script."""
    spec = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
    model = AutoModel.from_pretrained(spec.hf_id, revision=spec.revision, dtype=torch.float32)
    inputs = [spec.prompts[input_type] + text for input_type, text in TEXTS]
    batch = tokenizer(inputs, max_length=512, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"][..., None]
    vectors = F.normalize((hidden * mask).sum(dim=1) / mask.sum(dim=1), dim=1)

    reference = [
        {"input_type": input_type, "text": text, "vector": [round(x, 6) for x in vector.tolist()]}
        for (input_type, text), vector in zip(TEXTS, vectors, strict=True)
    ]
    path = Path(__file__).parent / f"{name}.json"
    path.write_text(json.dumps(reference, ensure_ascii=False) + "\n")
    print(f"wrote {len(reference)} vectors to {path}")


if __name__ == "__main__":
    main(sys.argv[1])
