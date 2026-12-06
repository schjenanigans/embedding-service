"""The models this service serves.

Everything model-specific lives here: where the model comes from, the pinned
revision, and the prefix each input type needs. See docs/decisions/0001.
"""

from dataclasses import dataclass
from typing import Literal

InputType = Literal["query", "document"]


@dataclass(frozen=True)
class ModelSpec:
    """How to load one model and how to prefix its inputs."""

    hf_id: str
    revision: str  # pinned Hugging Face commit, so the weights can't change under us
    prompts: dict[InputType, str]  # the prefix the model was trained with, per input type


MODELS: dict[str, ModelSpec] = {
    "multilingual-e5-large": ModelSpec(
        hf_id="intfloat/multilingual-e5-large",
        revision="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        prompts={"query": "query: ", "document": "passage: "},
    ),
}
