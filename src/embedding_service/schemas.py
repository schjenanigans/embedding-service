"""Request and response bodies of the public API. See docs/decisions/0001."""

from typing import Literal

from pydantic import BaseModel, Field

from embedding_service.registry import MODELS, InputType

# The registry's model names. An unknown name is rejected with a 422 that lists them.
ModelName = Literal[tuple(MODELS)]


class EmbedRequest(BaseModel):
    model: ModelName = Field(description="Which model to embed with.")
    input_type: InputType = Field(
        description="`query` for search queries, `document` for texts stored in an index."
    )
    texts: list[str] = Field(description="The texts to embed.")


class Usage(BaseModel):
    total_tokens: int = Field(description="Tokens processed, including the model's prefix.")


class EmbedResponse(BaseModel):
    model: ModelName = Field(description="The model that produced the embeddings.")
    embeddings: list[list[float]] = Field(description="One vector per text, in input order.")
    usage: Usage
