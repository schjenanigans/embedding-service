"""Request and response bodies of the public API."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

from embedding_service.registry import MODELS, InputType

# The registry's model names. An unknown name is rejected with a 422 that lists them.
ModelName = Literal[tuple(MODELS)]

# Request limits.
MAX_TEXTS = 256
MAX_CHARACTERS = 1_000_000
MAX_TOKENS = 16_384


def _not_blank(text: str) -> str:
    """Reject a text that is empty or only whitespace."""
    if not text.strip():
        raise ValueError("text is empty or only whitespace")
    return text


class EmbedRequest(BaseModel):
    """Texts to embed, and how to embed them."""

    model: ModelName = Field(description="Which model to embed with.")
    input_type: InputType = Field(
        description="`query` for search queries, `document` for texts stored in an index."
    )
    texts: list[Annotated[str, AfterValidator(_not_blank)]] = Field(
        min_length=1,
        max_length=MAX_TEXTS,
        description="The texts to embed. The service adds the model's input prefix (if any), "
        "so a text that already starts with one returns `422`. At most "
        f"{MAX_CHARACTERS:,} characters and {MAX_TOKENS:,} tokens in total.",
        examples=[["Hvad er hovedstaden i Danmark?"]],
    )
    truncate: bool = Field(
        default=False,
        description="Determines whether texts over the model's token limit are truncated. "
        "`false` returns `422`; `true` cuts the text to the limit and embeds it.",
    )

    @field_validator("texts")
    @classmethod
    def _limit_total_characters(cls, texts: list[str]) -> list[str]:
        """Reject texts with more than MAX_CHARACTERS characters in total."""
        total = sum(len(text) for text in texts)
        if total > MAX_CHARACTERS:
            raise ValueError(
                f"texts are {total} characters in total; the limit is {MAX_CHARACTERS} per request"
            )
        return texts


class Usage(BaseModel):
    """What the request consumed."""

    total_tokens: int = Field(
        description="Tokens embedded, including the model's prefix, after any truncation."
    )


class EmbedResponse(BaseModel):
    """The embeddings, and the model that produced them."""

    model: ModelName = Field(description="The model that produced the embeddings.")
    embeddings: list[list[float]] = Field(
        description="One unit-length vector per text, in input order. "
        "The dot product of two vectors is their cosine similarity."
    )
    usage: Usage


class Problem(BaseModel):
    """An error response, as RFC 9457 problem details."""

    type: str = "about:blank"
    title: str = Field(description="The HTTP status phrase.")
    status: int = Field(description="The HTTP status code.")
    detail: str = Field(description="What went wrong.")


class FieldError(BaseModel):
    """One error in the request."""

    pointer: str = Field(description="JSON Pointer to the invalid part of the request body.")
    type: str = Field(description="Machine-readable error type, e.g. `text_too_long`.")
    detail: str = Field(description="What to change.")


class ValidationProblem(Problem):
    """A 422 response, listing every error in the request."""

    errors: list[FieldError] = Field(description="Every error in the request.")
