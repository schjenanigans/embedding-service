"""Tests for input validation, against the fake model in conftest.py (8 tokens per text)."""

import pytest
from fastapi.testclient import TestClient

from embedding_service import validation
from embedding_service.schemas import MAX_CHARACTERS, MAX_TEXTS

REQUEST = {"model": "multilingual-e5-large", "input_type": "query"}


def post(client: TestClient, texts: list[str], **fields) -> dict:
    """Post texts, expect a 422, and return its errors."""
    response = client.post("/v1/embed", json=REQUEST | {"texts": texts} | fields)
    assert response.status_code == 422, response.text
    return response.json()["errors"]


def test_texts_must_not_be_empty(client: TestClient) -> None:
    """An empty `texts` list gets a 422."""
    assert post(client, [])[0]["pointer"] == "#/texts"


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_text_is_rejected(client: TestClient, text: str) -> None:
    """The error points at the blank text by its index."""
    error = post(client, ["fine", text])[0]

    assert (error["pointer"], error["type"]) == ("#/texts/1", "empty_text")


def test_too_many_texts_are_rejected(client: TestClient) -> None:
    """More than MAX_TEXTS texts get a 422."""
    assert post(client, ["a"] * (MAX_TEXTS + 1))[0]["pointer"] == "#/texts"


def test_too_many_characters_are_rejected(client: TestClient) -> None:
    """More than MAX_CHARACTERS characters in total get a 422."""
    assert "characters" in post(client, ["a" * (MAX_CHARACTERS + 1)])[0]["detail"]


@pytest.mark.parametrize("text", ["query: Hvad er hovedstaden?", "passage: København"])
def test_text_with_a_model_prefix_is_rejected(client: TestClient, text: str) -> None:
    """A text that starts with `query: ` or `passage: ` gets a 422."""
    error = post(client, [text])[0]

    assert error["pointer"] == "#/texts/0"
    assert error["type"] == "prefix_included"


def test_text_over_the_token_limit_is_rejected_by_default(client: TestClient) -> None:
    """Nine words plus the prefix is ten tokens; the fake model takes eight."""
    error = post(client, ["one two three four five six seven eight nine"])[0]

    assert error["type"] == "text_too_long"
    assert '"truncate": true' in error["detail"]


def test_truncate_embeds_a_long_text_and_counts_only_what_was_embedded(
    client: TestClient,
) -> None:
    """With `truncate`, a ten-token text is embedded and `usage` counts the eight kept."""
    text = "one two three four five six seven eight nine"

    response = client.post("/v1/embed", json=REQUEST | {"texts": [text], "truncate": True})

    assert response.status_code == 200
    assert response.json()["usage"] == {"total_tokens": 8}


def test_too_many_tokens_per_request_are_rejected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three texts of three tokens each, against a budget of eight."""
    monkeypatch.setattr(validation, "MAX_TOKENS", 8)

    error = post(client, ["a b", "c d", "e f"])[0]

    assert error["pointer"] == "#/texts"
    assert error["type"] == "too_many_tokens"


def test_every_problem_with_a_text_is_reported_at_once(client: TestClient) -> None:
    """One 422 lists the errors for every text: prefix, empty and too long."""
    errors = post(client, ["query: a", "", "one two three four five six seven eight nine"])

    assert [(error["pointer"], error["type"]) for error in errors] == [
        ("#/texts/0", "prefix_included"),
        ("#/texts/1", "empty_text"),
        ("#/texts/2", "text_too_long"),
    ]
