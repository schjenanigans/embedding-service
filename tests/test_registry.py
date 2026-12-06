"""Tests for the model registry."""

import re
from typing import get_args

import pytest

from embedding_service.registry import MODELS, InputType


@pytest.mark.parametrize("name", MODELS)
def test_model_has_a_prefix_for_every_input_type(name: str) -> None:
    """Each model has a prefix for `query` and for `document`."""
    assert set(MODELS[name].prompts) == set(get_args(InputType))


@pytest.mark.parametrize("name", MODELS)
def test_model_revision_is_a_pinned_commit(name: str) -> None:
    """Each model's revision is a full 40-character commit hash."""
    assert re.fullmatch(r"[0-9a-f]{40}", MODELS[name].revision)
