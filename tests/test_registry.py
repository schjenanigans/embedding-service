"""Tests for the model registry."""

import re
from typing import get_args

import pytest

from embedding_service.registry import MODELS, InputType


@pytest.mark.parametrize("name", MODELS)
def test_model_has_a_prefix_for_every_input_type(name: str) -> None:
    """A missing prefix would make sentence-transformers embed without one, silently."""
    assert set(MODELS[name].prompts) == set(get_args(InputType))


@pytest.mark.parametrize("name", MODELS)
def test_model_revision_is_a_pinned_commit(name: str) -> None:
    """A branch name like "main" could change the weights, and so the vectors, under us."""
    assert re.fullmatch(r"[0-9a-f]{40}", MODELS[name].revision)
