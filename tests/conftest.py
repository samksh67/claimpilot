"""Shared fixtures and offline stand-ins for the two external services.

The suite never touches the network. Anthropic is replaced by `StubAnthropic`, which
returns canned tool-use blocks, and Chroma's default embedder is replaced by
`HashEmbeddingFunction`, so no model is downloaded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from schemas import EvalCase, EvalDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIM = 32


# --------------------------------------------------------------------------------------
# Eval data
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def dataset() -> EvalDataset:
    """The validated eval dataset."""
    return EvalDataset.load(REPO_ROOT / "evals" / "dataset.json")


@pytest.fixture
def eval_case(request: pytest.FixtureRequest, dataset: EvalDataset) -> EvalCase:
    """One eval case, selected by id through indirect parametrization."""
    return dataset.by_id(request.param)


# --------------------------------------------------------------------------------------
# Stub Anthropic client
# --------------------------------------------------------------------------------------


class StubToolUse:
    """A stand-in for an Anthropic `tool_use` content block."""

    type = "tool_use"

    def __init__(self, name: str, tool_input: dict[str, Any]) -> None:
        self.name = name
        self.input = tool_input


class StubUsage:
    """A stand-in for the token usage on a response."""

    def __init__(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class StubResponse:
    """A stand-in for an Anthropic message response."""

    def __init__(self, content: list[Any]) -> None:
        self.content = content
        self.usage = StubUsage(1200, 180)


class StubMessages:
    """The `.messages` namespace of the stub client."""

    def __init__(self, owner: StubAnthropic) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> StubResponse:
        """Record the call and return the next canned response."""
        self._owner.calls.append(kwargs)
        if self._owner.error is not None:
            raise self._owner.error
        return StubResponse(self._owner.content)


class StubAnthropic:
    """An offline stand-in for `anthropic.Anthropic`.

    Args:
        tool_input: The tool input to hand back, or None to return no tool block at all.
        tool_name: The tool name to answer under; a mismatch exercises the degradation path.
        error: An exception to raise instead of responding.
    """

    def __init__(
        self,
        tool_input: dict[str, Any] | None = None,
        *,
        tool_name: str = "record_claim_facts",
        error: Exception | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error = error
        self.content: list[Any] = (
            [StubToolUse(tool_name, tool_input)] if tool_input is not None else []
        )
        self.messages = StubMessages(self)


# --------------------------------------------------------------------------------------
# Deterministic embedding function
# --------------------------------------------------------------------------------------


class HashEmbeddingFunction(EmbeddingFunction[Documents]):
    """A deterministic bag-of-words embedding, standing in for a real model.

    It is not semantic and makes no claim to be: it exists so the ingestion tests can
    exercise Chroma's real storage, filtering, and query paths without downloading
    all-MiniLM-L6-v2 or reaching the network. Identical text always embeds identically,
    which is all the round-trip assertions need.
    """

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 - Chroma's name
        vectors: list[list[float]] = []
        for document in input:
            vector = [0.0] * self._dim
            for token in document.lower().split():
                digest = hashlib.sha1(token.encode("utf-8")).digest()
                vector[digest[0] % self._dim] += 1.0
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            vectors.append([value / norm for value in vector])
        return vectors

    @staticmethod
    def name() -> str:
        """Chroma persists this name alongside the collection."""
        return "claimpilot-test-hash"

    def get_config(self) -> dict[str, Any]:
        """Serialized configuration, required by Chroma's embedding function protocol."""
        return {"dim": self._dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> HashEmbeddingFunction:
        """Rebuild from a serialized configuration."""
        return HashEmbeddingFunction(dim=config.get("dim", EMBEDDING_DIM))


@pytest.fixture
def embedding_function() -> HashEmbeddingFunction:
    """The deterministic embedding function used by the ingestion tests."""
    return HashEmbeddingFunction()
