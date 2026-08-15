"""Shared fixtures and offline stand-ins for the three external services.

The suite never touches the network and writes nothing to disk. Anthropic is replaced by
`StubAnthropic` and `ScriptedAnthropic`, which return canned tool-use blocks; Chroma's
default embedder is replaced by `HashEmbeddingFunction`, so no model is downloaded; and the
claims database is opened in memory.

The pipeline-level helpers at the bottom — `script`, `deps_for`, `submission_for`, and the
`collection` and `history` fixtures — are shared by the graph tests and the API tests,
which run the same five agents behind different front doors.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from claims_history import ClaimsHistory
from graph import GraphDeps
from schemas import ClaimSubmission, EvalCase, EvalDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = REPO_ROOT / "data" / "policies"
EMBEDDING_DIM = 32


# --------------------------------------------------------------------------------------
# Tracing
# --------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _traces_go_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite off disk.

    Tracing defaults to JSON logs, which would have every test run scribbling into
    `logs/`. The tracing module's own tests opt back in with an explicit backend.
    """
    from agents import tracing

    monkeypatch.setattr(tracing, "get_tracer", tracing.NullTracer)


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


class ScriptedMessages:
    """The `.messages` namespace of the scripted client."""

    def __init__(self, owner: ScriptedAnthropic) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> StubResponse:
        """Answer with whatever was scripted for the tool this call forces."""
        self._owner.calls.append(kwargs)
        tool_name = str(kwargs.get("tool_choice", {}).get("name", ""))
        if tool_name in self._owner.errors:
            raise self._owner.errors[tool_name]
        if tool_name not in self._owner.script:
            raise AssertionError(f"no scripted answer for the {tool_name!r} tool")
        return StubResponse([StubToolUse(tool_name, self._owner.script[tool_name])])


class ScriptedAnthropic:
    """An offline stand-in that answers each agent's tool with its own canned input.

    `StubAnthropic` returns one answer to every call, which is all a single-agent test
    needs. A graph test runs five agents against one client, so this dispatches on the tool
    name the call forces.

    Args:
        script: Tool name to the tool input it should return.
        errors: Tool name to an exception to raise instead, for degradation tests.
    """

    def __init__(
        self,
        script: dict[str, dict[str, Any]],
        *,
        errors: dict[str, Exception] | None = None,
    ) -> None:
        self.script = script
        self.errors = errors or {}
        self.calls: list[dict[str, Any]] = []
        self.messages = ScriptedMessages(self)

    def tools_called(self) -> list[str]:
        """The tool names this client was asked for, in order."""
        return [str(call.get("tool_choice", {}).get("name", "")) for call in self.calls]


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


# --------------------------------------------------------------------------------------
# Pipeline fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def collection():  # type: ignore[no-untyped-def]
    """An in-memory index of all four policy forms."""
    import chromadb

    from policy_store import ingest_policies

    client = chromadb.EphemeralClient()
    collection, _ = ingest_policies(
        POLICY_DIR,
        client=client,
        collection_name="policy_clauses_test",
        embedding_function=HashEmbeddingFunction(),
    )
    return collection


@pytest.fixture
def history() -> Iterator[ClaimsHistory]:
    """A throwaway in-memory claims history."""
    with ClaimsHistory(":memory:") as store:
        yield store


def script(**overrides: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A full set of tool answers for one clean run, overridable one agent at a time.

    The five keys are the five agents' tool names, imported here rather than spelled out so
    a renamed tool breaks the fixture loudly instead of silently going unanswered.
    """
    from agents.adjudicator import TOOL_NAME as ADJUDICATOR_TOOL
    from agents.damage_assessment import TOOL_NAME as DAMAGE_TOOL
    from agents.fraud_signal import TOOL_NAME as FRAUD_TOOL
    from agents.intake import TOOL_NAME as INTAKE_TOOL
    from agents.policy_verification import TOOL_NAME as POLICY_TOOL

    base: dict[str, dict[str, Any]] = {
        INTAKE_TOOL: {
            "peril_claimed": "collision",
            "third_party_involved": True,
            "injuries_reported": False,
            "incident_location": None,
            "extracted_facts": ["A pickup rolled into the back of the insured vehicle."],
            "blocking_questions": [],
        },
        POLICY_TOOL: {
            "peril": "collision",
            "coverage_outcome": "COVERED",
            "coverage_code": "D-1",
            "granting_clauses": ["§5.2.1"],
            "exclusions": [],
            "supporting_clauses": ["§5.9.1"],
            "deductible_waived": False,
            "open_questions": [],
            "reasoning": "A rear-end impact is a collision loss under §5.2.1.",
            "confidence": 0.92,
        },
        DAMAGE_TOOL: {
            "observations": [
                {
                    "damage_type_id": "rear_bumper_cover_replace",
                    "severity": "moderate",
                    "photo_indexes": [1],
                    "evidence": "The rear bumper cover is cracked across the left half.",
                    "confidence": 0.9,
                }
            ],
            "observed_damage_areas": ["rear"],
            "overall_severity": "moderate",
            "total_loss_indicators": [],
            "inconsistencies_with_description": [],
            "unusable_photo_indexes": [],
            "summary": "A cracked rear bumper cover with the reinforcement bar bent behind it.",
            "confidence": 0.88,
        },
        FRAUD_TOOL: {
            "signals": [],
            "duplicate_claim_ids": [],
            "narrative": "Nothing about this file reads as out of the ordinary.",
            "confidence": 0.9,
        },
        ADJUDICATOR_TOOL: {
            "justification": (
                "Your claim is approved under STD-2026 §5.2.1. The rear bumper cover is "
                "replaced and the reinforcement bar behind it repaired."
            )
        },
    }
    return {**base, **overrides}


def deps_for(
    scripted: ScriptedAnthropic, collection: Any, history: ClaimsHistory | None = None
) -> GraphDeps:
    """Graph dependencies wired to the offline stand-ins."""
    return GraphDeps(client=scripted, collection=collection, history=history)


def submission_for(dataset: EvalDataset, case_id: str, **overrides: Any) -> ClaimSubmission:
    """The submission for one eval case, with fields overridable."""
    base = dataset.by_id(case_id).to_submission()
    return base.model_copy(update=overrides) if overrides else base
