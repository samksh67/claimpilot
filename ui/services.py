"""Everything the Streamlit app needs from the rest of ClaimPilot.

The app renders; this module talks to the pipeline. Keeping them apart means `app.py`
reads as a description of the screen, and the parts worth testing — turning a form into a
`ClaimSubmission`, writing uploads to disk, streaming a run — are ordinary functions that
do not need a browser.

**Why the UI runs the graph in-process rather than calling the API.** `POST /claims` is one
blocking call that answers when the whole pipeline is finished, which is the right shape
for a programmatic caller and the wrong shape for a screen that is supposed to show the
agents working. `graph.stream()` hands back each node's writes as they happen, so the UI
can fill a step in the moment its agent finishes. Both surfaces sit on the same `run_claim`
plumbing and the same SQLite store, so a claim escalated from the form shows up in the API's
review queue and the other way round.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import streamlit as st

from agents.tracing import flush_traces, trace_run
from claims_history import ClaimsHistory
from config import ROOT_DIR, get_settings
from graph import (
    ADJUDICATE,
    DAMAGE,
    FRAUD,
    INTAKE,
    POLICY,
    REVIEW_QUEUE,
    GraphDeps,
    build_graph,
    initial_state,
)
from schemas import ClaimState, ClaimSubmission, DecisionOutcome, EvalCase, EvalDataset

# Uploaded photographs land here. Gitignored, and regenerable — nothing in the pipeline
# reads them back after the run that produced them.
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
DATASET_PATH = ROOT_DIR / "evals" / "dataset.json"


# --------------------------------------------------------------------------------------
# The pipeline, as the screen describes it
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PipelineStep:
    """One node of the graph, named for a human.

    Attributes:
        node: The node name the graph streams under.
        label: What the step is called on screen.
        blurb: One line on what the agent does, shown while the step is still pending.
        conditional: True for a step the graph only reaches on some runs — the review
            queue, which an approved claim never touches.
    """

    node: str
    label: str
    blurb: str
    conditional: bool = False


PIPELINE_STEPS: tuple[PipelineStep, ...] = (
    PipelineStep(INTAKE, "Intake", "Parse the submission into a validated claim."),
    PipelineStep(POLICY, "Policy verification", "Retrieve the clauses and rule on cover."),
    PipelineStep(DAMAGE, "Damage assessment", "Read the photographs and price the repair."),
    PipelineStep(FRAUD, "Fraud signals", "Score the claim against the rules and the photographs."),
    PipelineStep(ADJUDICATE, "Adjudication", "Decide, estimate the payout, justify both."),
    PipelineStep(
        REVIEW_QUEUE,
        "Human review queue",
        "Escalated claims only — put the file in front of an adjuster.",
        conditional=True,
    ),
)


@dataclass(frozen=True)
class NodeEvent:
    """One node finishing, with the state as it stands afterwards.

    Attributes:
        node: The node that just ran.
        wrote: The state fields it wrote, which is what the trace records too.
        state: The whole run state after the write.
    """

    node: str
    wrote: tuple[str, ...]
    state: ClaimState


# --------------------------------------------------------------------------------------
# Services, opened once per process
# --------------------------------------------------------------------------------------


class PipelineUnavailable(RuntimeError):
    """The pipeline could not be built — almost always a missing key or policy index."""


@st.cache_resource(show_spinner=False)
def get_history() -> ClaimsHistory:
    """The claims database, shared by every session this process serves.

    One `ClaimsHistory` is safe across Streamlit's script-run threads for the same reason
    it is safe across FastAPI's thread pool: `check_same_thread=False` plus a lock.
    """
    return ClaimsHistory()


@st.cache_resource(show_spinner=False)
def get_deps() -> GraphDeps:
    """Build the services the graph nodes talk to.

    Built on first use rather than at import, so the app still loads — and can say what is
    wrong — on a machine with no API key.

    Returns:
        The dependencies, sharing this process's claims database.

    Raises:
        PipelineUnavailable: If the Anthropic client or the policy index cannot be opened.
    """
    from agents.llm import default_client
    from policy_store import get_collection

    try:
        return GraphDeps(
            client=default_client(),
            collection=get_collection(),
            history=get_history(),
        )
    except Exception as error:  # noqa: BLE001 - shown to the user, not swallowed
        raise PipelineUnavailable(str(error)) from error


@dataclass(frozen=True)
class Readiness:
    """Whether this deployment can actually run a claim.

    Attributes:
        api_key_set: Whether `ANTHROPIC_API_KEY` is configured.
        policy_clauses: How many clause chunks the Chroma index holds.
        problem: Why the index could not be read, when it could not be.
    """

    api_key_set: bool
    policy_clauses: int
    problem: str | None = None

    @property
    def ready(self) -> bool:
        """True when a claim submitted now would reach a decision."""
        return self.api_key_set and self.policy_clauses > 0

    @property
    def blockers(self) -> list[str]:
        """The configuration problems standing in the way, in plain language."""
        problems: list[str] = []
        if not self.api_key_set:
            problems.append(
                "`ANTHROPIC_API_KEY` is not set. Add it to `.env` locally, or to the "
                "deployment's secrets."
            )
        if self.problem is not None:
            problems.append(f"The policy index could not be opened: {self.problem}")
        elif not self.policy_clauses:
            problems.append(
                "The policy index is empty. Run `python policy_store.py` to chunk the four "
                "synthetic policy documents into ChromaDB."
            )
        return problems


@st.cache_data(ttl=30, show_spinner=False)
def check_readiness() -> Readiness:
    """Report whether the key and the policy index are in place.

    Cached briefly so a rerun of the script does not reopen Chroma on every keystroke.

    Returns:
        What is configured and what is missing.
    """
    from policy_store import get_collection

    api_key_set = get_settings().anthropic_api_key is not None
    try:
        clauses = get_collection().count()
    except Exception as error:  # noqa: BLE001 - reported on screen
        return Readiness(api_key_set=api_key_set, policy_clauses=0, problem=str(error))
    return Readiness(api_key_set=api_key_set, policy_clauses=clauses)


# --------------------------------------------------------------------------------------
# Running a claim
# --------------------------------------------------------------------------------------


def stream_claim(
    submission: ClaimSubmission,
    *,
    deps: GraphDeps,
    run_id: str | None = None,
) -> Iterator[NodeEvent]:
    """Run one claim through the graph, yielding after every node.

    The whole run is one trace, exactly as `run_claim` does it — a claim submitted from the
    form is as traceable as one submitted over HTTP.

    Args:
        submission: The claim to run.
        deps: The services the nodes talk to.
        run_id: A run id to use. Defaults to a generated `ui-…` one.

    Yields:
        One `NodeEvent` per node, in the order the graph ran them.
    """
    graph = build_graph(deps)
    state = initial_state(submission, run_id=run_id or f"ui-{uuid.uuid4().hex[:8]}")

    try:
        with trace_run(
            run_id=state.run_id,
            metadata={"policy_number": submission.policy_number, "source": "streamlit"},
            input=submission.model_dump(mode="json"),
        ) as span:
            for update in graph.stream(state, stream_mode="updates"):
                for node, changes in update.items():
                    # A node that wrote nothing — the review queue is one — reports None.
                    changes = changes or {}
                    state = ClaimState.model_validate({**state.model_dump(), **changes})
                    yield NodeEvent(node=node, wrote=tuple(changes), state=state)

            span.record_output(
                state.decision.model_dump(mode="json")
                if state.decision is not None
                else {"follow_up_questions": state.follow_up_questions, "errors": state.errors}
            )
    finally:
        flush_traces()


# --------------------------------------------------------------------------------------
# Photographs
# --------------------------------------------------------------------------------------


class UploadedPhoto(Protocol):
    """The slice of Streamlit's `UploadedFile` this module uses."""

    @property
    def name(self) -> str: ...

    def getvalue(self) -> bytes: ...


def save_uploaded_photos(files: Sequence[UploadedPhoto], *, root: Path | None = None) -> list[str]:
    """Write uploaded photographs to disk and return their paths.

    The damage agent reads photographs from the filesystem, because that is how they arrive
    in every other entry point — the eval harness, the API, the demo scripts. Writing the
    browser's bytes out to a per-submission directory keeps that one code path rather than
    growing a second, in-memory one just for the UI.

    Args:
        files: Whatever the file uploader returned.
        root: Where to write. Defaults to `data/uploads/`.

    Returns:
        One absolute path per file, in upload order.
    """
    if not files:
        return []

    target = (root or UPLOAD_DIR) / f"upload-{uuid.uuid4().hex[:8]}"
    target.mkdir(parents=True, exist_ok=True)

    paths: list[str] = []
    for index, file in enumerate(files, start=1):
        # `Path(...).name` strips any directory the browser sent with the filename.
        stem = Path(file.name).name or f"photo_{index}"
        destination = target / f"{index:02d}_{stem}"
        destination.write_bytes(file.getvalue())
        paths.append(str(destination))
    return paths


# --------------------------------------------------------------------------------------
# Sample claims
# --------------------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def sample_claims() -> dict[str, EvalCase]:
    """The eval set, keyed by case id, for pre-filling the form.

    These are the same thirty claims `evals/run_evals.py` scores against ground truth, so a
    demonstration from the form is a demonstration of a case whose right answer is known.

    Returns:
        Case id to case, or an empty mapping if the dataset is not on disk.
    """
    if not DATASET_PATH.exists():
        return {}
    dataset = EvalDataset.model_validate_json(DATASET_PATH.read_text(encoding="utf-8"))
    return {case.id: case for case in dataset.claims}


def sample_label(case: EvalCase) -> str:
    """A one-line description of a sample claim, for the picker."""
    tricky = " · tricky" if case.tricky else ""
    return f"{case.id} — {case.bucket.value}{tricky} — {case.description[:60]}…"


# --------------------------------------------------------------------------------------
# Form input
# --------------------------------------------------------------------------------------


def blank_state(submission: ClaimSubmission) -> ClaimState:
    """A state with nothing filled in, for drawing the pipeline before the run starts."""
    return initial_state(submission, run_id="pending")


# What each node writes, so a finished run can be redrawn without keeping its events.
_NODE_OUTPUT: dict[str, str] = {
    INTAKE: "claim",
    POLICY: "policy_check",
    DAMAGE: "damage_report",
    FRAUD: "fraud_report",
    ADJUDICATE: "decision",
}


def node_ran(node: str, state: ClaimState) -> bool:
    """Whether a node ran, judged from what it would have left on the state.

    Args:
        node: The node name.
        state: A finished run's state.

    Returns:
        True if that node's output is present.
    """
    if node == REVIEW_QUEUE:
        # The same test `route_after_adjudication` makes.
        return state.decision is not None and state.decision.decision is DecisionOutcome.ESCALATE
    if node == INTAKE:
        return state.claim is not None or bool(state.follow_up_questions)
    field = _NODE_OUTPUT.get(node)
    return field is not None and getattr(state, field) is not None


def dump_policy_context(context: dict[str, Any]) -> str:
    """Render declarations context back into the JSON the form's textarea shows."""
    return json.dumps(context, indent=2, default=str) if context else ""


def parse_policy_context(raw: str) -> dict[str, Any]:
    """Parse the declarations-context JSON the advanced panel accepts.

    Args:
        raw: The textarea's contents. Blank means no context.

    Returns:
        The parsed object.

    Raises:
        ValueError: If it is not valid JSON, or is not a JSON object.
    """
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"declarations context is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError('declarations context must be a JSON object, e.g. {"key": "value"}')
    return parsed


def build_photo_fields(
    uploaded_paths: Sequence[str],
    captions_raw: str,
    *,
    fallback_paths: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Work out the `photo_paths` and `photo_descriptions` a submission should carry.

    Three cases, and the third is the interesting one:

    * Files were uploaded — their paths win, and the captions box annotates them.
    * Nothing was uploaded but a sample claim supplied paths — those pass through, missing
      files and all. The damage agent reads a missing photograph as unreadable evidence and
      falls back to the caption, which is exactly how the eval set works.
    * Nothing was uploaded and captions were written anyway — each caption gets a
      placeholder path so it still reaches the agent. This is how the app demonstrates a
      claim end to end on a machine with no photographs on it.

    The schema requires captions to be empty or exactly one per path, so they are padded and
    truncated here rather than rejected at validation.

    Args:
        uploaded_paths: Paths written by `save_uploaded_photos`.
        captions_raw: The captions textarea, one caption per line.
        fallback_paths: Paths to use when nothing was uploaded, e.g. a sample claim's.

    Returns:
        The paths and the captions, the same length or the captions empty.
    """
    captions = [line.strip() for line in captions_raw.splitlines() if line.strip()]
    paths = list(uploaded_paths) or list(fallback_paths)

    if not paths and captions:
        paths = [
            f"data/photos/caption-only/photo_{index}.jpg" for index in range(1, len(captions) + 1)
        ]
    if not paths or not captions:
        return paths, []

    return paths, (captions + [""] * len(paths))[: len(paths)]
