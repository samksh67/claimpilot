"""Tests for the Streamlit app's service layer.

The screen itself is not tested here — a browser rendering is not what breaks. What breaks
is the layer between the form and the graph: photographs written to the wrong place,
captions that no longer line up with their paths, declarations JSON accepted when it is not
an object, and the streamed run losing a node. Those are all ordinary functions in
`ui/services.py`, and this is what holds them.

The streaming test drives the same offline stand-ins as the graph and API tests, so all
three front doors are exercised against one scripted pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.adjudicator import TOOL_NAME as ADJUDICATOR_TOOL
from claims_history import ClaimsHistory
from graph import ADJUDICATE, DAMAGE, FRAUD, INTAKE, POLICY, REVIEW_QUEUE
from schemas import EvalDataset
from tests.conftest import ScriptedAnthropic, deps_for, script, submission_for
from ui import render, services


class FakeUpload:
    """A stand-in for Streamlit's `UploadedFile`."""

    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        """The file's bytes, as the uploader hands them over."""
        return self._payload


# --------------------------------------------------------------------------------------
# Photographs
# --------------------------------------------------------------------------------------


def test_uploads_are_written_in_order_under_one_directory(tmp_path: Path) -> None:
    paths = services.save_uploaded_photos(
        [FakeUpload("front.jpg", b"\xff\xd8front"), FakeUpload("rear.png", b"\x89PNGrear")],
        root=tmp_path,
    )

    assert [Path(path).read_bytes() for path in paths] == [b"\xff\xd8front", b"\x89PNGrear"]
    assert [Path(path).name for path in paths] == ["01_front.jpg", "02_rear.png"]
    assert len({Path(path).parent for path in paths}) == 1


def test_an_upload_cannot_escape_its_directory(tmp_path: Path) -> None:
    """A filename carrying a path is stripped down to its last segment."""
    (path,) = services.save_uploaded_photos(
        [FakeUpload("../../etc/passwd", b"nope")], root=tmp_path
    )

    assert Path(path).name == "01_passwd"
    assert tmp_path in Path(path).parents


def test_no_uploads_writes_nothing(tmp_path: Path) -> None:
    assert services.save_uploaded_photos([], root=tmp_path) == []
    assert list(tmp_path.iterdir()) == []


def test_uploaded_paths_win_over_a_samples_paths() -> None:
    paths, captions = services.build_photo_fields(
        ["/tmp/upload/01_front.jpg"], "front corner", fallback_paths=["data/photos/sample.jpg"]
    )

    assert paths == ["/tmp/upload/01_front.jpg"]
    assert captions == ["front corner"]


def test_a_samples_paths_are_used_when_nothing_was_uploaded() -> None:
    paths, captions = services.build_photo_fields(
        [], "", fallback_paths=["data/photos/CP-EVAL-001/rear_bumper_01.jpg"]
    )

    assert paths == ["data/photos/CP-EVAL-001/rear_bumper_01.jpg"]
    assert captions == []


def test_captions_alone_get_placeholder_paths() -> None:
    """A claim can be run with no images at all — the captions carry the evidence."""
    paths, captions = services.build_photo_fields([], "dented door\ncracked mirror")

    assert len(paths) == 2
    assert captions == ["dented door", "cracked mirror"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("one\ntwo\nthree", ["one", "two"]),  # more captions than photographs: truncated
        ("only one", ["only one", ""]),  # fewer: padded, because the schema pairs them
        ("  \n\n", []),  # blank lines are not captions
    ],
)
def test_captions_are_matched_to_the_photograph_count(raw: str, expected: list[str]) -> None:
    paths, captions = services.build_photo_fields(["a.jpg", "b.jpg"], raw)

    assert paths == ["a.jpg", "b.jpg"]
    assert captions == expected


# --------------------------------------------------------------------------------------
# Declarations context
# --------------------------------------------------------------------------------------


def test_blank_declarations_context_is_an_empty_object() -> None:
    assert services.parse_policy_context("   \n ") == {}


def test_declarations_context_round_trips() -> None:
    context = {"named_operators": ["A. Okonjo"], "rideshare_endorsement": False}

    assert services.parse_policy_context(services.dump_policy_context(context)) == context


@pytest.mark.parametrize("raw", ["{not json}", '["a", "list"]', '"a string"'])
def test_bad_declarations_context_is_rejected(raw: str) -> None:
    with pytest.raises(ValueError):
        services.parse_policy_context(raw)


# --------------------------------------------------------------------------------------
# Streaming a run
# --------------------------------------------------------------------------------------


def test_every_node_reports_once_and_in_order(
    dataset: EvalDataset, collection: Any, history: ClaimsHistory
) -> None:
    """The pipeline strip is drawn from these events, so their order is the screen's order."""
    deps = deps_for(ScriptedAnthropic(script()), collection, history)
    events = list(services.stream_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps))

    assert [event.node for event in events] == [INTAKE, POLICY, DAMAGE, FRAUD, ADJUDICATE]
    assert events[-1].state.decision is not None
    # Each event carries the state as it stood, so a step drawn mid-run shows only what had
    # been written by then.
    assert events[0].state.policy_check is None
    assert events[1].state.policy_check is not None


def test_an_escalated_run_reaches_the_review_queue_step(
    dataset: EvalDataset, collection: Any, history: ClaimsHistory
) -> None:
    scripted = ScriptedAnthropic(
        script(
            **{
                ADJUDICATOR_TOOL: {
                    "justification": "The estimate is large enough to want a second pair of eyes."
                }
            }
        )
    )
    deps = deps_for(scripted, collection, history)
    # CP-EVAL-023 is one of the eval set's escalation cases.
    events = list(services.stream_claim(submission_for(dataset, "CP-EVAL-023"), deps=deps))
    final = events[-1].state

    assert events[-1].node == REVIEW_QUEUE
    assert final.decision is not None
    assert [item.claim_id for item in history.pending_reviews()] == [final.decision.claim_id]


def test_a_finished_run_can_be_redrawn_from_its_state(
    dataset: EvalDataset, collection: Any, history: ClaimsHistory
) -> None:
    """`node_ran` is what redraws the strip after a rerun, without keeping the events."""
    deps = deps_for(ScriptedAnthropic(script()), collection, history)
    events = list(services.stream_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps))
    final = events[-1].state
    ran = [step.node for step in services.PIPELINE_STEPS if services.node_ran(step.node, final)]

    assert ran == [event.node for event in events]


def test_the_steps_on_screen_are_the_graphs_nodes() -> None:
    """A node added to the graph without a step here would run invisibly."""
    assert [step.node for step in services.PIPELINE_STEPS] == [
        INTAKE,
        POLICY,
        DAMAGE,
        FRAUD,
        ADJUDICATE,
        REVIEW_QUEUE,
    ]


# --------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------


def test_dollar_amounts_survive_streamlits_markdown() -> None:
    """A justification's money is escaped, so `$500 ... $4,200` is not read as LaTeX."""
    assert render.plain("a $500 deductible against a $4,200 estimate") == (
        r"a \$500 deductible against a \$4,200 estimate"
    )


def test_text_without_money_is_left_alone() -> None:
    """Escaping touches dollar signs and nothing else."""
    assert render.plain("Denied under **Exclusion 4(b)** — racing.") == (
        "Denied under **Exclusion 4(b)** — racing."
    )
