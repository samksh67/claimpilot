"""Tests for the intake agent, driven by three claims from the eval set.

The three were picked because each exercises a different path through the node:

* **CP-EVAL-001** — a complete, well-documented rear-end collision. The happy path.
* **CP-EVAL-013** — a claim with two prior claims attached, which must survive intake
  untouched because the fraud agent's duplicate check is the only thing that reads them.
* **CP-EVAL-029** — a claimant who could not upload photographs and is unsure of the date.
  Missing photos must degrade, not block.

Every test injects `StubAnthropic`, so the suite runs offline and the assertions are about
this node's logic rather than the model's judgement.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from agents.intake import TOOL_NAME, run_intake
from schemas import ClaimSubmission, EvalCase, EvalDataset, PerilType, PolicyForm
from tests.conftest import StubAnthropic

# Canned extractions, written to match what each narrative actually supports.
EXTRACTIONS: dict[str, dict] = {
    "CP-EVAL-001": {
        "peril_claimed": "collision",
        "third_party_involved": True,
        "injuries_reported": False,
        "incident_location": "Ellery Avenue at 14th Street, Brightwater, OH",
        "vehicle_year": 2021,
        "vehicle_make": "Toyota",
        "vehicle_model": "Camry",
        "extracted_facts": [
            "The insured was stopped at a red light when a pickup struck the rear of the car.",
            "The other driver admitted fault at the scene.",
            "The third party's insurer has written accepting liability.",
            "The rear bumper is cracked and pushed in on the left side.",
            "The trunk lid still closes normally.",
        ],
        "blocking_questions": [],
    },
    "CP-EVAL-013": {
        "peril_claimed": "collision",
        "third_party_involved": False,
        "injuries_reported": False,
        "incident_location": "Anchor Row parking garage",
        "vehicle_year": None,
        "vehicle_make": None,
        "vehicle_model": None,
        "extracted_facts": [
            "The insured reports being struck while parked in the Anchor Row garage.",
            "No note was left by the other party.",
            "The bumper cover is cracked in the same place as a previous loss.",
        ],
        "blocking_questions": [],
    },
    "CP-EVAL-029": {
        "peril_claimed": "collision",
        "third_party_involved": None,
        "injuries_reported": None,
        "incident_location": "a car park",
        "vehicle_year": None,
        "vehicle_make": None,
        "vehicle_model": None,
        "extracted_facts": [
            "The insured found a large dent on the driver's side after parking in a car park.",
            "The insured does not know what caused the damage or exactly when it happened.",
            "The insured was unable to upload photographs.",
        ],
        "blocking_questions": [],
    },
}


def stub_for(case_id: str, **overrides) -> StubAnthropic:  # type: ignore[no-untyped-def]
    """A stub client returning the canned extraction for one eval case."""
    return StubAnthropic({**EXTRACTIONS[case_id], **overrides})


@pytest.fixture
def case(request: pytest.FixtureRequest, dataset: EvalDataset) -> EvalCase:
    """One eval case, selected by id."""
    return dataset.by_id(request.param)


# --------------------------------------------------------------------------------------
# The happy path
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_a_complete_submission_becomes_a_validated_claim(case: EvalCase) -> None:
    result = run_intake(case.to_submission(), client=stub_for(case.id), claim_id="CP-TEST-001")

    assert result.complete
    assert result.follow_up_questions == []
    claim = result.claim
    assert claim is not None
    assert claim.claim_id == "CP-TEST-001"
    assert claim.policy_number == case.policy_number
    assert claim.policy_form is PolicyForm.STANDARD
    assert claim.claimant_name == case.claimant_name
    assert claim.claim_date == case.claim_date
    assert claim.reported_date == case.reported_date
    assert claim.peril_claimed is PerilType.COLLISION
    assert claim.third_party_involved is True
    assert claim.injuries_reported is False
    assert claim.police_report_number == case.police_report_number
    assert claim.has_photos
    assert len(claim.photo_paths) == 3
    assert len(claim.extracted_facts) == 5
    assert result.notes is None


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_the_policy_form_is_derived_from_the_policy_number(case: EvalCase) -> None:
    """No lookup table and no model call: the form is encoded in the number itself."""
    result = run_intake(case.to_submission(), client=stub_for(case.id))

    assert result.claim is not None
    assert result.claim.policy_form is case.policy_form


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_policy_dates_reach_the_claim(case: EvalCase) -> None:
    """The fraud agent measures inception proximity, so the start date has to survive."""
    result = run_intake(case.to_submission(), client=stub_for(case.id))

    assert result.claim is not None
    assert result.claim.policy_start_date == case.policy_start_date
    assert result.claim.days_since_policy_start == (case.claim_date - case.policy_start_date).days
    assert result.claim.days_to_report == (case.reported_date - case.claim_date).days


@pytest.mark.parametrize("case", ["CP-EVAL-013"], indirect=True)
def test_prior_claims_survive_intake_intact(case: EvalCase) -> None:
    """Intake must not summarise or drop the claim history the fraud agent reads."""
    result = run_intake(case.to_submission(), client=stub_for(case.id))

    assert result.claim is not None
    assert len(result.claim.prior_claims) == 2
    assert [prior.claim_id for prior in result.claim.prior_claims] == [
        prior.claim_id for prior in case.prior_claims
    ]


@pytest.mark.parametrize("case", ["CP-EVAL-029"], indirect=True)
def test_missing_photographs_degrade_rather_than_block(case: EvalCase) -> None:
    """A claimant who cannot upload photos still gets a claim opened."""
    submission = case.to_submission()
    assert submission.photo_paths == []

    result = run_intake(submission, client=stub_for(case.id))

    assert result.complete
    claim = result.claim
    assert claim is not None
    assert claim.has_photos is False
    assert result.notes is not None
    assert "photograph" in result.notes.lower()


# --------------------------------------------------------------------------------------
# Follow-up questions
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_missing_required_fields_produce_questions_not_a_claim(case: EvalCase) -> None:
    submission = case.to_submission().model_copy(
        update={"claimant_name": None, "claim_date": None}
    )

    result = run_intake(submission, client=stub_for(case.id))

    assert result.complete is False
    assert result.claim is None
    assert set(result.missing_fields) == {"claimant_name", "claim_date"}
    assert len(result.follow_up_questions) == 2
    assert any("full name" in question for question in result.follow_up_questions)
    assert any("what date" in question.lower() for question in result.follow_up_questions)


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_a_vague_narrative_blocks_on_the_models_questions(case: EvalCase) -> None:
    """The model can stop intake when the account does not describe an identifiable loss."""
    client = stub_for(
        case.id,
        peril_claimed="unknown",
        blocking_questions=["What actually happened to the vehicle?"],
    )

    result = run_intake(case.to_submission(), client=client)

    assert result.complete is False
    assert result.missing_fields == []
    assert result.follow_up_questions == ["What actually happened to the vehicle?"]


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_contradictory_dates_become_a_question(case: EvalCase) -> None:
    """A loss dated before inception is a question for the claimant, never a crash."""
    submission = case.to_submission().model_copy(
        update={"claim_date": case.policy_start_date - timedelta(days=1)}
    )

    result = run_intake(submission, client=stub_for(case.id))

    assert result.complete is False
    assert result.claim is None
    assert "claim_date" in result.missing_fields
    assert "outside the policy period" in result.follow_up_questions[0]


# --------------------------------------------------------------------------------------
# Defaults and merging
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_report_date_defaults_to_when_the_submission_reached_us(case: EvalCase) -> None:
    """We know when it arrived, so this is a recorded fact rather than a guess."""
    arrived = datetime(2026, 2, 2, 9, 30, tzinfo=None).astimezone()
    submission = case.to_submission().model_copy(
        update={"reported_date": None, "submitted_at": arrived}
    )

    result = run_intake(submission, client=stub_for(case.id))

    assert result.claim is not None
    assert result.claim.reported_date == arrived.date()


@pytest.mark.parametrize("case", ["CP-EVAL-013"], indirect=True)
def test_the_narrative_fills_vehicle_gaps_but_never_overwrites_the_form(case: EvalCase) -> None:
    submission = case.to_submission()
    client = stub_for(case.id, vehicle_year=1999, vehicle_make="Wrong", vehicle_model="Guess")

    result = run_intake(submission, client=client)

    assert result.claim is not None
    assert result.claim.vehicle.make == submission.vehicle.make
    assert result.claim.vehicle.year == submission.vehicle.year


def test_a_blank_vehicle_is_filled_from_the_narrative(dataset: EvalDataset) -> None:
    case = dataset.by_id("CP-EVAL-001")
    submission = case.to_submission().model_copy(update={"vehicle": type(case.vehicle)()})

    result = run_intake(submission, client=stub_for(case.id))

    assert result.claim is not None
    assert result.claim.vehicle.make == "Toyota"
    assert result.claim.vehicle.year == 2021


def test_generated_claim_ids_are_dated_and_unique(dataset: EvalDataset) -> None:
    case = dataset.by_id("CP-EVAL-001")
    submission = case.to_submission()

    first = run_intake(submission, client=stub_for(case.id)).claim
    second = run_intake(submission, client=stub_for(case.id)).claim

    assert first is not None and second is not None
    assert first.claim_id.startswith(f"CP-{case.claim_date:%Y%m%d}-")
    assert first.claim_id != second.claim_id


# --------------------------------------------------------------------------------------
# The model call itself
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_the_prompt_carries_the_narrative_and_forces_the_tool(case: EvalCase) -> None:
    client = stub_for(case.id)

    run_intake(case.to_submission(), client=client, model="claude-test")

    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "claude-test"
    assert call["tool_choice"] == {"type": "tool", "name": TOOL_NAME}
    assert [tool["name"] for tool in call["tools"]] == [TOOL_NAME]

    prompt = call["messages"][0]["content"]
    assert case.description[:60] in prompt
    assert case.photo_descriptions[0] in prompt
    assert case.policy_number in prompt


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_an_api_failure_degrades_to_a_deterministic_claim(case: EvalCase) -> None:
    """A model outage must not lose a claim; it loses only the narrative extraction."""
    client = StubAnthropic({}, error=RuntimeError("connection reset"))

    result = run_intake(case.to_submission(), client=client)

    assert result.complete
    claim = result.claim
    assert claim is not None
    assert claim.peril_claimed is PerilType.UNKNOWN
    assert claim.extracted_facts == []
    assert claim.claimant_name == case.claimant_name
    assert result.notes is not None
    assert "extraction failed" in result.notes
    assert len(client.calls) == 2, "the call is retried once before degrading"


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_malformed_tool_input_degrades_the_same_way(case: EvalCase) -> None:
    """Strict schemas mean a hallucinated peril is caught here, not three nodes later."""
    client = stub_for(case.id, peril_claimed="act-of-god")

    result = run_intake(case.to_submission(), client=client)

    assert result.complete
    assert result.claim is not None
    assert result.claim.peril_claimed is PerilType.UNKNOWN
    assert result.notes is not None and "extraction failed" in result.notes


@pytest.mark.parametrize("case", ["CP-EVAL-001"], indirect=True)
def test_a_response_without_the_tool_call_degrades(case: EvalCase) -> None:
    client = StubAnthropic(None)

    result = run_intake(case.to_submission(), client=client)

    assert result.complete
    assert result.claim is not None
    assert result.claim.peril_claimed is PerilType.UNKNOWN


def test_a_submission_with_no_photos_and_no_extraction_still_notes_both(
    dataset: EvalDataset,
) -> None:
    case = dataset.by_id("CP-EVAL-029")
    client = StubAnthropic({}, error=RuntimeError("timeout"))

    result = run_intake(case.to_submission(), client=client)

    assert result.notes is not None
    assert "extraction failed" in result.notes
    assert "photograph" in result.notes.lower()


def test_intake_accepts_a_bare_submission(dataset: EvalDataset) -> None:
    """The minimum a submission can carry is a policy number and a description."""
    submission = ClaimSubmission(
        policy_number="MMA-PRM-610933",
        description="A tree branch fell on the bonnet during a storm last night.",
    )

    result = run_intake(submission, client=StubAnthropic(None))

    assert result.complete is False
    assert set(result.missing_fields) == {"claimant_name", "claim_date"}


def test_a_named_claimant_with_a_date_needs_nothing_else(dataset: EvalDataset) -> None:
    submission = ClaimSubmission(
        policy_number="MMA-PRM-610933",
        description="A tree branch fell on the bonnet during a storm last night.",
        claimant_name="Rae Halloran",
        claim_date=date(2026, 3, 4),
    )
    client = StubAnthropic(
        {
            "peril_claimed": "comprehensive",
            "extracted_facts": ["A falling tree branch struck the bonnet during a storm."],
            "blocking_questions": [],
        }
    )

    result = run_intake(submission, client=client)

    assert result.complete
    assert result.claim is not None
    assert result.claim.peril_claimed is PerilType.COMPREHENSIVE
    assert result.claim.policy_form is PolicyForm.PREMIUM
