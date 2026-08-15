"""Tests for the fraud signal agent.

The agent splits in two and so do these tests.

* **What Python decides** — every deterministic rule, and the scoring that turns signals
  into a number. These are the tests that matter most: the rules are what stop the score
  from being whatever the model felt like, and a silently broken date comparison would let
  a staged claim through without anything looking wrong.
* **What the model decides** — which indicators a narrative and a set of photographs
  support. Those tests inject a stub and assert on the *handling* of an answer: a model
  that names an indicator gets its points from the weight table and not from itself, a
  duplicated code is counted once, and a broken call leaves the rules standing.

The one property worth stating out loud is tested here too: no single indicator, at any
strength, can escalate a claim on its own. Every policy form says these indicators do not
establish fraud by themselves, and the weight table has to keep that promise.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from agents.fraud_signal import (
    SIGNAL_WEIGHTS,
    STRONG,
    TOOL_NAME,
    check_coverage_recently_added,
    check_duplicate_history,
    check_inception_proximity,
    check_late_report,
    check_police_report,
    gather_priors,
    points_for,
    run_rules,
    score_fraud,
    similarity,
)
from claims_history import ClaimsHistory
from config import get_settings
from policy_store import ingest_policies
from schemas import (
    AssessmentBasis,
    Claim,
    CostRange,
    DamageReport,
    EvalCase,
    EvalDataset,
    FraudSignalCode,
    PerilType,
    PriorClaim,
    Severity,
    SignalSource,
)
from tests.conftest import StubAnthropic

POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"


@pytest.fixture(scope="module")
def collection():  # type: ignore[no-untyped-def]
    """An in-memory index of all four policy forms, for the clause citations."""
    import chromadb

    from tests.conftest import HashEmbeddingFunction

    client = chromadb.EphemeralClient()
    collection, _ = ingest_policies(
        POLICY_DIR,
        client=client,
        collection_name="policy_clauses_fraud_test",
        embedding_function=HashEmbeddingFunction(),
    )
    return collection


@pytest.fixture
def history():  # type: ignore[no-untyped-def]
    """A throwaway in-memory claims history."""
    with ClaimsHistory(":memory:") as store:
        yield store


def claim_from(case: EvalCase, **overrides: Any) -> Claim:
    """The `Claim` intake would produce for an eval case, with fields overridable."""
    claim = case.to_claim()
    return claim.model_copy(update=overrides) if overrides else claim


def damage_report(**overrides: Any) -> DamageReport:
    """A plain moderate-damage report, overridable field by field."""
    base: dict[str, Any] = {
        "severity": Severity.MODERATE,
        "estimated_repair_cost": CostRange(low_usd=1200, high_usd=1800),
        "assessment_basis": AssessmentBasis.PHOTOS,
        "photos_provided": 2,
        "photos_analyzed": 2,
        "confidence": 0.85,
    }
    return DamageReport(**{**base, **overrides})


def assessment(**overrides: Any) -> dict[str, Any]:
    """A well-formed tool input from the consistency pass."""
    base: dict[str, Any] = {
        "signals": [],
        "duplicate_claim_ids": [],
        "narrative": "Nothing about this file reads as out of the ordinary.",
        "confidence": 0.9,
    }
    return {**base, **overrides}


def stub(tool_input: dict[str, Any] | None, **kwargs: Any) -> StubAnthropic:
    """A stub answering under this agent's tool name."""
    return StubAnthropic(tool_input, tool_name=TOOL_NAME, **kwargs)


# --------------------------------------------------------------------------------------
# The weight table
# --------------------------------------------------------------------------------------


def test_no_single_indicator_can_escalate_a_claim() -> None:
    """Every form says these indicators do not establish fraud on their own.

    The weight table has to keep that promise: the heaviest indicator at full strength must
    still sit at or below the escalation threshold, so it takes two to send a file to a
    human.
    """
    threshold = get_settings().max_fraud_score
    heaviest = max(points_for(code, STRONG) for code in FraudSignalCode)
    assert heaviest <= threshold, (
        f"a single indicator worth {heaviest} points would cross the {threshold} threshold "
        "alone, which is not what the policy forms say these indicators do"
    )


def test_every_signal_code_carries_a_weight() -> None:
    """A code with no weight would score as `other` and silently under-count."""
    assert set(SIGNAL_WEIGHTS) == set(FraudSignalCode)


# --------------------------------------------------------------------------------------
# Deterministic rules
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("days", "expected_points"),
    [(3, 30), (10, 21), (25, 12), (31, 0), (400, 0)],
)
def test_inception_proximity_scales_with_the_gap(
    dataset: EvalDataset, days: int, expected_points: int
) -> None:
    """A loss the week after inception is a stronger indicator than one at day 25."""
    case = dataset.by_id("CP-EVAL-001")
    claim = claim_from(
        case,
        policy_start_date=case.claim_date - timedelta(days=days),
    )
    strength, detail = check_inception_proximity(claim)

    if expected_points == 0:
        assert strength is None
        assert detail == ""
    else:
        assert strength is not None
        assert points_for(FraudSignalCode.POLICY_INCEPTION_PROXIMITY, strength) == expected_points


def test_an_unknown_inception_date_does_not_fire_the_rule(dataset: EvalDataset) -> None:
    """A missing date is a gap in the file, not evidence of anything."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"), policy_start_date=None)
    assert check_inception_proximity(claim) == (None, "")


def test_coverage_added_days_before_the_loss_fires(dataset: EvalDataset) -> None:
    """CP-EVAL-025: comprehensive added nine days before a comprehensive claim."""
    claim = claim_from(dataset.by_id("CP-EVAL-025"))
    strength, detail = check_coverage_recently_added(claim)

    assert strength is STRONG
    assert "2026-02-02" in detail
    assert "9 day(s)" in detail


def test_a_coverage_change_long_before_the_loss_does_not_fire(dataset: EvalDataset) -> None:
    """The indicator is about proximity; a change made a year ago is just a policy."""
    case = dataset.by_id("CP-EVAL-025")
    claim = claim_from(case, policy_context={"comprehensive_added_on": "2024-02-02"})
    assert check_coverage_recently_added(claim) == (None, "")


def test_a_malformed_coverage_change_date_is_ignored(dataset: EvalDataset) -> None:
    """Declarations context is free-form, so an unparseable value must not crash the rule."""
    case = dataset.by_id("CP-EVAL-025")
    claim = claim_from(case, policy_context={"comprehensive_added_on": "some time in February"})
    assert check_coverage_recently_added(claim) == (None, "")


def test_a_report_past_thirty_days_fires_the_late_rule(dataset: EvalDataset) -> None:
    """The indicator's own wording: more than thirty days after the alleged occurrence."""
    case = dataset.by_id("CP-EVAL-001")
    claim = claim_from(case, reported_date=case.claim_date + timedelta(days=45))
    strength, detail = check_late_report(claim, None)

    assert strength is not None
    assert "45 days" in detail


def test_a_prompt_report_does_not_fire_the_late_rule(dataset: EvalDataset) -> None:
    """CP-EVAL-020 reports at 27 days: late-feeling, but inside what the form asks for."""
    claim = claim_from(dataset.by_id("CP-EVAL-020"))
    assert claim.days_to_report == 27
    assert check_late_report(claim, None) == (None, "")


def test_a_missing_police_report_fires_where_the_form_requires_one(
    dataset: EvalDataset,
) -> None:
    """CP-EVAL-004: a hit-and-run on Standard, which §8.3 requires a report for."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    strength, detail = check_police_report(claim, damage_report(), None)

    assert strength is not None
    assert "§8.3" in detail


def test_a_supplied_police_report_never_fires_the_rule(dataset: EvalDataset) -> None:
    """CP-EVAL-001 filed one, so nothing is missing."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"), third_party_involved=True)
    assert check_police_report(claim, damage_report(), None) == (None, "")


def test_legacy_plus_asks_for_a_report_only_on_theft_and_vandalism(
    dataset: EvalDataset,
) -> None:
    """§6.3 attaches the requirement to theft and vandalism, not to every third party."""
    claim = claim_from(dataset.by_id("CP-EVAL-028"), third_party_involved=True)
    strength, _ = check_police_report(claim, damage_report(), None)
    assert strength is None, "a Legacy Plus collision needs no police report under §6.3"


# --------------------------------------------------------------------------------------
# Duplicate history
# --------------------------------------------------------------------------------------


def test_similarity_is_symmetric_and_bounded() -> None:
    """The comparison is a Jaccard overlap; it should behave like one."""
    left = "Rear bumper cover cracked in the parking structure"
    right = "Rear bumper cover replaced after a parking structure impact"

    assert similarity(left, right) == similarity(right, left)
    assert 0.0 < similarity(left, right) < 1.0
    assert similarity(left, left) == 1.0
    assert similarity("", left) == 0.0


def test_repeat_claims_at_the_same_shop_fire_the_duplicate_rule(dataset: EvalDataset) -> None:
    """CP-EVAL-013: a third bumper claim naming the same facility as the first two."""
    case = dataset.by_id("CP-EVAL-013")
    claim = claim_from(case)
    strength, detail, matched = check_duplicate_history(claim, list(case.prior_claims))

    assert strength is STRONG
    assert set(matched) == {"CP-HIST-0412", "CP-HIST-0559"}
    assert "Anchor Row Collision" in detail


def test_an_unrelated_prior_claim_does_not_fire_the_duplicate_rule(
    dataset: EvalDataset,
) -> None:
    """One dissimilar claim in a year is a claim, not a pattern."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    prior = PriorClaim(
        claim_id="CP-HIST-9001",
        claim_date=date(2025, 8, 3),
        description="Windshield chip repaired after a stone strike on the interstate.",
    )
    strength, _, matched = check_duplicate_history(claim, [prior])

    assert strength is None
    assert matched == []


def test_prior_claims_come_from_the_submission_and_the_database(
    dataset: EvalDataset, history: ClaimsHistory
) -> None:
    """Both are real history, and an id in both is kept once."""
    case = dataset.by_id("CP-EVAL-013")
    claim = claim_from(case)
    history.record_prior(
        claim.policy_number,
        PriorClaim(
            claim_id="CP-HIST-0777",
            claim_date=date(2025, 9, 1),
            description="Rear bumper scuffed in a car park.",
            repair_facility="Anchor Row Collision",
        ),
    )
    history.record_prior(claim.policy_number, case.prior_claims[0])

    priors = gather_priors(claim, history)
    ids = [prior.claim_id for prior in priors]

    assert len(ids) == len(set(ids)), "an id in both sources must be kept once"
    assert set(ids) == {"CP-HIST-0412", "CP-HIST-0559", "CP-HIST-0777"}
    assert [prior.claim_date for prior in priors] == sorted(
        (prior.claim_date for prior in priors), reverse=True
    )


def test_claims_outside_the_twelve_month_window_are_not_history(
    dataset: EvalDataset, history: ClaimsHistory
) -> None:
    """The indicator is written about twelve months, so older claims are not counted."""
    case = dataset.by_id("CP-EVAL-013")
    claim = claim_from(case)
    history.record_prior(
        claim.policy_number,
        PriorClaim(
            claim_id="CP-HIST-0001",
            claim_date=date(2022, 1, 5),
            description="Rear bumper cover replaced at Anchor Row Collision.",
        ),
    )
    assert "CP-HIST-0001" not in {prior.claim_id for prior in gather_priors(claim, history)}


# --------------------------------------------------------------------------------------
# Rules together
# --------------------------------------------------------------------------------------


def test_a_clean_claim_fires_nothing(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """CP-EVAL-001: a two-year-old policy, a police report, no history, matching damage."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"), third_party_involved=True)
    signals, _ = run_rules(claim, damage_report(), None, [], collection)

    assert signals == []


def test_rule_signals_cite_the_indicator_clause(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A signal that named a clause without the clause's own words is not a citation."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    signals, _ = run_rules(claim, damage_report(), None, [], collection)

    inception = next(
        signal
        for signal in signals
        if signal.code is FraudSignalCode.POLICY_INCEPTION_PROXIMITY
    )
    assert inception.clause is not None
    assert inception.clause.reference == "STD-2026 §10.3.1"
    assert "thirty" in inception.clause.quote.lower()
    assert inception.source is SignalSource.RULE


def test_the_appraisers_conflicts_are_a_floor_not_a_verdict(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """Counting free text is not arithmetic, so the rule stops at a floor.

    A real run of CP-EVAL-001 is why this test exists: the appraiser filed two entries in
    the conflicts field, the second of which ended "no conflict there". A rule that counted
    entries scored a clean claim at full weight for a conflict nobody had alleged.
    """
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    report = damage_report(
        inconsistencies_with_description=[
            "The photographs show damage more extensive than the claimant described, though "
            "consistent with the same mechanism.",
            "The trunk lid closes and aligns as the claimant said; no conflict there.",
        ]
    )
    signals, _ = run_rules(claim, report, None, [], collection)
    mismatch = next(
        signal
        for signal in signals
        if signal.code is FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH
    )
    full_weight = SIGNAL_WEIGHTS[FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH]

    assert 0 < mismatch.points < full_weight, (
        "the rule notes that the appraiser wrote something; it does not decide that the "
        "something was a conflict"
    )
    assert "weighed rather than counted" in mismatch.detail


def test_the_consistency_pass_owns_the_weight_of_a_real_mismatch(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """Where the model agrees the conflict is material, its stronger signal takes over."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"))
    report = damage_report(
        inconsistencies_with_description=[
            "The account describes a rear-end impact but no rear damage appears in any photo."
        ]
    )
    scored = score_fraud(
        claim,
        report,
        client=stub(
            assessment(
                signals=[
                    {
                        "code": "description_damage_mismatch",
                        "strength": "strong",
                        "detail": "Every photograph shows front damage on a rear-end claim.",
                    }
                ]
            )
        ),
        collection=collection,
    )
    mismatch = next(
        signal
        for signal in scored.signals
        if signal.code is FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH
    )

    assert mismatch.points == SIGNAL_WEIGHTS[FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH]


# --------------------------------------------------------------------------------------
# Scoring and the model pass
# --------------------------------------------------------------------------------------


def test_a_clean_claim_scores_zero_and_is_not_flagged(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-001"), third_party_involved=True)
    report = score_fraud(
        claim, damage_report(), client=stub(assessment()), collection=collection
    )

    assert report.risk_score == 0
    assert report.flagged is False
    assert report.signals == []


def test_two_indicators_together_cross_the_threshold(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """CP-EVAL-004: eight days after inception, with photos that contradict the account."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    damage = damage_report(
        inconsistencies_with_description=[
            "The account describes a rear-end impact but only front damage is shown.",
            "No rear damage appears in any submitted photograph.",
        ]
    )
    report = score_fraud(claim, damage, client=stub(assessment()), collection=collection)
    codes = {signal.code for signal in report.signals}

    assert FraudSignalCode.POLICY_INCEPTION_PROXIMITY in codes
    assert FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH in codes
    assert report.risk_score > get_settings().max_fraud_score
    assert report.flagged is True


def test_the_score_is_the_sum_of_its_signals(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A reader has to be able to reconstruct any score from the signal list by hand."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    report = score_fraud(
        claim,
        damage_report(),
        client=stub(
            assessment(
                signals=[
                    {
                        "code": "photo_weathering_inconsistent",
                        "strength": "moderate",
                        "detail": "Surface rust is forming along a break said to be a week old.",
                    }
                ]
            )
        ),
        collection=collection,
    )

    assert report.risk_score == min(100, sum(signal.points for signal in report.signals))


def test_the_model_cannot_set_its_own_points(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """Points come from the weight table and the strength, never from the model."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"), third_party_involved=True)
    report = score_fraud(
        claim,
        damage_report(),
        client=stub(
            assessment(
                signals=[
                    {
                        "code": "undisclosed_modification",
                        "strength": "strong",
                        "detail": "Non-factory wheels are visible that the Declarations omit.",
                    }
                ]
            )
        ),
        collection=collection,
    )
    signal = report.signals[0]

    assert signal.source is SignalSource.LLM
    assert signal.points == SIGNAL_WEIGHTS[FraudSignalCode.UNDISCLOSED_MODIFICATION]


def test_a_code_reached_twice_is_counted_once(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A rule and the model can reach the same indicator; the weight is set once."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    damage = damage_report(
        inconsistencies_with_description=["Rear impact described, front damage shown."]
    )
    report = score_fraud(
        claim,
        damage,
        client=stub(
            assessment(
                signals=[
                    {
                        "code": "description_damage_mismatch",
                        "strength": "strong",
                        "detail": "No rear damage appears anywhere in the photographs.",
                    }
                ]
            )
        ),
        collection=collection,
    )
    mismatches = [
        signal
        for signal in report.signals
        if signal.code is FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH
    ]

    assert len(mismatches) == 1
    assert mismatches[0].points == SIGNAL_WEIGHTS[FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH]
    assert "Also noted" in mismatches[0].detail


def test_a_broken_model_call_leaves_the_rules_standing(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """A transport failure must not read as a clean claim."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    report = score_fraud(
        claim,
        damage_report(),
        client=stub(None, error=RuntimeError("connection reset")),
        collection=collection,
    )

    assert report.risk_score > 0
    assert all(signal.source is SignalSource.RULE for signal in report.signals)
    assert report.confidence == 0.5
    assert "failed after" in report.narrative


def test_an_unassessed_vehicle_caps_the_confidence(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """Half the indicators are about photographs; with none read, we know less."""
    claim = claim_from(dataset.by_id("CP-EVAL-029"))
    unverified = damage_report(
        severity=Severity.UNVERIFIED,
        assessment_basis=AssessmentBasis.DESCRIPTION_ONLY,
        photos_provided=0,
        photos_analyzed=0,
        requires_human_review=True,
        escalation_reasons=["No photograph and no caption was supplied."],
        confidence=0.3,
    )
    report = score_fraud(
        claim, unverified, client=stub(assessment(confidence=0.95)), collection=collection
    )

    assert report.confidence <= 0.5
    assert "photograph" in report.narrative


def test_a_score_never_exceeds_one_hundred(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The schema caps the score; the agent must not hand it something out of range."""
    claim = claim_from(dataset.by_id("CP-EVAL-004"), third_party_involved=True)
    report = score_fraud(
        claim,
        damage_report(inconsistencies_with_description=["a", "b"]),
        client=stub(
            assessment(
                signals=[
                    {"code": code.value, "strength": "strong", "detail": f"{code.value} evidence"}
                    for code in FraudSignalCode
                ]
            )
        ),
        collection=collection,
    )

    assert report.risk_score == 100


def test_an_unknown_strength_does_not_crash_the_score(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """A model that writes 'severe' instead of 'strong' should still be scorable."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"), third_party_involved=True)
    report = score_fraud(
        claim,
        damage_report(),
        client=stub(
            assessment(
                signals=[
                    {
                        "code": "pre_existing_damage",
                        "strength": "severe",
                        "detail": "A second, older dent shows matching oxidation.",
                    }
                ]
            )
        ),
        collection=collection,
    )

    assert report.risk_score > 0


def test_the_agent_never_denies_a_claim(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A `FraudReport` has no verdict field, and that is deliberate.

    Every form says these indicators route a claim for investigation. The agent's whole
    output surface is a score, some signals, and a narrative — there is nothing on it that
    could deny anyone, whatever the score comes to.
    """
    claim = claim_from(dataset.by_id("CP-EVAL-013"))
    report = score_fraud(
        claim, damage_report(), client=stub(assessment()), collection=collection
    )

    assert not hasattr(report, "decision")
    assert set(report.model_dump()) == {
        "risk_score",
        "flagged",
        "signals",
        "duplicate_claim_ids",
        "narrative",
        "confidence",
        # Says whether the consistency pass ran, not what it concluded. The adjudicator
        # escalates on a false, which is still not this agent denying anyone.
        "consistency_pass_ran",
    }


def test_the_peril_narrows_the_legacy_plus_police_rule(dataset: EvalDataset) -> None:
    """A comprehensive Legacy Plus loss does reach §6.3; a collision does not."""
    from schemas import CoverageOutcome, PolicyCheck

    case = dataset.by_id("CP-EVAL-028")
    claim = claim_from(case, description="My car was vandalised overnight on the street.")
    check = PolicyCheck(
        policy_number=claim.policy_number,
        policy_form=claim.policy_form,
        peril=PerilType.COMPREHENSIVE,
        coverage_outcome=CoverageOutcome.COVERED,
        deductible_usd=500,
        citations=[
            {
                "form": claim.policy_form,
                "clause": "§6.1",
                "quote": "We pay for direct and accidental loss other than by collision.",
            }
        ],
        reasoning="Vandalism is a comprehensive peril.",
        confidence=0.9,
    )
    strength, detail = check_police_report(claim, damage_report(), check)

    assert strength is not None
    assert "§6.3" in detail
