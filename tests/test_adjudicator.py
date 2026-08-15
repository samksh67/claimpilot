"""Tests for the adjudicator's routing arithmetic.

The adjudicator is the one agent whose *verdict* is not the model's to give: Claude writes
the justification, Python decides the outcome. So these tests never touch a model. They
pin the two pieces of arithmetic an interviewer will ask about — how a decision's
confidence is computed, and what puts a claim in front of a human — because those are the
rules the whole system's safety rests on.
"""

from __future__ import annotations

import pytest

from agents.adjudicator import Payout, compute_confidence, decide, escalation_reasons
from schemas import (
    AssessmentBasis,
    ClauseCitation,
    CostRange,
    CoverageOutcome,
    DamageReport,
    DecisionOutcome,
    FraudReport,
    PerilType,
    PolicyCheck,
    PolicyForm,
    Severity,
)


def policy_check(confidence: float = 0.92, **overrides: object) -> PolicyCheck:
    """A covered collision determination, overridable field by field."""
    base = {
        "policy_number": "MMA-STD-004417",
        "policy_form": PolicyForm.STANDARD,
        "peril": PerilType.COLLISION,
        "coverage_outcome": CoverageOutcome.COVERED,
        "deductible_usd": 500.0,
        "citations": [
            ClauseCitation(
                form=PolicyForm.STANDARD,
                clause="§5.2.1",
                quote="We will pay for direct and accidental loss caused by collision.",
            )
        ],
        "reasoning": "A rear-end impact is a collision loss.",
        "confidence": confidence,
    }
    return PolicyCheck(**{**base, **overrides})


def damage_report(confidence: float = 0.85, **overrides: object) -> DamageReport:
    """A moderate, priced damage report, overridable field by field."""
    base = {
        "severity": Severity.MODERATE,
        "items": [],
        "estimated_repair_cost": CostRange(low_usd=1200.0, high_usd=1800.0),
        "assessment_basis": AssessmentBasis.PHOTOS,
        "photos_provided": 2,
        "photos_analyzed": 2,
        "requires_human_review": False,
        "confidence": confidence,
    }
    return DamageReport(**{**base, **overrides})


def fraud_report(confidence: float = 0.45, **overrides: object) -> FraudReport:
    """A clean fraud report — nothing found — held at the agent's habitual confidence."""
    base = {
        "risk_score": 0,
        "flagged": False,
        "narrative": "Nothing about this file reads as out of the ordinary.",
        "confidence": confidence,
    }
    return FraudReport(**{**base, **overrides})


def payout(estimate: float) -> Payout:
    """A payout of a given size, with the working a real one would carry."""
    return Payout(
        range_usd=CostRange(low_usd=estimate * 0.8, high_usd=estimate * 1.2),
        estimate_usd=estimate,
        basis=f"Midpoint of the estimate less the $500 deductible: ${estimate:,.0f}.",
    )


def reasons_for(**overrides: object) -> list[str]:
    """Every reason not to settle a clean, cheap, unflagged claim automatically."""
    base: dict[str, object] = {
        "confidence": 0.9,
        "payout": payout(1500.0),
        "policy_check": policy_check(),
        "damage_report": damage_report(),
        "fraud_report": fraud_report(),
    }
    return escalation_reasons(**{**base, **overrides})  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Confidence
# --------------------------------------------------------------------------------------


def test_confidence_is_the_weakest_of_coverage_and_damage() -> None:
    """A chain is worth its weakest link, not the average of its links."""
    assert compute_confidence(policy_check(0.95), damage_report(0.6), None) == pytest.approx(0.6)
    assert compute_confidence(policy_check(0.4), damage_report(0.9), None) == pytest.approx(0.4)


def test_a_diffident_fraud_agent_does_not_drag_the_decision_down() -> None:
    """The fraud agent's self-doubt is not evidence about the claim.

    Its confidence answers "how sure am I nothing is hidden" — a negative, which nothing
    settles. Across the eval set it never once cleared 0.6, on clean claims and fraudulent
    ones alike, so taking the minimum over it held the entire book under the automation
    floor and the floor stopped discriminating.
    """
    confident = compute_confidence(policy_check(0.95), damage_report(0.9), fraud_report(0.35))

    assert confident == pytest.approx(0.9), "the fraud agent's 0.35 must not be the answer"


def test_a_denial_is_scored_on_the_coverage_reading_alone() -> None:
    """A denial pays nothing, so the estimate it is not paying cannot make it less sure."""
    assert compute_confidence(policy_check(0.97), None, None) == pytest.approx(0.97)


# --------------------------------------------------------------------------------------
# Escalation
# --------------------------------------------------------------------------------------


def test_a_clean_cheap_unflagged_claim_has_no_reason_to_escalate() -> None:
    """The case the whole eval set turns on: nothing wrong means nothing to escalate."""
    assert reasons_for() == []


def test_each_threshold_in_the_routing_rule_escalates_on_its_own() -> None:
    """Confidence, payout, and fraud score are three independent gates."""
    assert any("Confidence" in reason for reason in reasons_for(confidence=0.5))
    assert any("ceiling" in reason for reason in reasons_for(payout=payout(6400.0)))
    assert any(
        "fraud risk score" in reason
        for reason in reasons_for(
            fraud_report=fraud_report(
                risk_score=70,
                flagged=True,
                signals=[
                    {
                        "code": "pre_existing_damage",
                        "source": "rule",
                        "detail": "Rust in the break edge predates the stated loss.",
                        "points": 70,
                    }
                ],
            )
        )
    )


def test_a_fraud_pass_that_never_ran_escalates_on_its_own() -> None:
    """A score built from the rules alone answers a smaller question than the one asked.

    This is what replaced folding the fraud agent's confidence into the minimum. Dropping
    that number must not quietly drop the case it was protecting against, so the failure
    of the pass is now stated as a fact rather than inferred from a low confidence that a
    healthy run produced too.
    """
    reasons = reasons_for(fraud_report=fraud_report(consistency_pass_ran=False))

    assert any("consistency pass could not run" in reason for reason in reasons)


def test_a_healthy_fraud_pass_adds_no_reason() -> None:
    """The flag only fires on the failure, not on every claim."""
    assert reasons_for(fraud_report=fraud_report(consistency_pass_ran=True)) == []


# --------------------------------------------------------------------------------------
# The verdict
# --------------------------------------------------------------------------------------


def test_no_reasons_means_approve_and_any_reason_means_escalate() -> None:
    """The routing rule, in one line each."""
    assert decide(policy_check(), [])[0] is DecisionOutcome.APPROVE
    escalated, _ = decide(policy_check(), ["The payout exceeds the ceiling."])
    assert escalated is DecisionOutcome.ESCALATE


def test_a_denial_is_not_turned_into_an_escalation_by_a_payment_it_is_not_making() -> None:
    """A large estimate on an excluded loss is irrelevant; low confidence is not."""
    not_covered = policy_check(
        coverage_outcome=CoverageOutcome.NOT_COVERED,
        exclusions_applied=[
            ClauseCitation(
                form=PolicyForm.STANDARD,
                clause="§6.1.4",
                quote="We do not cover loss arising out of racing or speed contests.",
            )
        ],
    )

    outcome, kept = decide(not_covered, ["The estimated payout of $12,000 exceeds the ceiling."])
    assert outcome is DecisionOutcome.DENY
    assert kept == []

    outcome, kept = decide(not_covered, ["Confidence in this decision is 0.40, below the floor."])
    assert outcome is DecisionOutcome.ESCALATE
    assert kept
