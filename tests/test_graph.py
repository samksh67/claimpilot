"""Tests for the LangGraph wiring, the routing rules, and the adjudicator.

Three things are worth testing about a graph, and only the first is about the graph:

* **Does it go where it should?** An incomplete intake stops; a complete one runs the
  pipeline; an escalated decision reaches the review queue and a clean one does not.
* **Does the routing rule hold?** Confidence below 0.75, a payout over $5,000, or a fraud
  score over 40 must escalate. These are asserted against `config.py` rather than against
  literals, so a threshold changed in one place cannot pass a test written about the other.
* **Does a broken node take the run down?** It must not. A failure is recorded on
  `state.errors` and the claim still reaches a human.

Every test runs offline: `ScriptedAnthropic` answers each agent's tool with a canned input,
and the policy index is an in-memory Chroma collection. The canned answers themselves live
in `conftest.py`, because the API tests drive the same pipeline.
"""

from __future__ import annotations

from typing import Any

from agents.adjudicator import (
    TOOL_NAME as ADJUDICATOR_TOOL,
)
from agents.adjudicator import (
    compute_confidence,
    compute_payout,
    escalation_reasons,
)
from agents.damage_assessment import TOOL_NAME as DAMAGE_TOOL
from agents.policy_verification import TOOL_NAME as POLICY_TOOL
from claims_history import ClaimsHistory
from config import get_settings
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
    run_claim,
)
from schemas import (
    AssessmentBasis,
    ClaimState,
    CostRange,
    CoverageOutcome,
    DamageReport,
    DecisionOutcome,
    EvalDataset,
    PolicyCheck,
    ReviewStatus,
    Severity,
)
from tests.conftest import ScriptedAnthropic, deps_for, script, submission_for

# --------------------------------------------------------------------------------------
# Shape of the graph
# --------------------------------------------------------------------------------------


def test_the_pipeline_runs_the_five_agents_in_order() -> None:
    """The node order in CLAUDE.md is the node order in the compiled graph."""
    compiled = build_graph(GraphDeps(record_history=False)).get_graph()
    names = [node for node in compiled.nodes if node not in ("__start__", "__end__")]

    assert names == [INTAKE, POLICY, DAMAGE, FRAUD, ADJUDICATE, REVIEW_QUEUE]


def test_damage_is_assessed_against_the_forms_own_total_loss_threshold(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """This is why the pipeline is sequential: the threshold is a term of the contract.

    Premium totals a vehicle at 70% of its value and Standard at 75%, so the damage agent
    cannot test the estimate until the policy agent has said which form governs.
    """
    scripted = ScriptedAnthropic(script())
    state = run_claim(
        submission_for(dataset, "CP-EVAL-013"),
        deps=deps_for(scripted, collection),
    )

    assert state.policy_check is not None
    assert state.policy_check.total_loss_threshold_pct == 70.0


# --------------------------------------------------------------------------------------
# The intake off-ramp
# --------------------------------------------------------------------------------------


def test_an_incomplete_intake_stops_with_questions(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A missing date of loss is a question for the claimant, not a decision."""
    scripted = ScriptedAnthropic(script())
    state = run_claim(
        submission_for(dataset, "CP-EVAL-001", claim_date=None),
        deps=deps_for(scripted, collection),
    )

    assert state.claim is None
    assert state.decision is None
    assert state.follow_up_questions
    assert POLICY_TOOL not in scripted.tools_called()


def test_a_complete_intake_runs_the_whole_pipeline(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    scripted = ScriptedAnthropic(script())
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.claim is not None
    assert state.policy_check is not None
    assert state.damage_report is not None
    assert state.fraud_report is not None
    assert state.decision is not None
    assert state.is_complete


# --------------------------------------------------------------------------------------
# The routing rule
# --------------------------------------------------------------------------------------


def test_a_clean_covered_claim_is_approved(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """Inside every bound: confident, cheap, and nothing flagged."""
    scripted = ScriptedAnthropic(script())
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.APPROVE
    assert state.decision.requires_human_review is False
    assert state.decision.payout_estimate_usd > 0
    assert state.decision.cited_clauses


def test_low_confidence_escalates(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The first limb of the routing rule."""
    floor = get_settings().min_confidence
    scripted = ScriptedAnthropic(
        script(**{POLICY_TOOL: {**script()[POLICY_TOOL], "confidence": floor - 0.2}})
    )
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.ESCALATE
    assert any("Confidence" in reason for reason in state.decision.escalation_reasons)


def test_a_large_payout_escalates(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The second limb: nothing over $5,000 settles itself, however confident everyone is."""
    ceiling = get_settings().max_auto_payout_usd
    # Three severe panels and nothing structural: expensive enough to clear the ceiling,
    # cheap enough not to total the car, so the payout limb is the only one firing.
    expensive = {
        **script()[DAMAGE_TOOL],
        "observations": [
            {
                "damage_type_id": damage_type,
                "severity": "severe",
                "photo_indexes": [1],
                "evidence": f"The {damage_type.replace('_', ' ')} is badly damaged.",
                "confidence": 0.9,
            }
            for damage_type in (
                "quarter_panel_repair",
                "door_skin_replace",
                "rocker_panel_damage",
            )
        ],
        "overall_severity": "severe",
    }
    scripted = ScriptedAnthropic(script(**{DAMAGE_TOOL: expensive}))
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.payout_estimate_usd > ceiling
    assert state.decision.decision is DecisionOutcome.ESCALATE


def test_a_high_fraud_score_escalates(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The third limb: CP-EVAL-004, eight days after inception with contradictory photos."""
    contradictory = {
        **script()[DAMAGE_TOOL],
        "inconsistencies_with_description": [
            "The account describes a rear-end impact but only front damage is shown.",
            "No rear damage appears in any submitted photograph.",
        ],
    }
    scripted = ScriptedAnthropic(script(**{DAMAGE_TOOL: contradictory}))
    state = run_claim(submission_for(dataset, "CP-EVAL-004"), deps=deps_for(scripted, collection))

    assert state.fraud_report is not None
    assert state.fraud_report.risk_score > get_settings().max_fraud_score
    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.ESCALATE


def test_an_escalated_claim_reaches_the_review_queue(
    dataset: EvalDataset, collection, history: ClaimsHistory
) -> None:  # type: ignore[no-untyped-def]
    """The second off-ramp: an escalation is a claim in front of a human, not a log line."""
    floor = get_settings().min_confidence
    scripted = ScriptedAnthropic(
        script(**{POLICY_TOOL: {**script()[POLICY_TOOL], "confidence": floor - 0.2}})
    )
    state = run_claim(
        submission_for(dataset, "CP-EVAL-001"),
        deps=deps_for(scripted, collection, history),
    )
    pending = history.pending_reviews()

    assert state.decision is not None
    assert [item.claim_id for item in pending] == [state.decision.claim_id]
    assert pending[0].status is ReviewStatus.PENDING
    assert pending[0].decision.escalation_reasons


def test_an_approved_claim_does_not_reach_the_review_queue(
    dataset: EvalDataset, collection, history: ClaimsHistory
) -> None:  # type: ignore[no-untyped-def]
    scripted = ScriptedAnthropic(script())
    state = run_claim(
        submission_for(dataset, "CP-EVAL-001"),
        deps=deps_for(scripted, collection, history),
    )

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.APPROVE
    assert history.pending_reviews() == []


def test_a_decided_claim_becomes_history_for_the_next_one(
    dataset: EvalDataset, collection, history: ClaimsHistory
) -> None:
    """The duplicate check only works if decided claims are written back."""
    scripted = ScriptedAnthropic(script())
    submission = submission_for(dataset, "CP-EVAL-001")
    state = run_claim(submission, deps=deps_for(scripted, collection, history))

    assert state.claim is not None
    later = history.prior_claims(
        submission.policy_number,
        before=state.claim.claim_date.replace(year=state.claim.claim_date.year + 1),
    )
    assert [prior.claim_id for prior in later] == [state.claim.claim_id]


# --------------------------------------------------------------------------------------
# Denials
# --------------------------------------------------------------------------------------


def test_a_denial_pays_nothing_and_names_its_exclusion(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """CP-EVAL-002 turns on an exclusion; a denial has to carry the clause that denied it."""
    denial = {
        **script()[POLICY_TOOL],
        "coverage_outcome": "NOT_COVERED",
        "exclusions": [{"clause": "§9.1", "why": "The loss happened during a speed contest."}],
        "reasoning": "§9.1 excludes losses during a racing or speed event.",
        "confidence": 0.93,
    }
    scripted = ScriptedAnthropic(script(**{POLICY_TOOL: denial}))
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.DENY
    assert state.decision.payout_estimate_usd == 0
    assert state.decision.cited_clauses[0].clause == "§9.1"


def test_a_shaky_denial_escalates_instead(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A wrong denial is the expensive mistake, so an unconfident one goes to a human."""
    floor = get_settings().min_confidence
    denial = {
        **script()[POLICY_TOOL],
        "coverage_outcome": "NOT_COVERED",
        "exclusions": [{"clause": "§9.1", "why": "The loss may have happened while racing."}],
        "confidence": floor - 0.3,
    }
    scripted = ScriptedAnthropic(script(**{POLICY_TOOL: denial}))
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.ESCALATE


# --------------------------------------------------------------------------------------
# Payout arithmetic
# --------------------------------------------------------------------------------------


def check(**overrides: Any) -> PolicyCheck:
    """A covered `PolicyCheck` on the Standard form, overridable field by field."""
    base: dict[str, Any] = {
        "policy_number": "MMA-STD-880214",
        "policy_form": "STD-2026",
        "peril": "collision",
        "coverage_outcome": CoverageOutcome.COVERED,
        "deductible_usd": 1000.0,
        "citations": [
            {
                "form": "STD-2026",
                "clause": "§5.2.1",
                "quote": "We pay for direct and accidental loss to your covered auto.",
            }
        ],
        "reasoning": "A collision loss under §5.2.1.",
        "confidence": 0.9,
    }
    return PolicyCheck(**{**base, **overrides})


def report(**overrides: Any) -> DamageReport:
    """A moderate damage report, overridable field by field."""
    base: dict[str, Any] = {
        "severity": Severity.MODERATE,
        "estimated_repair_cost": CostRange(low_usd=3000, high_usd=5000),
        "assessment_basis": AssessmentBasis.PHOTOS,
        "photos_provided": 2,
        "photos_analyzed": 2,
        "confidence": 0.85,
    }
    return DamageReport(**{**base, **overrides})


def test_the_deductible_comes_off_the_estimate(dataset: EvalDataset) -> None:
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    payout = compute_payout(claim, check(), report())

    assert payout.range_usd.low_usd == 2000
    assert payout.range_usd.high_usd == 4000
    assert payout.estimate_usd == 3000


def test_a_waived_deductible_is_not_taken_off(dataset: EvalDataset) -> None:
    """CP-EVAL-001's whole point: the other insurer accepted liability in writing."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    waived = check(
        deductible_waived=True,
        deductible_waiver_reason="A third party's insurer accepted liability (STD-2026 §5.9.2).",
    )
    payout = compute_payout(claim, waived, report())

    assert payout.range_usd.low_usd == 3000
    assert "waived" in payout.basis


def test_late_notice_reduces_before_the_deductible(dataset: EvalDataset) -> None:
    """LGP-2019 §14.3 sets the order: reduce, then take the deductible off."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    payout = compute_payout(claim, check(notice_reduction_pct=25.0), report())

    # (3000 * 0.75) - 1000 = 1250, not (3000 - 1000) * 0.75 = 1500.
    assert payout.range_usd.low_usd == 1250


def test_a_total_loss_is_settled_at_the_vehicles_value(dataset: EvalDataset) -> None:
    """A wreck pays what the car was worth, not what repairing it would have cost."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    totalled = report(
        severity=Severity.TOTAL_LOSS,
        total_loss_likely=True,
        estimated_repair_cost=CostRange(low_usd=16000, high_usd=22000),
        requires_human_review=True,
        escalation_reasons=["The vehicle looks like a total loss."],
    )
    payout = compute_payout(claim, check(), totalled)

    assert claim.vehicle.acv_usd == 17800
    assert payout.estimate_usd == 17800 - 1000


def test_a_below_deductible_loss_pays_nothing_but_is_not_denied(dataset: EvalDataset) -> None:
    """The claim is covered; there is simply nothing left after the deductible."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    payout = compute_payout(
        claim,
        check(coverage_outcome=CoverageOutcome.BELOW_DEDUCTIBLE),
        report(estimated_repair_cost=CostRange(low_usd=400, high_usd=700)),
    )

    assert payout.estimate_usd == 0
    assert "below the deductible" in payout.basis


def test_a_sublimit_caps_the_loss(dataset: EvalDataset) -> None:
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    payout = compute_payout(claim, check(coverage_limit_usd=2000, deductible_usd=0), report())

    assert payout.range_usd.high_usd == 2000


def test_confidence_is_the_weakest_link(dataset: EvalDataset) -> None:
    """Averaging a 0.9 and a 0.3 would produce a 0.6 that describes neither."""
    from schemas import FraudReport

    fraud = FraudReport(risk_score=0, flagged=False, narrative="Nothing odd.", confidence=0.95)
    assert compute_confidence(check(confidence=0.9), report(confidence=0.3), fraud) == 0.3


def test_an_appraiser_asking_for_a_human_is_not_overruled(dataset: EvalDataset) -> None:
    """A payout under the ceiling does not cancel an escalation the appraiser asked for."""
    unverified = report(
        severity=Severity.UNVERIFIED,
        assessment_basis=AssessmentBasis.DESCRIPTION_ONLY,
        photos_provided=0,
        photos_analyzed=0,
        estimated_repair_cost=CostRange(low_usd=0, high_usd=0),
        requires_human_review=True,
        escalation_reasons=["No photograph and no caption was supplied."],
        confidence=0.3,
    )
    reasons = escalation_reasons(
        confidence=0.9,
        payout=compute_payout(dataset.by_id("CP-EVAL-001").to_claim(), check(), unverified),
        policy_check=check(),
        damage_report=unverified,
        fraud_report=None,
    )

    assert any("No photograph" in reason for reason in reasons)


# --------------------------------------------------------------------------------------
# Degradation
# --------------------------------------------------------------------------------------


def test_a_broken_agent_still_reaches_a_human(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A transport failure must become an escalation, never a lost claim."""
    scripted = ScriptedAnthropic(script(), errors={POLICY_TOOL: RuntimeError("connection reset")})
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.policy_check is not None
    assert state.policy_check.coverage_outcome is CoverageOutcome.UNDETERMINED
    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.ESCALATE


def test_a_failed_justification_still_produces_a_decision(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The letter is the model's; the decision is not, and must survive without it."""
    scripted = ScriptedAnthropic(
        script(), errors={ADJUDICATOR_TOOL: RuntimeError("connection reset")}
    )
    state = run_claim(submission_for(dataset, "CP-EVAL-001"), deps=deps_for(scripted, collection))

    assert state.decision is not None
    assert state.decision.decision is DecisionOutcome.APPROVE
    assert "composed automatically" in state.decision.justification


def test_every_node_writes_a_valid_state(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A partially completed run must still be a state a human can read."""
    scripted = ScriptedAnthropic(script())
    graph = build_graph(deps_for(scripted, collection))
    state = initial_state(submission_for(dataset, "CP-EVAL-001"))

    seen: list[str] = []
    for update in graph.stream(state, stream_mode="updates"):
        for node, changes in update.items():
            seen.append(node)
            merged = ClaimState.model_validate({**state.model_dump(), **changes})
            assert merged.run_id == state.run_id

    assert seen == [INTAKE, POLICY, DAMAGE, FRAUD, ADJUDICATE]
