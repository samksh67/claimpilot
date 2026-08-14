"""Tests for the SQLite layer: the claims table and the human review queue.

Two things are worth asserting about a store this small, and neither is "does SQLite work":

* **Does the duplicate check see what it needs?** The fraud agent's twelve-month window is
  a query, so the window's edges are tested here rather than in the agent.
* **Does a human's verdict actually close the claim?** A resolution moves two rows — the
  queue entry and the claim's own record — and a store that moved only the first would
  leave the next claim's duplicate check reading a payout the adjuster overruled.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from claims_history import (
    DUPLICATE_WINDOW_DAYS,
    ClaimsHistory,
    ReviewAlreadyResolved,
    ReviewNotFound,
)
from schemas import (
    Claim,
    ClauseCitation,
    CoverageOutcome,
    Decision,
    DecisionOutcome,
    EvalDataset,
    PolicyForm,
    PriorClaim,
    ReviewQueueItem,
    ReviewStatus,
)

POLICY_NUMBER = "MMA-STD-880214"
LOSS_DATE = date(2026, 3, 9)


def decision_for(claim_id: str, **overrides: object) -> Decision:
    """An escalated decision, overridable field by field."""
    base: dict[str, object] = {
        "claim_id": claim_id,
        "decision": DecisionOutcome.ESCALATE,
        "coverage_outcome": CoverageOutcome.COVERED,
        "payout_estimate_usd": 6400.0,
        "confidence": 0.7,
        "fraud_score": 15,
        "justification": "The estimate exceeds the ceiling for an automated settlement.",
        "cited_clauses": [
            ClauseCitation(
                form=PolicyForm.STANDARD,
                clause="§5.2.1",
                quote="We pay for direct and accidental loss to your covered auto.",
            )
        ],
        "escalation_reasons": ["The estimated payout of $6,400 exceeds the $5,000 ceiling."],
        "requires_human_review": True,
    }
    return Decision(**{**base, **overrides})  # type: ignore[arg-type]


def claim_for(claim_id: str, dataset: EvalDataset) -> Claim:
    """A real eval claim, re-labelled with the id the test wants."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    return claim.model_copy(update={"claim_id": claim_id})


@pytest.fixture
def queued(history: ClaimsHistory, dataset: EvalDataset) -> ReviewQueueItem:
    """One escalated claim, recorded in both tables the way the graph records it."""
    claim = claim_for("CP-TEST-001", dataset)
    decision = decision_for(claim.claim_id)
    history.record_claim(claim, decision=decision)
    item = ReviewQueueItem(claim_id=claim.claim_id, decision=decision)
    history.enqueue_review(item)
    return item


# --------------------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------------------


def test_a_recorded_claim_comes_back_as_a_prior(
    history: ClaimsHistory, dataset: EvalDataset
) -> None:
    claim = claim_for("CP-TEST-001", dataset)
    history.record_claim(claim, decision=decision_for(claim.claim_id))

    priors = history.prior_claims(claim.policy_number, before=claim.claim_date + timedelta(days=1))

    assert [prior.claim_id for prior in priors] == ["CP-TEST-001"]
    assert priors[0].paid_usd == 6400.0


def test_re_running_a_claim_replaces_its_record(
    history: ClaimsHistory, dataset: EvalDataset
) -> None:
    """`INSERT OR REPLACE`, so a re-run does not become its own duplicate claim."""
    claim = claim_for("CP-TEST-001", dataset)
    history.record_claim(claim, decision=decision_for(claim.claim_id))
    history.record_claim(claim, decision=decision_for(claim.claim_id, payout_estimate_usd=7000.0))

    priors = history.prior_claims(claim.policy_number, before=claim.claim_date + timedelta(days=1))

    assert len(priors) == 1
    assert priors[0].paid_usd == 7000.0


def test_only_earlier_claims_inside_the_window_are_prior(history: ClaimsHistory) -> None:
    """The duplicate indicator is written about twelve months, so the query is too."""
    for claim_id, claim_date in (
        ("CP-OLD", LOSS_DATE - timedelta(days=DUPLICATE_WINDOW_DAYS + 1)),
        ("CP-INSIDE", LOSS_DATE - timedelta(days=30)),
        ("CP-LATER", LOSS_DATE + timedelta(days=5)),
    ):
        history.record_prior(
            POLICY_NUMBER,
            PriorClaim(claim_id=claim_id, claim_date=claim_date, description="A parking scrape."),
        )

    priors = history.prior_claims(POLICY_NUMBER, before=LOSS_DATE)

    assert [prior.claim_id for prior in priors] == ["CP-INSIDE"]


def test_the_claim_being_assessed_is_not_its_own_prior(history: ClaimsHistory) -> None:
    history.record_prior(
        POLICY_NUMBER,
        PriorClaim(
            claim_id="CP-SELF",
            claim_date=LOSS_DATE - timedelta(days=1),
            description="An earlier run of this same claim.",
        ),
    )

    priors = history.prior_claims(POLICY_NUMBER, before=LOSS_DATE, exclude_claim_id="CP-SELF")

    assert priors == []


def test_history_is_scoped_to_one_policy(history: ClaimsHistory) -> None:
    history.record_prior(
        "MMA-PRM-113190",
        PriorClaim(
            claim_id="CP-OTHER",
            claim_date=LOSS_DATE - timedelta(days=10),
            description="Someone else's hailstorm.",
        ),
    )

    assert history.prior_claims(POLICY_NUMBER, before=LOSS_DATE) == []


# --------------------------------------------------------------------------------------
# Review queue
# --------------------------------------------------------------------------------------


def test_a_queued_claim_carries_the_whole_decision(
    history: ClaimsHistory, queued: ReviewQueueItem
) -> None:
    """The reviewer opens the file the graph decided on, not a summary of it."""
    pending = history.pending_reviews()

    assert [item.claim_id for item in pending] == [queued.claim_id]
    assert pending[0].status is ReviewStatus.PENDING
    assert pending[0].decision.escalation_reasons == queued.decision.escalation_reasons
    assert pending[0].decision.cited_clauses[0].clause == "§5.2.1"


def test_an_unknown_claim_has_no_queue_entry(history: ClaimsHistory) -> None:
    assert history.get_review("CP-NOBODY") is None


def test_approving_a_review_closes_the_claim_on_the_estimate(
    history: ClaimsHistory, queued: ReviewQueueItem
) -> None:
    resolved = history.resolve_review(
        queued.claim_id,
        outcome=DecisionOutcome.APPROVE,
        reviewer="A. Adjuster",
        note="The estimate matches the photographs; paying it.",
    )

    assert resolved.status is ReviewStatus.APPROVED
    assert resolved.final_decision is DecisionOutcome.APPROVE
    assert resolved.final_payout_usd == queued.decision.payout_estimate_usd
    assert resolved.resolved_at is not None
    assert resolved.reviewer_note == "The estimate matches the photographs; paying it."
    # The graph's own decision is left exactly as it was written.
    assert resolved.decision.decision is DecisionOutcome.ESCALATE


def test_denying_a_review_closes_the_claim_on_nothing(
    history: ClaimsHistory, queued: ReviewQueueItem
) -> None:
    resolved = history.resolve_review(
        queued.claim_id,
        outcome=DecisionOutcome.DENY,
        note="The damage predates the policy period.",
    )

    assert resolved.status is ReviewStatus.DENIED
    assert resolved.final_payout_usd == 0.0


def test_a_resolution_restates_the_claims_own_record(
    history: ClaimsHistory, queued: ReviewQueueItem, dataset: EvalDataset
) -> None:
    """The claim closed on nothing, so the next duplicate check must not read $6,400."""
    history.resolve_review(queued.claim_id, outcome=DecisionOutcome.DENY, note="Not covered.")

    claim = claim_for(queued.claim_id, dataset)
    priors = history.prior_claims(claim.policy_number, before=claim.claim_date + timedelta(days=1))

    assert [prior.claim_id for prior in priors] == [queued.claim_id]
    assert priors[0].paid_usd == 0.0


def test_a_resolved_claim_leaves_the_pending_queue(
    history: ClaimsHistory, queued: ReviewQueueItem
) -> None:
    history.resolve_review(queued.claim_id, outcome=DecisionOutcome.APPROVE, note="Paying it.")

    assert history.pending_reviews() == []
    assert [item.claim_id for item in history.reviews(status=ReviewStatus.APPROVED)] == [
        queued.claim_id
    ]
    assert len(history.reviews()) == 1


def test_resolving_an_unqueued_claim_is_an_error(history: ClaimsHistory) -> None:
    with pytest.raises(ReviewNotFound):
        history.resolve_review("CP-NOBODY", outcome=DecisionOutcome.APPROVE, note="Paying it.")


def test_a_claim_cannot_be_resolved_twice(history: ClaimsHistory, queued: ReviewQueueItem) -> None:
    """The first reviewer's reasoning is part of the file; a second verdict must not erase it."""
    history.resolve_review(queued.claim_id, outcome=DecisionOutcome.APPROVE, note="Paying it.")

    with pytest.raises(ReviewAlreadyResolved):
        history.resolve_review(
            queued.claim_id, outcome=DecisionOutcome.DENY, note="Changed my mind."
        )


def test_a_human_cannot_escalate_an_escalation(
    history: ClaimsHistory, queued: ReviewQueueItem
) -> None:
    with pytest.raises(ValueError, match="cannot escalate"):
        history.resolve_review(queued.claim_id, outcome=DecisionOutcome.ESCALATE, note="Unsure.")

    assert history.pending_reviews()[0].status is ReviewStatus.PENDING


def test_a_pending_item_cannot_pretend_to_be_resolved(queued: ReviewQueueItem) -> None:
    """The schema, not the store, is what makes a half-written resolution impossible."""
    with pytest.raises(ValueError, match="final decision"):
        ReviewQueueItem(
            claim_id=queued.claim_id,
            decision=queued.decision,
            status=ReviewStatus.APPROVED,
        )
