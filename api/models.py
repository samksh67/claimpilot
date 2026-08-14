"""Request and response models for the HTTP surface.

These are separate from `schemas.py` on purpose. The models in `schemas.py` are what the
agents pass each other; these are what the service promises its callers. Keeping them apart
means a field the graph needs internally does not silently become part of the API contract,
and the Streamlit app has one documented shape to render.

The agent outputs themselves are returned verbatim — a run response carries the real
`PolicyCheck`, `DamageReport`, `FraudReport`, and `Decision`, because the whole point of the
UI is to show each agent's work rather than a summary of it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from schemas import (
    ClaimState,
    DamageReport,
    Decision,
    DecisionOutcome,
    FraudReport,
    PolicyCheck,
    StrictModel,
)


class RunStatus(StrEnum):
    """How a pipeline run ended.

    `FAILED` is the rare third case. Every node degrades rather than raises, so a run
    normally reaches a decision even when a model call fails; a run that reaches neither a
    decision nor a question has broken in a way the caller needs told about.
    """

    DECIDED = "decided"
    NEEDS_INFO = "needs_info"
    FAILED = "failed"


class ClaimRunResponse(StrictModel):
    """The result of running one claim through the graph.

    A run normally ends in one of two places, and the status says which: `DECIDED` carries
    a decision, `NEEDS_INFO` carries the questions intake stopped on. An incomplete intake
    is not an error — the claimant left something out and is being asked for it — so it
    comes back as a 200 with questions rather than as a 4xx.
    """

    run_id: str
    status: RunStatus
    claim_id: str | None = None
    decision: Decision | None = None
    follow_up_questions: list[str] = Field(default_factory=list)
    queued_for_review: bool = Field(
        default=False,
        description="True when the decision was escalated and is now in the review queue.",
    )
    policy_check: PolicyCheck | None = None
    damage_report: DamageReport | None = None
    fraud_report: FraudReport | None = None
    errors: list[str] = Field(
        default_factory=list,
        description="Node failures the run degraded past, e.g. a model call that timed out.",
    )

    @classmethod
    def from_state(cls, state: ClaimState) -> ClaimRunResponse:
        """Build the response from the graph's final state.

        Args:
            state: The state `run_claim` returned.

        Returns:
            The response, carrying every report the run managed to produce.
        """
        decision = state.decision
        if decision is not None:
            status = RunStatus.DECIDED
        elif state.follow_up_questions:
            status = RunStatus.NEEDS_INFO
        else:
            status = RunStatus.FAILED

        return cls(
            run_id=state.run_id,
            status=status,
            claim_id=state.claim.claim_id if state.claim is not None else None,
            decision=decision,
            follow_up_questions=list(state.follow_up_questions),
            queued_for_review=(
                decision is not None and decision.decision is DecisionOutcome.ESCALATE
            ),
            policy_check=state.policy_check,
            damage_report=state.damage_report,
            fraud_report=state.fraud_report,
            errors=list(state.errors),
        )


class ReviewResolution(StrictModel):
    """A human adjuster's verdict on an escalated claim.

    The note is required. An escalation is the system saying it could not decide safely, so
    the record of why a person decided otherwise is the most valuable thing in the file —
    for the claimant, for an auditor, and for whoever later asks whether the escalation
    thresholds are set right.
    """

    decision: Literal[DecisionOutcome.APPROVE, DecisionOutcome.DENY] = Field(
        description="A reviewer closes a claim; escalating it again is not an option."
    )
    note: str = Field(min_length=1, max_length=2000, description="Why the reviewer decided this.")
    reviewer: str | None = Field(default=None, description="Who decided it.")
