"""Pydantic v2 models passed between graph nodes.

Every agent boundary in ClaimPilot is typed: nodes exchange validated models, never
raw strings. This module holds four groups of models:

* **Vocabulary** — the enums that every agent shares (`PolicyForm`, `Severity`,
  `CoverageOutcome`, `DecisionOutcome`, `FraudSignalCode`, ...).
* **Agent outputs** — `IntakeResult`, `PolicyCheck`, `DamageReport`, `FraudReport`,
  `Decision`, plus `ReviewQueueItem` for the human-in-the-loop queue.
* **Graph state** — `ClaimState`, the object LangGraph threads through the nodes.
* **Eval harness** — `EvalCase` and friends, which validate `evals/dataset.json`.

Thresholds (fraud flag at 40, payout ceiling at $5,000, confidence floor at 0.75) are
deliberately *not* encoded here. They belong to `config.py` so the routing rule has one
source of truth; agents read them from there and record the resulting booleans on these
models (`FraudReport.flagged`, `Decision.requires_human_review`).
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A policy number encodes its own form in the middle segment, e.g. `MMA-STD-880214`,
# so the policy agent can resolve the governing document without a database lookup.
POLICY_NUMBER_PATTERN = r"^MMA-(?:BAS|STD|PRM|LGP)-\d{6}$"

# A clause reference as it appears in a justification, e.g. `STD-2026 §5.9.2`.
CLAUSE_REFERENCE_PATTERN = r"^(?:BAS-2026|STD-2026|PRM-2026|LGP-2019) §\d+(?:\.\d+)*$"

# A bare clause number within one document, e.g. `§5.9.2`.
CLAUSE_PATTERN = r"^§\d+(?:\.\d+)*$"


# --------------------------------------------------------------------------------------
# Shared vocabulary
# --------------------------------------------------------------------------------------


class PolicyForm(StrEnum):
    """The four synthetic policy forms in `data/policies/`."""

    BASIC = "BAS-2026"
    STANDARD = "STD-2026"
    PREMIUM = "PRM-2026"
    LEGACY_PLUS = "LGP-2019"


class PerilType(StrEnum):
    """How the loss is classified for coverage purposes."""

    COLLISION = "collision"
    COMPREHENSIVE = "comprehensive"
    COLLISION_AND_COMPREHENSIVE = "collision+comprehensive"
    LIABILITY = "liability"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    """Damage severity bands, matching `severity_bands` in `data/repair_costs.json`.

    `UNVERIFIED` is the one member that is not a band in that table. It is what the damage
    agent reports when it had no photograph and no caption to work from: the claim has a
    severity, but nobody has established it, and saying "minor" on the strength of the
    claimant's own account would be a guess wearing a band's clothes.
    """

    UNVERIFIED = "unverified"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    TOTAL_LOSS = "total-loss"


# The bands in ascending order of damage. `UNVERIFIED` sits outside the order entirely, so
# it is absent here: ranking it below `MINOR` would let a roll-up quietly prefer a real
# band over "we do not know", which is the opposite of what the missing evidence means.
SEVERITY_ORDER: tuple[Severity, ...] = (
    Severity.MINOR,
    Severity.MODERATE,
    Severity.SEVERE,
    Severity.TOTAL_LOSS,
)


def severity_rank(severity: Severity) -> int:
    """Position of a severity band in `SEVERITY_ORDER`, for roll-ups and comparisons.

    Args:
        severity: The band to rank.

    Returns:
        0 for `MINOR` through 3 for `TOTAL_LOSS`.

    Raises:
        ValueError: If given `UNVERIFIED`, which is not a band and cannot be ordered.
    """
    if severity is Severity.UNVERIFIED:
        raise ValueError("UNVERIFIED is not a severity band and has no rank")
    return SEVERITY_ORDER.index(severity)


class RepairAction(StrEnum):
    """What the estimate does with a damaged item, per the repair cost table."""

    REPAIR = "repair"
    REPLACE = "replace"
    CALIBRATE = "calibrate"
    SETTLE = "settle"


class CoverageOutcome(StrEnum):
    """The policy agent's verdict, scored independently of the final decision."""

    COVERED = "COVERED"
    PARTIALLY_COVERED = "PARTIALLY_COVERED"
    BELOW_DEDUCTIBLE = "BELOW_DEDUCTIBLE"
    NOT_COVERED = "NOT_COVERED"
    UNDETERMINED = "UNDETERMINED"


class DecisionOutcome(StrEnum):
    """The adjudicator's terminal verdict."""

    APPROVE = "APPROVE"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


class FraudSignalCode(StrEnum):
    """Named fraud signals, drawn from the enhanced-review clauses in the policy forms."""

    POLICY_INCEPTION_PROXIMITY = "policy_inception_proximity"
    COVERAGE_RECENTLY_ADDED = "coverage_recently_added"
    DESCRIPTION_DAMAGE_MISMATCH = "description_damage_mismatch"
    DUPLICATE_CLAIM_HISTORY = "duplicate_claim_history"
    LATE_REPORT = "late_report"
    MISSING_POLICE_REPORT = "missing_police_report"
    ESTIMATE_OUT_OF_RANGE = "estimate_out_of_range"
    PHOTO_WEATHERING_INCONSISTENT = "photo_weathering_inconsistent"
    PRE_EXISTING_DAMAGE = "pre_existing_damage"
    UNDISCLOSED_USE_INDICATOR = "undisclosed_use_indicator"
    UNDISCLOSED_MODIFICATION = "undisclosed_modification"
    OTHER = "other"


class SignalSource(StrEnum):
    """Whether a fraud signal came from a deterministic rule or the LLM pass."""

    RULE = "rule"
    LLM = "llm"


class AssessmentBasis(StrEnum):
    """What the damage agent actually had to work with."""

    PHOTOS = "photos"
    PHOTOS_PARTIAL = "photos_partial"
    DESCRIPTION_ONLY = "description_only"


class ReviewStatus(StrEnum):
    """Lifecycle of an escalated claim in the human review queue."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


def policy_form_from_number(policy_number: str) -> PolicyForm:
    """Resolve the governing policy form from a policy number.

    Args:
        policy_number: A number of the form `MMA-STD-880214`.

    Returns:
        The `PolicyForm` named by the number's middle segment.

    Raises:
        ValueError: If the number does not carry a recognized form segment.
    """
    segments = policy_number.split("-")
    tier = segments[1] if len(segments) == 3 else ""
    forms = {
        "BAS": PolicyForm.BASIC,
        "STD": PolicyForm.STANDARD,
        "PRM": PolicyForm.PREMIUM,
        "LGP": PolicyForm.LEGACY_PLUS,
    }
    if tier not in forms:
        raise ValueError(f"cannot resolve a policy form from {policy_number!r}")
    return forms[tier]


# --------------------------------------------------------------------------------------
# Small value objects
# --------------------------------------------------------------------------------------


class StrictModel(BaseModel):
    """Base for every ClaimPilot model: unknown fields are an error, not a shrug."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class CostRange(StrictModel):
    """An inclusive low-high dollar range.

    Accepts either a mapping or a two-element `[low, high]` sequence, so JSON files can
    stay as compact as `data/repair_costs.json` already is.
    """

    low_usd: float = Field(ge=0)
    high_usd: float = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _accept_pair(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError("a cost range given as a sequence must hold exactly two numbers")
            return {"low_usd": value[0], "high_usd": value[1]}
        return value

    @model_validator(mode="after")
    def _check_order(self) -> Self:
        if self.low_usd > self.high_usd:
            raise ValueError(f"low_usd {self.low_usd} exceeds high_usd {self.high_usd}")
        return self

    @property
    def midpoint_usd(self) -> float:
        """The middle of the range, used when a single figure is needed."""
        return (self.low_usd + self.high_usd) / 2

    def contains(self, amount: float) -> bool:
        """Whether `amount` falls inside the range, inclusive of both ends."""
        return self.low_usd <= amount <= self.high_usd


class ClauseCitation(StrictModel):
    """A specific policy clause an agent relied on, with the text it relied on.

    The quote is required: a citation nobody can check is not a citation.
    """

    form: PolicyForm
    clause: str = Field(pattern=CLAUSE_PATTERN, examples=["§5.9.2"])
    quote: str = Field(min_length=1, max_length=2000)
    note: str | None = None

    def __str__(self) -> str:
        return f"{self.form.value} {self.clause}"

    @property
    def reference(self) -> str:
        """The citation as it should appear in a justification, e.g. `STD-2026 §5.9.2`."""
        return str(self)


class Vehicle(StrictModel):
    """The insured vehicle. Synthetic throughout — fake VINs only."""

    year: int | None = Field(default=None, ge=1950, le=2035)
    make: str | None = None
    model: str | None = None
    odometer_miles: int | None = Field(default=None, ge=0)
    acv_usd: float | None = Field(default=None, ge=0)
    vin: str | None = Field(default=None, max_length=17)

    def __str__(self) -> str:
        parts = [str(self.year or ""), self.make or "", self.model or ""]
        return " ".join(part for part in parts if part) or "unidentified vehicle"


class PriorClaim(StrictModel):
    """A past claim on the same policy, used by the fraud agent's duplicate check."""

    claim_id: str
    claim_date: date
    description: str
    paid_usd: float | None = Field(default=None, ge=0)
    repair_facility: str | None = None


# --------------------------------------------------------------------------------------
# Intake
# --------------------------------------------------------------------------------------


class ClaimSubmission(StrictModel):
    """The raw submission as it arrives from the API or the Streamlit form.

    Optional fields are genuinely optional here: whatever is missing becomes a follow-up
    question rather than a guess.
    """

    policy_number: str = Field(pattern=POLICY_NUMBER_PATTERN)
    description: str = Field(min_length=1)
    claimant_name: str | None = None
    claim_date: date | None = Field(default=None, description="Date of loss, not date reported.")
    reported_date: date | None = None
    policy_start_date: date | None = Field(
        default=None,
        description=(
            "Policy inception, from the declarations page rather than the claimant. The "
            "fraud agent's inception-proximity signal is measured against it."
        ),
    )
    incident_location: str | None = None
    vehicle: Vehicle = Field(default_factory=Vehicle)
    photo_paths: list[str] = Field(default_factory=list)
    photo_descriptions: list[str] = Field(
        default_factory=list,
        description=(
            "Optional text stand-in for each photo, one per path. Used by the eval harness "
            "where the image file is a placeholder that does not exist on disk."
        ),
    )
    police_report_number: str | None = None
    police_report_path: str | None = None
    prior_claims: list[PriorClaim] = Field(default_factory=list)
    policy_context: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Declarations-page facts the claim turns on: named operators, endorsements, "
            "mid-term coverage changes, declared modifications. Free-form because each "
            "policy form exposes a different set of conditions."
        ),
    )
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _check_photo_descriptions(self) -> Self:
        if self.photo_descriptions and len(self.photo_descriptions) != len(self.photo_paths):
            raise ValueError("photo_descriptions must be empty or hold one entry per photo path")
        return self


class Claim(StrictModel):
    """A submission the intake agent has parsed, validated, and filled in."""

    claim_id: str
    policy_number: str = Field(pattern=POLICY_NUMBER_PATTERN)
    policy_form: PolicyForm
    claimant_name: str
    description: str = Field(min_length=1)
    claim_date: date = Field(description="Date of loss.")
    reported_date: date = Field(description="Date the loss was reported to us.")
    policy_start_date: date | None = None
    incident_location: str | None = None
    vehicle: Vehicle = Field(default_factory=Vehicle)
    photo_paths: list[str] = Field(default_factory=list)
    photo_descriptions: list[str] = Field(default_factory=list)
    police_report_number: str | None = None
    police_report_path: str | None = None
    peril_claimed: PerilType = PerilType.UNKNOWN
    third_party_involved: bool | None = None
    injuries_reported: bool | None = None
    extracted_facts: list[str] = Field(
        default_factory=list,
        description="Structured facts intake pulled from the narrative, one per entry.",
    )
    prior_claims: list[PriorClaim] = Field(default_factory=list)
    policy_context: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_dates(self) -> Self:
        if self.reported_date < self.claim_date:
            raise ValueError("reported_date cannot precede claim_date")
        if self.policy_start_date and self.claim_date < self.policy_start_date:
            raise ValueError(
                "claim_date precedes policy_start_date; the loss is outside the policy period"
            )
        return self

    @property
    def days_since_policy_start(self) -> int | None:
        """Days between policy inception and the loss, or None if inception is unknown."""
        if self.policy_start_date is None:
            return None
        return (self.claim_date - self.policy_start_date).days

    @property
    def days_to_report(self) -> int:
        """Days between the loss and the report — drives every notice-deadline clause."""
        return (self.reported_date - self.claim_date).days

    @property
    def has_photos(self) -> bool:
        """Whether any photo evidence was supplied at all."""
        return bool(self.photo_paths)


class IntakeResult(StrictModel):
    """Intake's output: either a complete `Claim` or the questions blocking it.

    Exactly one of the two is populated, so the graph's first conditional edge is a
    single boolean check rather than an isinstance test.
    """

    complete: bool
    claim: Claim | None = None
    missing_fields: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_exactly_one_outcome(self) -> Self:
        if self.complete:
            if self.claim is None:
                raise ValueError("a complete intake must carry a claim")
            if self.follow_up_questions:
                raise ValueError("a complete intake must not carry follow-up questions")
        else:
            if self.claim is not None:
                raise ValueError("an incomplete intake must not carry a claim")
            if not self.follow_up_questions:
                raise ValueError("an incomplete intake must carry at least one follow-up question")
        return self


# --------------------------------------------------------------------------------------
# Policy verification
# --------------------------------------------------------------------------------------


class PolicyCheck(StrictModel):
    """The policy agent's coverage determination, with mandatory clause citations."""

    policy_number: str = Field(pattern=POLICY_NUMBER_PATTERN)
    policy_form: PolicyForm
    peril: PerilType
    coverage_outcome: CoverageOutcome
    coverage_code: str | None = Field(default=None, examples=["D-1", "E-1"])
    deductible_usd: float = Field(ge=0)
    deductible_waived: bool = False
    deductible_waiver_reason: str | None = None
    coverage_limit_usd: float | None = Field(default=None, ge=0)
    total_loss_threshold_pct: float | None = Field(default=None, gt=0, le=100)
    notice_deadline_days: int | None = Field(default=None, ge=0)
    notice_reduction_pct: float = Field(
        default=0.0,
        ge=0,
        le=100,
        description="Late-notice reduction, e.g. LGP-2019 §9.1.2 cuts payment by 25%.",
    )
    citations: list[ClauseCitation] = Field(min_length=1)
    exclusions_applied: list[ClauseCitation] = Field(default_factory=list)
    open_questions: list[str] = Field(
        default_factory=list,
        description="Facts that would settle an UNDETERMINED outcome if they were known.",
    )
    reasoning: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_outcome_support(self) -> Self:
        if self.coverage_outcome is CoverageOutcome.NOT_COVERED and not self.exclusions_applied:
            raise ValueError("a NOT_COVERED outcome must cite at least one exclusion clause")
        if self.coverage_outcome is CoverageOutcome.UNDETERMINED and not self.open_questions:
            raise ValueError("an UNDETERMINED outcome must name what would settle it")
        if self.deductible_waived and not self.deductible_waiver_reason:
            raise ValueError("a waived deductible must state the clause-backed reason")
        return self

    @property
    def effective_deductible_usd(self) -> float:
        """The deductible actually applied to this loss, after any waiver."""
        return 0.0 if self.deductible_waived else self.deductible_usd


# --------------------------------------------------------------------------------------
# Damage assessment
# --------------------------------------------------------------------------------------


class DamageItem(StrictModel):
    """One line of the estimate, tied back to `data/repair_costs.json`."""

    damage_type_id: str = Field(description="An `id` from the repair cost table.")
    label: str
    area: str
    severity: Severity
    repair_action: RepairAction
    estimated_cost: CostRange
    confidence: float = Field(ge=0, le=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_severity_is_a_band(self) -> Self:
        if self.severity is Severity.UNVERIFIED:
            raise ValueError(
                "a priced line must carry a real severity band; UNVERIFIED belongs to the "
                "report as a whole, not to an item that was costed"
            )
        return self


class DamageReport(StrictModel):
    """The vision agent's output. Degrades to description-only when photos are missing."""

    severity: Severity
    items: list[DamageItem] = Field(default_factory=list)
    estimated_repair_cost: CostRange
    total_loss_likely: bool = False
    observed_damage_areas: list[str] = Field(default_factory=list)
    inconsistencies_with_description: list[str] = Field(
        default_factory=list,
        description="Narrative-versus-photo conflicts, passed on to the fraud agent.",
    )
    assessment_basis: AssessmentBasis
    photos_provided: int = Field(default=0, ge=0)
    photos_analyzed: int = Field(default=0, ge=0)
    photos_unreadable: list[str] = Field(default_factory=list)
    requires_human_review: bool = Field(
        default=False,
        description=(
            "Set by the damage agent when the estimate must not stand on its own — no photo "
            "evidence at all, a suspected total loss, or a structural finding. The "
            "adjudicator adds its own thresholds on top; this flag is the damage agent's "
            "own request for a human."
        ),
    )
    escalation_reasons: list[str] = Field(
        default_factory=list, description="Why the report asks for a human, one reason per entry."
    )
    confidence: float = Field(ge=0, le=1)
    notes: str | None = None

    @model_validator(mode="after")
    def _check_photo_accounting(self) -> Self:
        if self.photos_analyzed > self.photos_provided:
            raise ValueError("photos_analyzed cannot exceed photos_provided")
        if (
            self.photos_analyzed == 0
            and self.assessment_basis is not AssessmentBasis.DESCRIPTION_ONLY
        ):
            raise ValueError("with no photo analyzed the basis must be DESCRIPTION_ONLY")
        return self

    @model_validator(mode="after")
    def _check_unverified_is_escalated(self) -> Self:
        if self.severity is Severity.UNVERIFIED:
            if self.assessment_basis is not AssessmentBasis.DESCRIPTION_ONLY:
                raise ValueError("an UNVERIFIED severity means no photo was read at all")
            if not self.requires_human_review:
                raise ValueError("an unverified severity must be escalated to a human")
        if self.requires_human_review and not self.escalation_reasons:
            raise ValueError("a report asking for a human must say why")
        return self


# --------------------------------------------------------------------------------------
# Fraud signals
# --------------------------------------------------------------------------------------


class FraudSignal(StrictModel):
    """One named signal and the evidence behind it."""

    code: FraudSignalCode
    source: SignalSource
    detail: str = Field(min_length=1, description="The evidence, in one or two sentences.")
    points: int = Field(ge=0, le=100, description="This signal's contribution to the score.")
    clause: ClauseCitation | None = Field(
        default=None,
        description="The enhanced-review clause this signal maps to, where one exists.",
    )


class FraudReport(StrictModel):
    """A 0-100 risk score with the named signals that produced it."""

    risk_score: int = Field(ge=0, le=100)
    flagged: bool = Field(
        description="True when risk_score crosses the escalation threshold in config.py."
    )
    signals: list[FraudSignal] = Field(default_factory=list)
    duplicate_claim_ids: list[str] = Field(default_factory=list)
    narrative: str = Field(min_length=1)
    confidence: float = Field(
        ge=0,
        le=1,
        description=(
            "How sure the agent is of its own reading. Deliberately not folded into the "
            "decision's confidence — see `adjudicator.compute_confidence`. The fraud "
            "dimension reaches the decision through `risk_score` and "
            "`consistency_pass_ran` instead."
        ),
    )
    consistency_pass_ran: bool = Field(
        default=True,
        description=(
            "False when the model-side consistency pass could not run and only the "
            "deterministic rules were applied. Half the indicators in every policy form "
            "need the pass, so a score produced without it answers a smaller question "
            "than the one that was asked, and the claim goes to a human."
        ),
    )

    @model_validator(mode="after")
    def _check_score_is_explained(self) -> Self:
        if self.risk_score > 0 and not self.signals:
            raise ValueError("a non-zero fraud score must name at least one signal")
        return self


# --------------------------------------------------------------------------------------
# Adjudication and human review
# --------------------------------------------------------------------------------------


class Decision(StrictModel):
    """The adjudicator's terminal output for a claim."""

    claim_id: str
    decision: DecisionOutcome
    coverage_outcome: CoverageOutcome
    payout_estimate_usd: float = Field(ge=0)
    payout_range_usd: CostRange | None = None
    confidence: float = Field(ge=0, le=1)
    fraud_score: int = Field(ge=0, le=100)
    justification: str = Field(min_length=1)
    cited_clauses: list[ClauseCitation] = Field(min_length=1)
    escalation_reasons: list[str] = Field(default_factory=list)
    requires_human_review: bool
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _check_decision_consistency(self) -> Self:
        if self.decision is DecisionOutcome.ESCALATE:
            if not self.escalation_reasons:
                raise ValueError("an ESCALATE decision must name the reasons it escalated")
            if not self.requires_human_review:
                raise ValueError("an ESCALATE decision must require human review")
        if self.decision is DecisionOutcome.DENY and self.payout_estimate_usd != 0:
            raise ValueError("a DENY decision must carry a zero payout")
        return self


class ReviewQueueItem(StrictModel):
    """An escalated claim awaiting a human adjuster.

    The graph's `Decision` is kept verbatim, whatever the human goes on to decide: it is
    the evidence the reviewer was shown, and overwriting it would destroy the only record
    of what the pipeline actually said. The human's verdict is recorded alongside it in
    `final_decision`, and `final_payout_usd` is the figure the claim closes on.
    """

    claim_id: str
    decision: Decision
    status: ReviewStatus = ReviewStatus.PENDING
    queued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    reviewer: str | None = None
    reviewer_note: str | None = None
    final_decision: DecisionOutcome | None = None
    final_payout_usd: float | None = Field(
        default=None,
        ge=0,
        description="What the claim closes on: the estimated payout if approved, else zero.",
    )
    resolved_at: datetime | None = None

    @property
    def is_resolved(self) -> bool:
        """Whether a human has already decided this claim."""
        return self.status is not ReviewStatus.PENDING

    @model_validator(mode="after")
    def _check_resolution(self) -> Self:
        if self.is_resolved:
            if self.final_decision is None:
                raise ValueError("a resolved review must record the reviewer's final decision")
            if self.final_payout_usd is None:
                raise ValueError("a resolved review must record the amount the claim closed on")
            if self.resolved_at is None:
                raise ValueError("a resolved review must record when it was resolved")
        else:
            if self.final_decision is not None:
                raise ValueError("a pending review cannot carry a final decision")
            if self.final_payout_usd is not None:
                raise ValueError("a pending review cannot carry a final payout")
            if self.resolved_at is not None:
                raise ValueError("a pending review cannot carry a resolution time")
        return self

    def resolve(
        self,
        outcome: DecisionOutcome,
        *,
        reviewer: str | None = None,
        note: str | None = None,
    ) -> ReviewQueueItem:
        """Return this item as a human adjuster has closed it.

        The payout follows the outcome rather than the reviewer: an approval pays the
        estimate the graph computed, a denial pays nothing. A reviewer who wants a
        different figure is making a different decision, and that belongs in the note.

        Args:
            outcome: `APPROVE` or `DENY`. A human cannot escalate an escalation.
            reviewer: Who decided it.
            note: The reviewer's reasoning.

        Returns:
            A new, validated, resolved item.

        Raises:
            ValueError: If the item is already resolved, or the outcome is `ESCALATE`.
        """
        if self.is_resolved:
            raise ValueError(f"{self.claim_id} was already resolved as {self.status.value}")
        if outcome is DecisionOutcome.ESCALATE:
            raise ValueError("a human review closes a claim; it cannot escalate it again")

        approved = outcome is DecisionOutcome.APPROVE
        # `model_validate` rather than `model_copy`, because a copy skips validation and
        # the point of this method is that the resolved item was checked.
        return ReviewQueueItem.model_validate(
            {
                **self.model_dump(),
                "status": ReviewStatus.APPROVED if approved else ReviewStatus.DENIED,
                "reviewer": reviewer,
                "reviewer_note": note,
                "final_decision": outcome,
                "final_payout_usd": self.decision.payout_estimate_usd if approved else 0.0,
                "resolved_at": datetime.now(UTC),
            }
        )


# --------------------------------------------------------------------------------------
# Graph state
# --------------------------------------------------------------------------------------


class ClaimState(StrictModel):
    """The object LangGraph threads through the nodes.

    Each node reads what it needs and writes exactly one field, so a partially
    completed run is still a valid, inspectable state.
    """

    run_id: str
    submission: ClaimSubmission
    claim: Claim | None = None
    follow_up_questions: list[str] = Field(default_factory=list)
    policy_check: PolicyCheck | None = None
    damage_report: DamageReport | None = None
    fraud_report: FraudReport | None = None
    decision: Decision | None = None
    errors: list[str] = Field(default_factory=list)
    trace_id: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def is_complete(self) -> bool:
        """Whether the run reached a decision."""
        return self.decision is not None


# --------------------------------------------------------------------------------------
# Eval harness
# --------------------------------------------------------------------------------------


class EvalBucket(StrEnum):
    """The four groups that make up the eval mix."""

    CLEAN_APPROVAL = "clean_approval"
    EXCLUSION_DENIAL = "exclusion_denial"
    FRAUD_FLAG = "fraud_flag"
    ESCALATION = "escalation"


class EvalGroundTruth(StrictModel):
    """Hand-labelled expectations for one eval claim."""

    expected_decision: DecisionOutcome
    expected_coverage_outcome: CoverageOutcome
    expected_fraud_flag: bool
    expected_severity: Severity | None = None
    expected_payout_usd: CostRange | None = None
    expected_clauses: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=400)

    @model_validator(mode="after")
    def _check_labels(self) -> Self:
        for reference in self.expected_clauses:
            if not re.match(CLAUSE_REFERENCE_PATTERN, reference):
                raise ValueError(f"{reference!r} is not a `FORM §clause` reference")
        if "\n" in self.rationale:
            raise ValueError("the rationale must be a single line")
        return self


class PolicyFormInfo(StrictModel):
    """Headline terms of one policy form, restated for convenience in the eval file."""

    name: str
    document: str
    collision_deductible_usd: float | None = Field(default=None, ge=0)
    comprehensive_deductible_usd: float | None = Field(default=None, ge=0)
    total_loss_threshold_pct: float = Field(gt=0, le=100)
    notice_deadline_days: int = Field(ge=0)


class EvalCase(StrictModel):
    """One labelled claim from `evals/dataset.json`."""

    id: str
    bucket: EvalBucket
    tricky: bool = False
    claimant_name: str
    policy_number: str = Field(pattern=POLICY_NUMBER_PATTERN)
    policy_form: PolicyForm
    policy_start_date: date
    claim_date: date = Field(description="Date of loss.")
    reported_date: date
    incident_location: str
    vehicle: Vehicle
    description: str = Field(min_length=1)
    photos: list[str] = Field(default_factory=list)
    photo_descriptions: list[str] = Field(default_factory=list)
    police_report_number: str | None = None
    prior_claims: list[PriorClaim] = Field(default_factory=list)
    policy_context: dict[str, Any] = Field(default_factory=dict)
    ground_truth: EvalGroundTruth

    @model_validator(mode="after")
    def _check_case(self) -> Self:
        if policy_form_from_number(self.policy_number) is not self.policy_form:
            raise ValueError(f"{self.policy_number} does not belong to form {self.policy_form}")
        if self.reported_date < self.claim_date:
            raise ValueError("reported_date cannot precede claim_date")
        if self.claim_date < self.policy_start_date:
            raise ValueError("claim_date precedes policy_start_date")
        if self.photo_descriptions and len(self.photo_descriptions) != len(self.photos):
            raise ValueError("photo_descriptions must be empty or hold one entry per photo")
        return self

    def to_claim(self, *, peril_claimed: PerilType = PerilType.UNKNOWN) -> Claim:
        """Build the `Claim` intake would produce for this case, without calling intake.

        Used to exercise a single downstream agent in isolation: the eval case already
        carries every field intake would have filled in, so a failure belongs to the agent
        under test rather than to the model call in front of it.

        Args:
            peril_claimed: The peril to record, when the test wants intake's reading
                supplied. Defaults to `UNKNOWN`, which makes the downstream agent classify
                the loss itself.

        Returns:
            A validated claim carrying the case's id as the claim id.
        """
        return Claim(
            claim_id=self.id,
            policy_number=self.policy_number,
            policy_form=self.policy_form,
            claimant_name=self.claimant_name,
            description=self.description,
            claim_date=self.claim_date,
            reported_date=self.reported_date,
            policy_start_date=self.policy_start_date,
            incident_location=self.incident_location,
            vehicle=self.vehicle,
            photo_paths=list(self.photos),
            photo_descriptions=list(self.photo_descriptions),
            police_report_number=self.police_report_number,
            peril_claimed=peril_claimed,
            prior_claims=list(self.prior_claims),
            policy_context=dict(self.policy_context),
        )

    def to_submission(self) -> ClaimSubmission:
        """Convert the case into the submission the graph expects."""
        return ClaimSubmission(
            policy_number=self.policy_number,
            description=self.description,
            claimant_name=self.claimant_name,
            claim_date=self.claim_date,
            reported_date=self.reported_date,
            policy_start_date=self.policy_start_date,
            incident_location=self.incident_location,
            vehicle=self.vehicle,
            photo_paths=list(self.photos),
            photo_descriptions=list(self.photo_descriptions),
            police_report_number=self.police_report_number,
            prior_claims=list(self.prior_claims),
            policy_context=dict(self.policy_context),
        )


class EvalDataset(StrictModel):
    """The whole of `evals/dataset.json`, validated on load."""

    schema_version: str
    description: str
    synthetic_data_notice: str
    policy_forms: dict[PolicyForm, PolicyFormInfo]
    label_definitions: dict[str, str]
    mix: dict[str, int]
    claims: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_dataset(self) -> Self:
        ids = [case.id for case in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("eval case ids must be unique")

        for bucket in EvalBucket:
            expected = self.mix.get(bucket.value)
            if expected is None:
                continue
            actual = sum(1 for case in self.claims if case.bucket is bucket)
            if actual != expected:
                raise ValueError(
                    f"mix claims {expected} {bucket.value} cases but {actual} are present"
                )

        expected_tricky = self.mix.get("tricky")
        if expected_tricky is not None:
            actual_tricky = sum(1 for case in self.claims if case.tricky)
            if actual_tricky != expected_tricky:
                raise ValueError(
                    f"mix claims {expected_tricky} tricky cases but {actual_tricky} are present"
                )
        return self

    @classmethod
    def load(cls, path: str | Path = "evals/dataset.json") -> EvalDataset:
        """Read and validate the eval dataset from disk.

        Args:
            path: Location of the dataset file, relative to the repo root by default.

        Returns:
            The validated dataset.
        """
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def by_id(self, case_id: str) -> EvalCase:
        """Look up a single case by id.

        Raises:
            KeyError: If no case carries that id.
        """
        for case in self.claims:
            if case.id == case_id:
                return case
        raise KeyError(case_id)

    def tricky_cases(self) -> list[EvalCase]:
        """The cases flagged as ambiguous or borderline."""
        return [case for case in self.claims if case.tricky]
