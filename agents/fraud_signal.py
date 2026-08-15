"""Fraud signal agent — deterministic rules plus an LLM consistency check.

The output is a 0-100 risk score with the named signals that produced it, and the split
between the two halves is the same one the policy and damage agents use:

* **Python counts.** Anything that is arithmetic on dates, money, or claim history is a
  rule: eight days between inception and the loss, three bumper claims at the same shop in
  eight months, a report filed forty days late, no police report on a third-party loss the
  form requires one for. These fire identically every time and can be audited by reading
  the function.
* **Claude reads.** Anything that needs someone to look at a narrative next to a set of
  photographs is the model's: rust in a break the claimant says happened on Tuesday,
  delivery bags in the boot on a trip described as personal, a mechanism the marks do not
  support. The model names a signal and how strongly the file supports it; it never
  supplies a number.

The line between them is drawn at *reading*, not at importance. The damage agent's list of
conflicts with the claimant's account is prose, so counting its entries is the model's job
and not a rule's — `check_damage_mismatch` says why at length, and it is the case worth
understanding before changing anything here.

**Scoring is Python's alone.** Each `FraudSignalCode` carries a weight in `SIGNAL_WEIGHTS`
and each signal carries a strength; points are weight × strength factor, and the score is
their capped sum. A model that came back convinced everything is fraud can therefore raise
the score only as far as the weight table lets it, and a reader can reconstruct any score
from the signal list by hand.

Two things this agent is careful *not* to do:

1. **It does not decide anything.** Every indicator in the policy forms says in terms that
   these things "do not establish fraud on their own but route a claim for additional
   investigation". A score over the threshold escalates a claim to a human; it never denies
   one. Denial belongs to the coverage agent and a clause.
2. **It does not read the damage report as evidence of honesty.** A claim with no photos
   scores low on photo-based signals because nobody looked, not because nothing is wrong.
   The report's confidence falls to say so.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any

from pydantic import Field, ValidationError

from agents.llm import MessagesClient, call_tool, default_client
from claims_history import DUPLICATE_WINDOW_DAYS, ClaimsHistory
from config import get_settings
from policy_store import fetch_clause
from schemas import (
    Claim,
    ClauseCitation,
    DamageReport,
    FraudReport,
    FraudSignal,
    FraudSignalCode,
    PerilType,
    PolicyCheck,
    PolicyForm,
    PriorClaim,
    Severity,
    SignalSource,
    StrictModel,
)

logger = logging.getLogger("claimpilot.fraud")

TOOL_NAME = "record_fraud_signals"

# The window every form's inception-proximity indicator is written against: "a loss
# reported within thirty (30) days of policy inception, of a coverage increase, or of a
# deductible reduction".
INCEPTION_WINDOW_DAYS = 30

# The window the late-report indicator is written against: "a loss reported more than
# thirty days after the alleged date of occurrence without a credible explanation".
LATE_REPORT_DAYS = 30

# Legacy Plus §15.3.4 asks about a loss reported *near* the boundary of its notice windows
# — "particularly a loss reported at 14 days that would be denied at 16". This is how near.
NOTICE_BOUNDARY_DAYS = 3

# Two descriptions sharing this share of their content words are treated as substantially
# similar. Deliberately loose: the duplicate indicator asks about "substantially similar
# facts, damage patterns, repair facilities, or claimants", and a near-miss here costs one
# escalation while a miss costs a repeat payout nobody looked at.
SIMILARITY_THRESHOLD = 0.2

# Words that carry no signal when comparing two claim descriptions.
STOPWORDS = frozenset(
    """
    a an and are as at back be been but by car for from had has have i in is it its me my
    of on or our that the their them there they this to up us was we were what when which
    with you your no not been after before again same like other another vehicle claim
    reported damage damaged
    """.split()
)


# --------------------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------------------


class Strength(StrictModel):
    """How firmly the file supports a signal, and what that does to its points."""

    name: str
    factor: float = Field(gt=0, le=1)


WEAK = Strength(name="weak", factor=0.4)
MODERATE = Strength(name="moderate", factor=0.7)
STRONG = Strength(name="strong", factor=1.0)

STRENGTHS: dict[str, Strength] = {level.name: level for level in (WEAK, MODERATE, STRONG)}

# The most any one indicator can contribute. The escalation threshold is 40 (config.py),
# so a single strong indicator never escalates a claim on its own — which is exactly what
# the forms say these indicators do. Two of them together do.
SIGNAL_WEIGHTS: dict[FraudSignalCode, int] = {
    FraudSignalCode.POLICY_INCEPTION_PROXIMITY: 30,
    FraudSignalCode.COVERAGE_RECENTLY_ADDED: 35,
    FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH: 35,
    FraudSignalCode.DUPLICATE_CLAIM_HISTORY: 35,
    FraudSignalCode.LATE_REPORT: 20,
    FraudSignalCode.MISSING_POLICE_REPORT: 20,
    FraudSignalCode.ESTIMATE_OUT_OF_RANGE: 20,
    FraudSignalCode.PHOTO_WEATHERING_INCONSISTENT: 30,
    FraudSignalCode.PRE_EXISTING_DAMAGE: 30,
    FraudSignalCode.UNDISCLOSED_USE_INDICATOR: 35,
    FraudSignalCode.UNDISCLOSED_MODIFICATION: 20,
    FraudSignalCode.OTHER: 10,
}


def points_for(code: FraudSignalCode, strength: Strength) -> int:
    """The points one signal contributes.

    Args:
        code: The signal's code.
        strength: How firmly the file supports it.

    Returns:
        The weight for that code, scaled by the strength factor and rounded.
    """
    return round(SIGNAL_WEIGHTS.get(code, SIGNAL_WEIGHTS[FraudSignalCode.OTHER]) * strength.factor)


# --------------------------------------------------------------------------------------
# Per-form clauses
# --------------------------------------------------------------------------------------

# Which clause of which form each signal is cited under. Every form carries an
# "indicators warranting enhanced review" section; they are numbered differently and do not
# all cover the same ground, so a code with no entry on a form is reported without a
# citation rather than cited to something that does not say it.
FRAUD_CLAUSES: dict[PolicyForm, dict[FraudSignalCode, str]] = {
    PolicyForm.BASIC: {
        FraudSignalCode.POLICY_INCEPTION_PROXIMITY: "§9.4.1",
        FraudSignalCode.COVERAGE_RECENTLY_ADDED: "§9.4.1",
        FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH: "§9.4.2",
        FraudSignalCode.DUPLICATE_CLAIM_HISTORY: "§9.4.3",
        FraudSignalCode.LATE_REPORT: "§9.4.4",
        FraudSignalCode.ESTIMATE_OUT_OF_RANGE: "§9.4.5",
        FraudSignalCode.MISSING_POLICE_REPORT: "§9.4.6",
        FraudSignalCode.PHOTO_WEATHERING_INCONSISTENT: "§9.3",
        FraudSignalCode.PRE_EXISTING_DAMAGE: "§9.3",
        FraudSignalCode.UNDISCLOSED_USE_INDICATOR: "§9.2",
        FraudSignalCode.UNDISCLOSED_MODIFICATION: "§9.2",
    },
    PolicyForm.STANDARD: {
        FraudSignalCode.POLICY_INCEPTION_PROXIMITY: "§10.3.1",
        FraudSignalCode.COVERAGE_RECENTLY_ADDED: "§10.3.8",
        FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH: "§10.3.2",
        FraudSignalCode.DUPLICATE_CLAIM_HISTORY: "§10.3.3",
        FraudSignalCode.LATE_REPORT: "§10.3.4",
        FraudSignalCode.ESTIMATE_OUT_OF_RANGE: "§10.3.5",
        FraudSignalCode.MISSING_POLICE_REPORT: "§10.3.6",
        FraudSignalCode.PHOTO_WEATHERING_INCONSISTENT: "§10.3.7",
        FraudSignalCode.PRE_EXISTING_DAMAGE: "§10.2",
        FraudSignalCode.UNDISCLOSED_USE_INDICATOR: "§10.2",
        FraudSignalCode.UNDISCLOSED_MODIFICATION: "§10.2",
    },
    PolicyForm.PREMIUM: {
        FraudSignalCode.POLICY_INCEPTION_PROXIMITY: "§12.3.1",
        FraudSignalCode.COVERAGE_RECENTLY_ADDED: "§12.3.1",
        FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH: "§12.3.2",
        FraudSignalCode.DUPLICATE_CLAIM_HISTORY: "§12.3.3",
        FraudSignalCode.LATE_REPORT: "§12.3.4",
        FraudSignalCode.ESTIMATE_OUT_OF_RANGE: "§12.3.5",
        FraudSignalCode.MISSING_POLICE_REPORT: "§12.3.6",
        FraudSignalCode.PHOTO_WEATHERING_INCONSISTENT: "§12.3.7",
        FraudSignalCode.PRE_EXISTING_DAMAGE: "§12.2",
        FraudSignalCode.UNDISCLOSED_USE_INDICATOR: "§12.2",
        FraudSignalCode.UNDISCLOSED_MODIFICATION: "§12.2",
    },
    PolicyForm.LEGACY_PLUS: {
        FraudSignalCode.POLICY_INCEPTION_PROXIMITY: "§15.3.1",
        FraudSignalCode.COVERAGE_RECENTLY_ADDED: "§15.3.1",
        FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH: "§15.3.2",
        FraudSignalCode.DUPLICATE_CLAIM_HISTORY: "§15.3.3",
        FraudSignalCode.LATE_REPORT: "§15.3.4",
        FraudSignalCode.MISSING_POLICE_REPORT: "§6.3",
        FraudSignalCode.PRE_EXISTING_DAMAGE: "§15.2",
        FraudSignalCode.UNDISCLOSED_USE_INDICATOR: "§15.3.8",
        FraudSignalCode.UNDISCLOSED_MODIFICATION: "§15.3.5",
    },
}


class PoliceReportRule(StrictModel):
    """When one form requires a police report, and what clause says so."""

    clause: str
    threshold_usd: float | None = Field(
        default=None, description="Damage above this requires a report; None where no figure."
    )
    third_party_triggers: bool = True
    description: str


POLICE_REPORT_RULES: dict[PolicyForm, PoliceReportRule] = {
    PolicyForm.BASIC: PoliceReportRule(
        clause="§6.3",
        threshold_usd=3000.0,
        description="a loss involving a third party, an injury, or damage exceeding $3,000",
    ),
    PolicyForm.STANDARD: PoliceReportRule(
        clause="§8.3",
        threshold_usd=2500.0,
        description=(
            "a loss involving injury, a third party, theft, vandalism, or damage "
            "exceeding $2,500"
        ),
    ),
    PolicyForm.PREMIUM: PoliceReportRule(
        clause="§11.3",
        threshold_usd=5000.0,
        description=(
            "a loss involving injury, a third party, theft, vandalism, or damage "
            "exceeding $5,000"
        ),
    ),
    PolicyForm.LEGACY_PLUS: PoliceReportRule(
        clause="§6.3",
        threshold_usd=None,
        third_party_triggers=False,
        description=(
            "a theft or vandalism loss, which §6.3 requires be reported to law enforcement "
            "within 24 hours on pain of a 50% payment reduction"
        ),
    ),
}

# Facts in a narrative that would ordinarily generate a police report on any form.
POLICE_REPORT_FACTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), label)
    for pattern, label in (
        (r"\b(hit[- ]and[- ]run|drove off|left no note|did not stop|no note)\b", "a hit-and-run"),
        (r"\b(stolen|theft|stole|broke in|break-?in)\b", "a theft"),
        (r"\b(vandal|vandali[sz]ed|keyed|graffiti|slashed)\w*", "vandalism"),
        (r"\b(injur|hurt|ambulance|hospital|paramedic)\w*", "an injury"),
    )
)

# Where a mid-term coverage change is recorded on the declarations context, e.g.
# `comprehensive_added_on: 2026-02-02`.
COVERAGE_CHANGE_KEYS = re.compile(
    r"^(?P<what>.+?)_(?:added|increased|reduced|changed)_on$", re.IGNORECASE
)


# --------------------------------------------------------------------------------------
# Building a signal
# --------------------------------------------------------------------------------------


def _cite(form: PolicyForm, code: FraudSignalCode, collection: Any | None) -> ClauseCitation | None:
    """Look up the clause a signal is cited under, or None where the form has none.

    The quote comes from the policy index, never from this module: a signal that named a
    clause without the clause's own words would be the same unverifiable citation the
    policy agent refuses to write.
    """
    clause = FRAUD_CLAUSES.get(form, {}).get(code)
    if clause is None:
        return None
    try:
        hit = fetch_clause(f"{form.value} {clause}", collection=collection)
    except Exception as error:  # noqa: BLE001 - an unavailable index costs a citation, not a run
        logger.warning("could not fetch %s %s for a fraud signal: %s", form.value, clause, error)
        return None
    return hit.as_citation() if hit is not None else None


def _signal(
    code: FraudSignalCode,
    source: SignalSource,
    strength: Strength,
    detail: str,
    form: PolicyForm,
    collection: Any | None,
) -> FraudSignal:
    """Assemble one scored, cited signal."""
    return FraudSignal(
        code=code,
        source=source,
        detail=detail,
        points=points_for(code, strength),
        clause=_cite(form, code, collection),
    )


# --------------------------------------------------------------------------------------
# Deterministic rules
# --------------------------------------------------------------------------------------


def _tokens(text: str) -> set[str]:
    """The content words of a description, for comparing two claims."""
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {word for word in words if word not in STOPWORDS}


def similarity(left: str, right: str) -> float:
    """Jaccard overlap of two descriptions' content words, 0.0-1.0.

    Crude on purpose. The question the duplicate indicator asks is whether two claims share
    substantially similar facts, and word overlap answers it well enough on the short
    narratives claims actually carry — an embedding would add a dependency, a failure mode,
    and a number nobody could check by eye.

    Args:
        left: One description.
        right: The other.

    Returns:
        The share of distinct content words the two have in common.
    """
    first, second = _tokens(left), _tokens(right)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _matches_prior(claim: Claim, prior: PriorClaim) -> tuple[bool, str]:
    """Whether a prior claim resembles this one, and in what respect.

    Args:
        claim: The claim being assessed.
        prior: One earlier claim on the same policy.

    Returns:
        Whether it matches, and a phrase naming the resemblance.
    """
    facility = prior.repair_facility
    if facility and facility.lower() in claim.description.lower():
        return True, f"the same repair facility ({facility}) is named in both"

    overlap = similarity(claim.description, prior.description)
    if overlap >= SIMILARITY_THRESHOLD:
        return True, f"the two descriptions share {overlap:.0%} of their content words"
    return False, ""


def check_duplicate_history(
    claim: Claim, priors: list[PriorClaim]
) -> tuple[Strength | None, str, list[str]]:
    """Apply the duplicate-claim indicator: two or more similar claims in twelve months.

    Args:
        claim: The claim being assessed.
        priors: Every earlier claim on this policy inside the twelve-month window.

    Returns:
        The strength of the signal (None when it does not fire), the evidence, and the ids
        of the prior claims that resemble this one.
    """
    if not priors:
        return None, "", []

    matches: list[tuple[PriorClaim, str]] = []
    for prior in priors:
        matched, why = _matches_prior(claim, prior)
        if matched:
            matches.append((prior, why))
    matched_ids = [prior.claim_id for prior, _ in matches]

    if matches:
        # A third similar claim is a pattern; a second is a coincidence worth a look.
        strength = STRONG if len(matches) >= 2 else MODERATE
        detail = (
            f"{len(matches)} earlier claim(s) on this policy within {DUPLICATE_WINDOW_DAYS} days "
            f"resemble this one ({', '.join(matched_ids)}): "
            + "; ".join(why for _, why in matches)
            + "."
        )
        return strength, detail, matched_ids

    if len(priors) >= 2:
        # The indicator counts claims as well as resemblance: two in twelve months on one
        # policy is worth a look even when the narratives read differently.
        return (
            WEAK,
            f"{len(priors)} earlier claims on this policy within {DUPLICATE_WINDOW_DAYS} days "
            f"({', '.join(prior.claim_id for prior in priors)}), none closely resembling this "
            "loss.",
            [],
        )
    return None, "", []


def check_inception_proximity(claim: Claim) -> tuple[Strength | None, str]:
    """Apply the inception-proximity indicator: a loss inside 30 days of policy start."""
    days = claim.days_since_policy_start
    if days is None or days > INCEPTION_WINDOW_DAYS:
        return None, ""

    strength = STRONG if days <= 7 else (MODERATE if days <= 14 else WEAK)
    return strength, (
        f"The loss falls {days} day(s) after the policy incepted on {claim.policy_start_date}, "
        f"inside the {INCEPTION_WINDOW_DAYS}-day window the form names."
    )


def _coverage_changes(claim: Claim) -> list[tuple[str, date]]:
    """Mid-term coverage changes recorded on the declarations context, as (what, when)."""
    changes: list[tuple[str, date]] = []
    for key, value in claim.policy_context.items():
        match = COVERAGE_CHANGE_KEYS.match(str(key))
        if match is None:
            continue
        try:
            changed_on = date.fromisoformat(str(value))
        except (TypeError, ValueError):
            continue
        changes.append((match.group("what").replace("_", " "), changed_on))
    return changes


def check_coverage_recently_added(claim: Claim) -> tuple[Strength | None, str]:
    """Apply the recently-added-coverage indicator.

    Distinct from inception proximity, and on the Standard form (§10.3.8) a stronger
    indicator than it: a policy that has run for two years and acquires comprehensive cover
    nine days before its first comprehensive claim is a different pattern from a new policy.
    """
    changes = [
        (what, changed_on)
        for what, changed_on in _coverage_changes(claim)
        if 0 <= (claim.claim_date - changed_on).days <= INCEPTION_WINDOW_DAYS
    ]
    if not changes:
        return None, ""

    what, changed_on = min(changes, key=lambda entry: abs((claim.claim_date - entry[1]).days))
    days = (claim.claim_date - changed_on).days
    strength = STRONG if days <= 14 else MODERATE
    return strength, (
        f"{what.capitalize()} coverage was changed on {changed_on}, {days} day(s) before this "
        f"loss, on a policy that incepted on {claim.policy_start_date}."
    )


def check_late_report(
    claim: Claim, policy_check: PolicyCheck | None
) -> tuple[Strength | None, str]:
    """Apply the late-report indicator, including Legacy Plus's notice-boundary variant."""
    days = claim.days_to_report

    if days > LATE_REPORT_DAYS:
        strength = STRONG if days > 2 * LATE_REPORT_DAYS else MODERATE
        return strength, (
            f"The loss was reported {days} days after it allegedly occurred, past the "
            f"{LATE_REPORT_DAYS}-day mark the indicator names."
        )

    # LGP-2019 §15.3.4 asks about a report landing just inside a deadline it would fail
    # just outside — "a loss reported at 14 days that would be denied at 16".
    deadline = policy_check.notice_deadline_days if policy_check else None
    if (
        claim.policy_form is PolicyForm.LEGACY_PLUS
        and deadline is not None
        and 0 < deadline - days <= NOTICE_BOUNDARY_DAYS
    ):
        return WEAK, (
            f"The loss was reported {days} days after it occurred, {deadline - days} day(s) "
            f"inside the {deadline}-day notice deadline that would otherwise deny it."
        )
    return None, ""


def check_police_report(
    claim: Claim, damage_report: DamageReport | None, policy_check: PolicyCheck | None
) -> tuple[Strength | None, str]:
    """Apply the missing-police-report indicator against this form's own requirement."""
    if claim.police_report_number or claim.police_report_path:
        return None, ""

    rule = POLICE_REPORT_RULES[claim.policy_form]
    haystack = "\n".join([claim.description, *claim.extracted_facts])
    reasons = [label for pattern, label in POLICE_REPORT_FACTS if pattern.search(haystack)]

    if rule.third_party_triggers and claim.third_party_involved:
        reasons.append("an identified third party")
    if claim.injuries_reported:
        reasons.append("a reported injury")

    peril = policy_check.peril if policy_check else claim.peril_claimed
    if not rule.third_party_triggers and peril is not PerilType.COMPREHENSIVE:
        # Legacy Plus attaches its requirement to theft and vandalism alone, so a collision
        # with no report is not an indicator on that form however large the estimate.
        reasons = [reason for reason in reasons if reason in ("a theft", "vandalism")]

    estimate = damage_report.estimated_repair_cost if damage_report else None
    over_threshold = (
        rule.threshold_usd is not None
        and estimate is not None
        and estimate.midpoint_usd > rule.threshold_usd
    )
    if over_threshold and estimate is not None:
        reasons.append(f"an estimate of ${estimate.midpoint_usd:,.0f}")

    if not reasons:
        return None, ""

    unique = list(dict.fromkeys(reasons))
    strength = MODERATE if len(unique) > 1 or over_threshold else WEAK
    return strength, (
        f"No police report number was supplied, although the file describes "
        f"{', '.join(unique)} — {rule.clause} requires a report for {rule.description}."
    )


def check_damage_mismatch(damage_report: DamageReport | None) -> tuple[Strength | None, str]:
    """Note that the appraiser recorded conflicts, without deciding how much they matter.

    This rule deliberately stops at `WEAK`, and it is the clearest illustration of where
    the line between the two halves of this agent falls. The appraiser's conflict list is
    free text, and counting free text is not arithmetic — a report can arrive with two
    entries, one saying the photographs contradict the mechanism and the other saying a
    detail checks out fine. Scoring that as two conflicts reads prose with a counter and
    reaches a number it has not earned.

    So the rule contributes a floor — someone wrote something in that field and a human
    should see it — and the consistency pass, which reads the entries and the captions
    behind them, decides whether the conflict is material. Where it agrees, its stronger
    signal replaces this one in the merge. Where the model call fails, the floor survives.
    """
    if damage_report is None or not damage_report.inconsistencies_with_description:
        return None, ""

    conflicts = damage_report.inconsistencies_with_description
    return WEAK, (
        f"The appraiser recorded {len(conflicts)} observation(s) where the photographs and "
        "the claimant's account may not agree, which are weighed rather than counted: "
        + "; ".join(conflicts)
        + "."
    )


def run_rules(
    claim: Claim,
    damage_report: DamageReport | None,
    policy_check: PolicyCheck | None,
    priors: list[PriorClaim],
    collection: Any | None,
) -> tuple[list[FraudSignal], list[str]]:
    """Run every deterministic rule over one claim.

    Args:
        claim: The claim produced by intake.
        damage_report: The damage agent's report, when it has run.
        policy_check: The policy agent's determination, when it has run.
        priors: Earlier claims on this policy inside the twelve-month window.
        collection: An open Chroma collection for clause citations, or None for the
            configured one.

    Returns:
        The rule signals, and the ids of prior claims that resemble this one.
    """
    form = claim.policy_form
    signals: list[FraudSignal] = []

    checks: list[tuple[FraudSignalCode, tuple[Strength | None, str]]] = [
        (FraudSignalCode.POLICY_INCEPTION_PROXIMITY, check_inception_proximity(claim)),
        (FraudSignalCode.COVERAGE_RECENTLY_ADDED, check_coverage_recently_added(claim)),
        (FraudSignalCode.LATE_REPORT, check_late_report(claim, policy_check)),
        (
            FraudSignalCode.MISSING_POLICE_REPORT,
            check_police_report(claim, damage_report, policy_check),
        ),
        (FraudSignalCode.DESCRIPTION_DAMAGE_MISMATCH, check_damage_mismatch(damage_report)),
    ]

    duplicate_strength, duplicate_detail, duplicate_ids = check_duplicate_history(claim, priors)
    checks.append(
        (FraudSignalCode.DUPLICATE_CLAIM_HISTORY, (duplicate_strength, duplicate_detail))
    )

    for code, (strength, detail) in checks:
        if strength is not None:
            signals.append(_signal(code, SignalSource.RULE, strength, detail, form, collection))

    return signals, duplicate_ids


# --------------------------------------------------------------------------------------
# The model's side of the boundary
# --------------------------------------------------------------------------------------


class _ModelSignal(StrictModel):
    """One signal the model says the file supports."""

    code: FraudSignalCode
    strength: str
    detail: str = Field(min_length=1)


class _Assessment(StrictModel):
    """What the model is asked for. No score anywhere — points are Python's.

    `narrative` and `confidence` have no defaults for the same reason the other agents'
    required fields have none: an omission must fail validation and be asked about again
    rather than becoming a silent answer.
    """

    signals: list[_ModelSignal] = Field(default_factory=list)
    duplicate_claim_ids: list[str] = Field(default_factory=list)
    narrative: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


ASSESSMENT_TOOL: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Record the fraud indicators one auto insurance claim file supports. Name indicators "
        "and how firmly the evidence supports each; never state a risk score — the score is "
        "computed from your answer afterwards."
    ),
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "signals": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "code": {
                            "type": "string",
                            "enum": [code.value for code in FraudSignalCode],
                            "description": (
                                "Which named indicator this is. "
                                "'description_damage_mismatch': the mechanism described and "
                                "the damage shown do not agree. "
                                "'photo_weathering_inconsistent': rust, dirt, or weathering "
                                "in the damage that does not fit the stated date of loss. "
                                "'pre_existing_damage': damage that was there before this "
                                "loss, or before the policy started. "
                                "'undisclosed_use_indicator': something in the file points "
                                "at a use — delivery, rideshare, business — that the "
                                "claimant has not disclosed. "
                                "'undisclosed_modification': non-factory parts visible that "
                                "the Declarations do not show. "
                                "'estimate_out_of_range': the estimate is far outside what "
                                "the observed damage would normally cost. "
                                "'duplicate_claim_history': this loss resembles an earlier "
                                "claim on the same policy. "
                                "'other': a real indicator none of the above names."
                            ),
                        },
                        "strength": {
                            "type": "string",
                            "enum": list(STRENGTHS),
                            "description": (
                                "How firmly the file supports this indicator. 'strong': the "
                                "evidence is in the file and hard to explain innocently. "
                                "'moderate': the evidence is there but an innocent reading "
                                "exists. 'weak': it is worth noting and little more."
                            ),
                        },
                        "detail": {
                            "type": "string",
                            "description": (
                                "The evidence, in one or two sentences, quoting what is "
                                "actually in the file. An adjuster reading only this should "
                                "be able to check it. State the conflict; do not accuse "
                                "anyone of anything."
                            ),
                        },
                    },
                    "required": ["code", "strength", "detail"],
                },
                "description": (
                    "One entry per indicator the file supports. An empty list is the right "
                    "answer for a claim that reads as ordinary — most claims are."
                ),
            },
            "duplicate_claim_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Ids of prior claims on this policy that this loss resembles, if any "
                    "were listed for you."
                ),
            },
            "narrative": {
                "type": "string",
                "description": (
                    "Two to four sentences an adjuster could read instead of the file: what "
                    "if anything is odd about this claim, and what an investigator should "
                    "check first. Say plainly when nothing is odd."
                ),
            },
            "confidence": {
                "type": "number",
                "description": (
                    "How sure you are of this assessment as a whole. 0.9+ when the file is "
                    "complete enough to judge. Below 0.5 when the evidence you would need — "
                    "photographs, claim history, declarations — is missing, whether or not "
                    "you found anything."
                ),
            },
        },
        "required": ["signals", "narrative", "confidence"],
    },
}

SYSTEM_PROMPT = (
    "You are a claims integrity analyst for an auto insurance carrier. You read one claim "
    "file — the claimant's account, what the photographs were found to show, the "
    "declarations, and the claim history — and you record the fraud indicators the file "
    "actually supports.\n\n"
    "Rules you work by:\n"
    "1. Most claims are honest. An empty signal list is a normal answer and a good one. "
    "Inventing an indicator to look diligent costs an honest policyholder a delay and "
    "costs the next real signal its credibility.\n"
    "2. Record evidence, not suspicion. Every signal must point at something in the file: a "
    "date, a photograph finding, a line in the declarations, an earlier claim. 'It feels "
    "off' is not a signal.\n"
    "3. You do not decide the claim. These indicators route a file for review; they never "
    "deny it. Nothing you write should read as a finding that anyone lied.\n"
    "4. Do not restate the deterministic signals you are shown. Those are already counted. "
    "Name one again only if you have separate evidence for it that the rule did not use, "
    "and say what that evidence is. The one exception is "
    "'description_damage_mismatch': the rule only records that the appraiser wrote "
    "something in the conflicts field, and how much any of it matters is your judgement, "
    "so always weigh those entries yourself. An entry that turns out to describe no "
    "conflict at all — a detail the appraiser checked and found consistent — is not a "
    "signal, and you should leave it out.\n"
    "5. A poor claim is not a false one. Thin descriptions, missing paperwork, and bad "
    "photography are ordinary. Score what the evidence shows, not what it fails to show.\n"
    "6. Where no photograph was assessed, you cannot judge whether the damage matches the "
    "account. Say so and lower your confidence rather than guessing in either direction.\n"
    "7. An innocent explanation that fits the facts as well as a guilty one makes the "
    "signal weak, not strong."
)


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------


def _render_claim(claim: Claim) -> str:
    """The claim as the integrity analyst sees it."""
    lines = [
        f"Claim id: {claim.claim_id}",
        f"Policy: {claim.policy_number} ({claim.policy_form.value})",
        f"Named insured: {claim.claimant_name}",
        f"Policy inception: {claim.policy_start_date or 'not supplied'}",
        f"Date of loss: {claim.claim_date}",
        f"Date reported: {claim.reported_date} ({claim.days_to_report} day(s) after the loss)",
        f"Location: {claim.incident_location or 'not supplied'}",
        f"Vehicle: {claim.vehicle}",
        f"Peril recorded at intake: {claim.peril_claimed.value}",
        f"Third party involved: {claim.third_party_involved}",
        f"Injuries reported: {claim.injuries_reported}",
        f"Police report: {claim.police_report_number or 'none supplied'}",
        "",
        "The claimant's own account:",
        claim.description.strip(),
    ]
    if claim.extracted_facts:
        lines += ["", "Facts recorded at intake:", *(f"- {fact}" for fact in claim.extracted_facts)]
    if claim.policy_context:
        lines += [
            "",
            "Declarations-page context (from our records, not the claimant):",
            json.dumps(claim.policy_context, indent=2, default=str),
        ]
    return "\n".join(lines)


def _render_damage(damage_report: DamageReport | None) -> str:
    """What the damage agent found, as evidence about the vehicle."""
    if damage_report is None:
        return "The damage assessment has not run. You have no findings about the vehicle."

    lines = [
        f"Basis: {damage_report.assessment_basis.value} "
        f"({damage_report.photos_analyzed} of {damage_report.photos_provided} photograph(s) "
        "assessed)",
        f"Overall severity: {damage_report.severity.value}",
        f"Estimate: ${damage_report.estimated_repair_cost.low_usd:,.0f}"
        f"-${damage_report.estimated_repair_cost.high_usd:,.0f}",
        f"Damage areas: {', '.join(damage_report.observed_damage_areas) or 'none recorded'}",
        f"Assessment confidence: {damage_report.confidence:.2f}",
    ]
    if damage_report.items:
        lines += [
            "",
            "Priced lines:",
            *(
                f"- {item.label} ({item.area}, {item.severity.value}): {item.notes or 'no note'}"
                for item in damage_report.items
            ),
        ]
    if damage_report.inconsistencies_with_description:
        lines += [
            "",
            "Conflicts the appraiser recorded between the photographs and the account:",
            *(f"- {conflict}" for conflict in damage_report.inconsistencies_with_description),
        ]
    if damage_report.notes:
        lines += ["", f"Appraiser's note: {damage_report.notes}"]
    if damage_report.severity is Severity.UNVERIFIED:
        lines += [
            "",
            "NOTE: nobody has assessed this vehicle. Any judgement about whether the damage "
            "matches the account is unavailable to you.",
        ]
    return "\n".join(lines)


def _render_priors(priors: list[PriorClaim]) -> str:
    """The claim history, as the duplicate check saw it."""
    if not priors:
        return "No earlier claims are on file for this policy inside the twelve-month window."
    return "\n".join(
        f"- {prior.claim_id} ({prior.claim_date}): {prior.description}"
        + (f" Repaired at {prior.repair_facility}." if prior.repair_facility else "")
        + (f" Paid ${prior.paid_usd:,.0f}." if prior.paid_usd else "")
        for prior in priors
    )


def _render_rules(signals: list[FraudSignal]) -> str:
    """The deterministic signals, so the model adds to them rather than repeating them."""
    if not signals:
        return "No deterministic rule fired on this claim."
    return "\n".join(f"- {signal.code.value}: {signal.detail}" for signal in signals)


def build_prompt(
    claim: Claim,
    policy_check: PolicyCheck | None,
    damage_report: DamageReport | None,
    priors: list[PriorClaim],
    rule_signals: list[FraudSignal],
    correction: str | None = None,
) -> str:
    """Render the user turn of the fraud assessment call.

    Args:
        claim: The parsed claim.
        policy_check: The coverage determination, when it has run.
        damage_report: The damage assessment, when it has run.
        priors: Earlier claims on this policy.
        rule_signals: What the deterministic rules already found.
        correction: A problem with the previous attempt, when retrying.

    Returns:
        The prompt text.
    """
    coverage = (
        f"{policy_check.coverage_outcome.value} under {policy_check.peril.value} "
        f"(confidence {policy_check.confidence:.2f})"
        if policy_check
        else "not yet determined"
    )
    sections = [
        "THE CLAIM",
        _render_claim(claim),
        "",
        f"COVERAGE POSITION: {coverage}",
        "",
        "WHAT THE APPRAISER FOUND",
        _render_damage(damage_report),
        "",
        "CLAIM HISTORY ON THIS POLICY",
        _render_priors(priors),
        "",
        "DETERMINISTIC SIGNALS ALREADY COUNTED (do not restate these)",
        _render_rules(rule_signals),
        "",
        f"Record the indicators this file supports with the {TOOL_NAME} tool.",
    ]
    if correction:
        sections += [
            "",
            f"YOUR PREVIOUS ANSWER WAS REJECTED: {correction}",
            "Answer again, fixing that problem.",
        ]
    return "\n".join(sections)


# --------------------------------------------------------------------------------------
# Assembling the FraudReport
# --------------------------------------------------------------------------------------


def _merge(signals: list[FraudSignal]) -> list[FraudSignal]:
    """Collapse signals sharing a code, keeping the strongest and both details.

    A rule and the model can reach the same indicator by different routes — the rule counts
    the appraiser's recorded conflicts, the model reads the photographs' captions itself.
    Both are worth keeping in the record, but counting the code twice would double a weight
    the table sets once.
    """
    merged: dict[FraudSignalCode, FraudSignal] = {}
    for signal in signals:
        existing = merged.get(signal.code)
        if existing is None:
            merged[signal.code] = signal
            continue
        strongest, other = (
            (existing, signal) if existing.points >= signal.points else (signal, existing)
        )
        also = f"{strongest.detail} Also noted ({other.source.value}): {other.detail}"
        merged[signal.code] = strongest.model_copy(update={"detail": also})
    return sorted(merged.values(), key=lambda signal: signal.points, reverse=True)


def _compose_narrative(claim: Claim, score: int, signals: list[FraudSignal]) -> str:
    """A narrative written in Python, for when the model did not supply one."""
    if not signals:
        return (
            f"No fraud indicator fired on {claim.claim_id}. The dates, the claim history, and "
            "the paperwork on file are consistent with the loss as described."
        )
    named = ", ".join(f"{signal.code.value} ({signal.points})" for signal in signals)
    return (
        f"{len(signals)} indicator(s) fired on {claim.claim_id} for a risk score of {score}: "
        f"{named}. None of them establishes fraud; together they are why this file wants a "
        "human look."
    )


def _assemble(
    claim: Claim,
    signals: list[FraudSignal],
    duplicate_ids: list[str],
    narrative: str,
    confidence: float,
    notes: list[str],
    *,
    consistency_pass_ran: bool = True,
) -> FraudReport:
    """Score the merged signals and build the validated report.

    Args:
        claim: The claim being scored.
        signals: The rule and model signals to merge.
        duplicate_ids: Prior claim ids this loss resembles.
        narrative: The model's narrative, or empty to compose one.
        confidence: The agent's confidence in its own reading.
        notes: Anything to append to the narrative.
        consistency_pass_ran: False when only the deterministic rules were applied, which
            the adjudicator turns into an escalation of its own.

    Returns:
        The validated report.
    """
    merged = _merge(signals)
    score = min(100, sum(signal.points for signal in merged))
    threshold = get_settings().max_fraud_score

    text = narrative.strip() or _compose_narrative(claim, score, merged)
    if notes:
        text = f"{text} ({' '.join(notes)})"

    return FraudReport(
        risk_score=score,
        flagged=score > threshold,
        signals=merged,
        duplicate_claim_ids=list(dict.fromkeys(duplicate_ids)),
        narrative=text,
        confidence=max(0.0, min(1.0, confidence)),
        consistency_pass_ran=consistency_pass_ran,
    )


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def _assess_with_retry(
    claim: Claim,
    policy_check: PolicyCheck | None,
    damage_report: DamageReport | None,
    priors: list[PriorClaim],
    rule_signals: list[FraudSignal],
    client: MessagesClient,
    model: str,
    attempts: int,
) -> tuple[_Assessment | None, Exception | None]:
    """Ask the model for its assessment, retrying once with the problem stated.

    Args:
        claim: The claim being assessed.
        policy_check: The coverage determination, when it has run.
        damage_report: The damage assessment, when it has run.
        priors: Earlier claims on this policy.
        rule_signals: What the deterministic rules already found.
        client: An Anthropic-shaped client.
        model: The model id to call.
        attempts: How many times to ask.

    Returns:
        The validated assessment and None, or None and the last error. This never raises:
        the caller falls back to the deterministic rules alone.
    """
    correction: str | None = None
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            raw = call_tool(
                client=client,
                model=model,
                system=SYSTEM_PROMPT,
                tool=ASSESSMENT_TOOL,
                prompt=build_prompt(
                    claim, policy_check, damage_report, priors, rule_signals, correction
                ),
                agent="fraud_signal",
                max_tokens=2048,
                context={"claim_id": claim.claim_id, "form": claim.policy_form.value},
            )
            return _Assessment.model_validate(raw), None
        except (ValueError, ValidationError) as error:
            last_error = error
            correction = str(error)
            logger.warning(
                "fraud assessment attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )
        except Exception as error:  # noqa: BLE001 - transport failures degrade too
            last_error = error
            logger.warning(
                "fraud assessment attempt %s/%s errored for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )

    return None, last_error


def gather_priors(claim: Claim, history: ClaimsHistory | None) -> list[PriorClaim]:
    """Every earlier claim on this policy, from the submission and from the database.

    A submission can carry `prior_claims` inline — that is how the eval set ships claim
    history without a seeded database — and the SQLite store holds whatever earlier runs
    recorded. Both are real history, so both are read, and ids seen twice are kept once.

    Args:
        claim: The claim being assessed.
        history: An open claims history, or None to skip the database half.

    Returns:
        The prior claims, most recent first.
    """
    priors: dict[str, PriorClaim] = {prior.claim_id: prior for prior in claim.prior_claims}

    if history is not None:
        try:
            stored = history.prior_claims(
                claim.policy_number, before=claim.claim_date, exclude_claim_id=claim.claim_id
            )
        except Exception as error:  # noqa: BLE001 - an unreadable history costs a check, not a run
            logger.warning("claim history unavailable for %s: %s", claim.claim_id, error)
            stored = []
        for prior in stored:
            priors.setdefault(prior.claim_id, prior)

    window_start = claim.claim_date.toordinal() - DUPLICATE_WINDOW_DAYS
    return sorted(
        (
            prior
            for prior in priors.values()
            if window_start <= prior.claim_date.toordinal() < claim.claim_date.toordinal()
        ),
        key=lambda prior: prior.claim_date,
        reverse=True,
    )


def score_fraud(
    claim: Claim,
    damage_report: DamageReport | None = None,
    *,
    policy_check: PolicyCheck | None = None,
    history: ClaimsHistory | None = None,
    client: MessagesClient | None = None,
    model: str | None = None,
    collection: Any | None = None,
    attempts: int = 2,
) -> FraudReport:
    """Score one claim for fraud risk, from deterministic rules and an LLM consistency pass.

    Args:
        claim: The claim produced by intake.
        damage_report: The damage agent's report. Optional, but the mismatch and
            weathering signals need it; without it the report says so and scores lower.
        policy_check: The coverage determination, used for the peril and the notice
            deadline. Optional.
        history: An open claims history for the duplicate check. Defaults to None, in which
            case only the `prior_claims` on the submission are consulted.
        client: An Anthropic-shaped client. Defaults to one built from settings; tests
            inject a stub so the node runs offline.
        model: Model id for the assessment call. Defaults to the configured text model.
        collection: An open Chroma collection for clause citations. Defaults to the
            configured persistent one.
        attempts: How many times to ask, counting the retry that carries a correction back
            to the model.

    Returns:
        A validated `FraudReport`. A failed model call degrades to the deterministic rules
        alone with a lowered confidence rather than raising: a claim is never dropped
        because a model call misbehaved.
    """
    model = model or get_settings().text_model
    priors = gather_priors(claim, history)
    rule_signals, duplicate_ids = run_rules(claim, damage_report, policy_check, priors, collection)

    logger.info(
        json.dumps(
            {
                "event": "fraud_rules",
                "agent": "fraud_signal",
                "claim_id": claim.claim_id,
                "form": claim.policy_form.value,
                "priors": len(priors),
                "signals": {signal.code.value: signal.points for signal in rule_signals},
            }
        )
    )

    notes: list[str] = []
    if damage_report is None:
        notes.append(
            "No damage assessment was available, so no photograph-based indicator could be "
            "evaluated."
        )

    try:
        client = client if client is not None else default_client()
    except RuntimeError as error:
        return _assemble(
            claim,
            rule_signals,
            duplicate_ids,
            "",
            0.5,
            [*notes, f"The consistency pass was skipped: {error}."],
            consistency_pass_ran=False,
        )

    assessment, failure = _assess_with_retry(
        claim, policy_check, damage_report, priors, rule_signals, client, model, attempts
    )
    if assessment is None:
        return _assemble(
            claim,
            rule_signals,
            duplicate_ids,
            "",
            0.5,
            [
                *notes,
                f"The consistency pass failed after {attempts} attempts ({failure}), so only "
                "the deterministic rules were applied.",
            ],
            consistency_pass_ran=False,
        )

    model_signals = [
        _signal(
            entry.code,
            SignalSource.LLM,
            STRENGTHS.get(entry.strength.lower(), MODERATE),
            entry.detail.strip(),
            claim.policy_form,
            collection,
        )
        for entry in assessment.signals
    ]

    confidence = assessment.confidence
    if damage_report is not None and damage_report.severity is Severity.UNVERIFIED:
        # Half the indicators in every form are about photographs. With none assessed, the
        # score is an answer to a smaller question than the one that was asked.
        confidence = min(confidence, 0.5)
        notes.append(
            "No photograph was assessed, so the photograph-based indicators could not be "
            "evaluated either way."
        )

    return _assemble(
        claim,
        rule_signals + model_signals,
        duplicate_ids + list(assessment.duplicate_claim_ids),
        assessment.narrative,
        confidence,
        notes,
    )
