"""Adjudicator — terminal node that synthesizes every upstream report.

Produces a decision (APPROVE / DENY / ESCALATE), a payout estimate, a confidence score, and
a written justification that cites policy clauses.

Routing rule (non-negotiable): confidence < 0.75 OR payout > $5,000 OR fraud score > 40
sends the claim to the human review queue. Nothing auto-approves outside those bounds.

The same division of labour the other agents use applies here, and it matters most here:

* **Python decides.** The outcome, the payout, the confidence, and every escalation reason
  are computed from the upstream models by the functions below. The routing rule is an
  `if`, not a prompt — a threshold a model could talk itself past is not a threshold.
* **Claude explains.** The model is handed the decision that was already made and writes
  the justification the policyholder reads. It cannot change the outcome, and every clause
  it may cite has already been resolved against the policy index by the coverage agent.

Two asymmetries are deliberate:

1. **The escalation triggers guard payment, not paperwork.** A denial pays nothing, so a
   large estimate, a fraud score, or an appraiser asking for a second look does not turn a
   clean denial into an escalation. Low confidence still does: a wrong denial is the
   expensive mistake, and it is the one nobody appeals.
2. **Confidence rests only on the evidence the decision used.** A denial's confidence is
   the coverage determination's, because that is what decided it. A payment's confidence is
   the weakest of coverage, damage, and fraud, because a payment rests on all three.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import Field, ValidationError

from agents.llm import MessagesClient, call_tool, default_client
from config import get_settings
from schemas import (
    Claim,
    ClaimState,
    ClauseCitation,
    CostRange,
    CoverageOutcome,
    DamageReport,
    Decision,
    DecisionOutcome,
    FraudReport,
    PolicyCheck,
    StrictModel,
)

logger = logging.getLogger("claimpilot.adjudicator")

TOOL_NAME = "record_justification"

# Coverage outcomes that pay nothing, whatever the estimate says.
NON_PAYING_OUTCOMES = (CoverageOutcome.NOT_COVERED, CoverageOutcome.BELOW_DEDUCTIBLE)


# --------------------------------------------------------------------------------------
# Payout arithmetic
# --------------------------------------------------------------------------------------


class Payout(StrictModel):
    """What the claim pays, and the working that produced it."""

    range_usd: CostRange
    estimate_usd: float = Field(ge=0)
    basis: str = Field(min_length=1, description="One line of working, for the audit trail.")


def compute_payout(
    claim: Claim, policy_check: PolicyCheck, damage_report: DamageReport | None
) -> Payout:
    """Work out what this claim pays.

    The order of operations follows the settlement clauses: the loss is valued, capped at
    any stated sublimit, reduced for late notice, and only then is the deductible taken
    off. Legacy Plus states that order explicitly in §14.3; the other forms assume it.

    Args:
        claim: The parsed claim, for the vehicle's actual cash value.
        policy_check: The coverage determination — deductible, limit, notice reduction.
        damage_report: The damage assessment, or None when it did not run.

    Returns:
        The payout range, a single figure taken from its midpoint, and the working.
    """
    if policy_check.coverage_outcome is CoverageOutcome.NOT_COVERED:
        return Payout(
            range_usd=CostRange(low_usd=0, high_usd=0),
            estimate_usd=0.0,
            basis="The loss is not covered, so nothing is payable.",
        )

    if damage_report is None:
        return Payout(
            range_usd=CostRange(low_usd=0, high_usd=0),
            estimate_usd=0.0,
            basis="No damage assessment was produced, so no amount could be computed.",
        )

    steps: list[str] = []
    acv = claim.vehicle.acv_usd

    # A total loss is settled at the vehicle's value, not at what repairing it would cost.
    if damage_report.total_loss_likely and acv:
        loss = CostRange(low_usd=acv, high_usd=acv)
        steps.append(f"settled as a total loss at an actual cash value of ${acv:,.0f}")
    else:
        loss = damage_report.estimated_repair_cost
        steps.append(f"repair estimate ${loss.low_usd:,.0f}-${loss.high_usd:,.0f}")

    limit = policy_check.coverage_limit_usd
    if limit is not None and loss.high_usd > limit:
        loss = CostRange(low_usd=min(loss.low_usd, limit), high_usd=limit)
        steps.append(f"capped at the ${limit:,.0f} limit")

    reduction = policy_check.notice_reduction_pct
    if reduction:
        factor = 1 - reduction / 100
        loss = CostRange(low_usd=loss.low_usd * factor, high_usd=loss.high_usd * factor)
        steps.append(f"reduced {reduction:g}% for late notice")

    deductible = policy_check.effective_deductible_usd
    if policy_check.deductible_waived:
        steps.append(f"deductible of ${policy_check.deductible_usd:,.0f} waived")
    elif deductible:
        steps.append(f"less a ${deductible:,.0f} deductible")

    payable = CostRange(
        low_usd=max(0.0, loss.low_usd - deductible),
        high_usd=max(0.0, loss.high_usd - deductible),
    )

    if policy_check.coverage_outcome is CoverageOutcome.BELOW_DEDUCTIBLE:
        steps.append("the loss falls below the deductible, so nothing is payable")
        payable = CostRange(low_usd=0, high_usd=0)

    return Payout(
        range_usd=payable,
        estimate_usd=payable.midpoint_usd,
        basis=", ".join(steps) + ".",
    )


# --------------------------------------------------------------------------------------
# Confidence and routing
# --------------------------------------------------------------------------------------


def compute_confidence(
    policy_check: PolicyCheck, damage_report: DamageReport | None, fraud_report: FraudReport | None
) -> float:
    """How sure the decision is, given the evidence it rests on.

    A chain is worth its weakest link, so this is a minimum rather than an average: a
    coverage opinion held at 0.9 does not rescue a damage assessment held at 0.3, and
    averaging the two would produce a 0.6 that describes neither.

    **The fraud agent's own confidence is deliberately not in the minimum.** It measures
    something the other two do not: not "how sure am I of this reading" but "how sure am I
    that nothing is hidden" — a negative, which no amount of evidence settles. Across the
    eval set it came in between 0.35 and 0.60 on every claim, clean and fraudulent alike,
    while the policy agent ranged from 0.30 to 0.98 and discriminated properly. Taking the
    minimum over it therefore did not measure anything; it just held every claim in the
    book under the automation floor, so the floor stopped separating the sound files from
    the doubtful ones and the review queue filled with claims nobody had a concern about.

    The fraud dimension still reaches the decision, twice, and in terms that mean
    something: `escalation_reasons` escalates on `risk_score` crossing the configured
    threshold, and again when `consistency_pass_ran` is false and the score is a partial
    answer. What is dropped is only the agent's estimate of its own diffidence.

    Args:
        policy_check: The coverage determination.
        damage_report: The damage assessment, or None.
        fraud_report: The fraud assessment, or None. Accepted for signature stability and
            deliberately unused.

    Returns:
        The lower of the coverage and damage confidences. A denial does not use the damage
        report, so `adjudicate` passes None for it.
    """
    del fraud_report  # see the note above; the fraud dimension enters through the reasons
    scores = [policy_check.confidence]
    if damage_report is not None:
        scores.append(damage_report.confidence)
    return min(scores)


def escalation_reasons(
    *,
    confidence: float,
    payout: Payout,
    policy_check: PolicyCheck,
    damage_report: DamageReport | None,
    fraud_report: FraudReport | None,
) -> list[str]:
    """Every reason this claim must not be settled automatically.

    The first three are the routing rule from CLAUDE.md, read off `config.py` so the
    thresholds have one home. The rest are the upstream agents' own requests for a human,
    which the rule does not replace: an appraiser who says nobody has looked at this car is
    not overruled by a payout that happens to sit under $5,000.

    Args:
        confidence: The decision's confidence.
        payout: The computed payout.
        policy_check: The coverage determination.
        damage_report: The damage assessment, or None.
        fraud_report: The fraud assessment, or None.

    Returns:
        One sentence per reason, in the order a reviewer would want them.
    """
    settings = get_settings()
    reasons: list[str] = []

    if confidence < settings.min_confidence:
        reasons.append(
            f"Confidence in this decision is {confidence:.2f}, below the "
            f"{settings.min_confidence:.2f} floor for an automated settlement."
        )
    if payout.estimate_usd > settings.max_auto_payout_usd:
        reasons.append(
            f"The estimated payout of ${payout.estimate_usd:,.0f} exceeds the "
            f"${settings.max_auto_payout_usd:,.0f} ceiling for an automated settlement."
        )
    if fraud_report is not None and fraud_report.risk_score > settings.max_fraud_score:
        named = ", ".join(signal.code.value for signal in fraud_report.signals)
        reasons.append(
            f"The fraud risk score is {fraud_report.risk_score}, above the "
            f"{settings.max_fraud_score} threshold ({named})."
        )
    if fraud_report is not None and not fraud_report.consistency_pass_ran:
        reasons.append(
            "The fraud consistency pass could not run, so the risk score rests on the "
            "deterministic rules alone and the photograph-based indicators were never "
            "evaluated."
        )
    if policy_check.coverage_outcome is CoverageOutcome.UNDETERMINED:
        reasons.append(
            "Coverage could not be determined on the facts on file: "
            + " ".join(policy_check.open_questions)
        )
    if damage_report is not None and damage_report.requires_human_review:
        reasons.extend(damage_report.escalation_reasons)

    return list(dict.fromkeys(reasons))


def decide(
    policy_check: PolicyCheck, reasons: list[str]
) -> tuple[DecisionOutcome, list[str]]:
    """Turn a coverage outcome and a list of escalation reasons into a verdict.

    Args:
        policy_check: The coverage determination.
        reasons: Every reason not to settle automatically.

    Returns:
        The decision and the reasons that actually drove it. A denial keeps only the
        confidence reason, because the others describe a payment it is not making.
    """
    if policy_check.coverage_outcome is CoverageOutcome.NOT_COVERED:
        confidence_reasons = [reason for reason in reasons if reason.startswith("Confidence")]
        if confidence_reasons:
            return DecisionOutcome.ESCALATE, confidence_reasons
        return DecisionOutcome.DENY, []

    if reasons:
        return DecisionOutcome.ESCALATE, reasons
    return DecisionOutcome.APPROVE, []


# --------------------------------------------------------------------------------------
# The model's side of the boundary
# --------------------------------------------------------------------------------------


class _Justification(StrictModel):
    """What the model is asked for: prose, and nothing that changes the outcome."""

    justification: str = Field(min_length=1)


JUSTIFICATION_TOOL: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Record the written justification for a claim decision that has already been made. "
        "You are explaining the decision, not making it."
    ),
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "justification": {
                "type": "string",
                "description": (
                    "Four to eight sentences addressed to the policyholder, in plain "
                    "English. Say what the loss was, what the policy does about it, and how "
                    "the figure was arrived at. Name the clause references inline exactly as "
                    "they were given to you (e.g. 'STD-2026 §5.9.2'). Where the claim is "
                    "going to a human reviewer, say so and say why, without suggesting the "
                    "claimant has done anything wrong. Where it is denied, name the clause "
                    "that denies it and quote the words that do the work."
                ),
            }
        },
        "required": ["justification"],
    },
}

SYSTEM_PROMPT = (
    "You are the adjudicator for an auto insurance carrier, writing the letter that goes "
    "with a decision already reached. Your job is to explain it faithfully.\n\n"
    "Rules you work by:\n"
    "1. The decision, the payout, and the escalation reasons are given to you. Do not "
    "argue with them, hedge them, or imply a different outcome might follow.\n"
    "2. Cite only the clause references you were given, written exactly as they appear. "
    "Never invent a clause number.\n"
    "3. Show the arithmetic. A policyholder is entitled to see the estimate, the "
    "deductible, and any reduction that produced the figure.\n"
    "4. An escalation is not an accusation. Say the file is going to a human adjuster and "
    "why, in the neutral terms the reasons are written in. Never write that the claimant "
    "may have committed fraud, and never repeat a fraud indicator as though it were a "
    "finding.\n"
    "5. A denial states the clause and quotes the words that decide it, then stops. No "
    "consolation, no advice about future policies.\n"
    "6. Write to the claimant, not about them. Plain sentences, no jargon the form does not "
    "use, no padding."
)


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------


def _render_inputs(
    claim: Claim,
    policy_check: PolicyCheck,
    damage_report: DamageReport | None,
    fraud_report: FraudReport | None,
) -> str:
    """Everything the upstream agents established, as the writer sees it."""
    lines = [
        f"Claim id: {claim.claim_id}",
        f"Policy: {claim.policy_number} ({claim.policy_form.value})",
        f"Named insured: {claim.claimant_name}",
        f"Date of loss: {claim.claim_date}; reported {claim.days_to_report} day(s) later",
        f"Vehicle: {claim.vehicle}",
        "",
        "The claimant's own account:",
        claim.description.strip(),
        "",
        "COVERAGE (settled by the coverage examiner — do not revisit)",
        f"Outcome: {policy_check.coverage_outcome.value} for a "
        f"{policy_check.peril.value} loss",
        f"Deductible: ${policy_check.deductible_usd:,.0f}"
        + (
            f", waived — {policy_check.deductible_waiver_reason}"
            if policy_check.deductible_waived
            else ""
        ),
        f"Late-notice reduction: {policy_check.notice_reduction_pct:g}%",
        f"Examiner's reasoning: {policy_check.reasoning}",
    ]
    if policy_check.exclusions_applied:
        lines += [
            "Exclusions applied:",
            *(
                f"- {citation.reference}: {citation.note or citation.quote[:200]}"
                for citation in policy_check.exclusions_applied
            ),
        ]

    if damage_report is not None:
        lines += [
            "",
            "DAMAGE (settled by the appraiser — do not revisit)",
            f"Severity: {damage_report.severity.value}"
            + (" — likely a total loss" if damage_report.total_loss_likely else ""),
            f"Estimate: ${damage_report.estimated_repair_cost.low_usd:,.0f}"
            f"-${damage_report.estimated_repair_cost.high_usd:,.0f}",
            f"Basis: {damage_report.assessment_basis.value}, "
            f"{damage_report.photos_analyzed}/{damage_report.photos_provided} photograph(s) read",
        ]
        if damage_report.items:
            lines += [
                "Priced lines:",
                *(
                    f"- {item.label} ({item.severity.value}): "
                    f"${item.estimated_cost.low_usd:,.0f}-${item.estimated_cost.high_usd:,.0f}"
                    for item in damage_report.items
                ),
            ]

    if fraud_report is not None:
        lines += [
            "",
            "CLAIMS INTEGRITY (for your awareness — these are review triggers, not findings)",
            f"Risk score: {fraud_report.risk_score}"
            + (" — above the review threshold" if fraud_report.flagged else ""),
            f"Analyst's note: {fraud_report.narrative}",
        ]
    return "\n".join(lines)


def build_prompt(
    claim: Claim,
    policy_check: PolicyCheck,
    damage_report: DamageReport | None,
    fraud_report: FraudReport | None,
    outcome: DecisionOutcome,
    payout: Payout,
    confidence: float,
    reasons: list[str],
    citations: list[ClauseCitation],
    correction: str | None = None,
) -> str:
    """Render the user turn of the justification call.

    Args:
        claim: The parsed claim.
        policy_check: The coverage determination.
        damage_report: The damage assessment, or None.
        fraud_report: The fraud assessment, or None.
        outcome: The decision, already made.
        payout: The computed payout and its working.
        confidence: The decision's confidence.
        reasons: The escalation reasons, if any.
        citations: The clauses the justification may cite.
        correction: A problem with the previous attempt, when retrying.

    Returns:
        The prompt text.
    """
    decided = [
        f"Decision: {outcome.value}",
        f"Payout: ${payout.estimate_usd:,.0f} "
        f"(range ${payout.range_usd.low_usd:,.0f}-${payout.range_usd.high_usd:,.0f})",
        f"How the figure was reached: {payout.basis}",
        f"Confidence: {confidence:.2f}",
    ]
    if reasons:
        decided += ["Why it is going to a human reviewer:", *(f"- {reason}" for reason in reasons)]

    sections = [
        "THE FILE",
        _render_inputs(claim, policy_check, damage_report, fraud_report),
        "",
        "THE DECISION (already made — explain it, do not change it)",
        "\n".join(decided),
        "",
        "CLAUSES YOU MAY CITE (these and no others)",
        "\n".join(f"- {citation.reference}: {citation.quote[:400]}" for citation in citations),
        "",
        f"Write the justification and record it with the {TOOL_NAME} tool.",
    ]
    if correction:
        sections += [
            "",
            f"YOUR PREVIOUS ANSWER WAS REJECTED: {correction}",
            "Answer again, fixing that problem.",
        ]
    return "\n".join(sections)


# --------------------------------------------------------------------------------------
# Assembling the Decision
# --------------------------------------------------------------------------------------


def collect_citations(
    policy_check: PolicyCheck, fraud_report: FraudReport | None
) -> list[ClauseCitation]:
    """The clauses the decision rests on: coverage first, then any fraud indicator cited.

    Every citation here was resolved against the policy index by the agent that produced
    it, so the adjudicator never constructs one of its own.

    Args:
        policy_check: The coverage determination.
        fraud_report: The fraud assessment, or None.

    Returns:
        The deduplicated citations, exclusions first so a denial leads with its reason.
    """
    ordered = list(policy_check.exclusions_applied) + list(policy_check.citations)
    if fraud_report is not None:
        ordered += [signal.clause for signal in fraud_report.signals if signal.clause is not None]

    seen: set[str] = set()
    unique: list[ClauseCitation] = []
    for citation in ordered:
        key = f"{citation.form.value} {citation.clause}"
        if key not in seen:
            seen.add(key)
            unique.append(citation)
    return unique


def _compose_justification(
    claim: Claim,
    policy_check: PolicyCheck,
    outcome: DecisionOutcome,
    payout: Payout,
    reasons: list[str],
) -> str:
    """A justification written in Python, for when the model did not supply one.

    Flat and mechanical, and that is the point: a decision letter that failed to generate
    must still say what happened, in words the file supports.
    """
    references = ", ".join(
        citation.reference for citation in policy_check.citations
    ) or "the governing form"
    parts = [
        f"Claim {claim.claim_id} on policy {claim.policy_number} was assessed as a "
        f"{policy_check.peril.value} loss and the coverage position is "
        f"{policy_check.coverage_outcome.value} under {references}.",
        f"Payout: ${payout.estimate_usd:,.0f} — {payout.basis}",
        f"Decision: {outcome.value}.",
    ]
    if reasons:
        parts.append("This claim goes to a human adjuster because: " + " ".join(reasons))
    parts.append(
        "This justification was composed automatically because the drafting step did not "
        "complete; the figures and clauses above are the ones the decision was made on."
    )
    return " ".join(parts)


def _write_justification(
    claim: Claim,
    policy_check: PolicyCheck,
    damage_report: DamageReport | None,
    fraud_report: FraudReport | None,
    outcome: DecisionOutcome,
    payout: Payout,
    confidence: float,
    reasons: list[str],
    citations: list[ClauseCitation],
    client: MessagesClient | None,
    model: str,
    attempts: int,
) -> str:
    """Ask the model to write the decision letter, degrading to a composed one on failure."""
    try:
        client = client if client is not None else default_client()
    except RuntimeError as error:
        logger.warning("justification skipped for %s: %s", claim.claim_id, error)
        return _compose_justification(claim, policy_check, outcome, payout, reasons)

    correction: str | None = None
    for attempt in range(1, attempts + 1):
        try:
            raw = call_tool(
                client=client,
                model=model,
                system=SYSTEM_PROMPT,
                tool=JUSTIFICATION_TOOL,
                prompt=build_prompt(
                    claim,
                    policy_check,
                    damage_report,
                    fraud_report,
                    outcome,
                    payout,
                    confidence,
                    reasons,
                    citations,
                    correction,
                ),
                agent="adjudicator",
                max_tokens=1536,
                context={"claim_id": claim.claim_id, "decision": outcome.value},
            )
            return _Justification.model_validate(raw).justification.strip()
        except (ValueError, ValidationError) as error:
            correction = str(error)
            logger.warning(
                "justification attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )
        except Exception as error:  # noqa: BLE001 - transport failures degrade too
            logger.warning(
                "justification attempt %s/%s errored for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )

    return _compose_justification(claim, policy_check, outcome, payout, reasons)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def adjudicate(
    state: ClaimState,
    *,
    client: MessagesClient | None = None,
    model: str | None = None,
    attempts: int = 2,
) -> Decision:
    """Synthesize the upstream reports into a decision, a payout, and a justification.

    Args:
        state: The graph state, carrying the claim and whatever the upstream nodes
            produced.
        client: An Anthropic-shaped client for the justification. Defaults to one built
            from settings; tests inject a stub so the node runs offline.
        model: Model id for the justification call. Defaults to the configured text model.
        attempts: How many times to ask for the justification before composing one.

    Returns:
        A validated `Decision`.

    Raises:
        ValueError: If the state carries no claim or no coverage determination. Unlike the
            other agents this one cannot degrade: there is no honest decision to make about
            a claim whose coverage was never examined, and the graph does not route here
            without both.
    """
    claim, policy_check = state.claim, state.policy_check
    if claim is None or policy_check is None:
        raise ValueError(
            f"cannot adjudicate {state.run_id}: a claim and a coverage determination are "
            "required, and the graph should not have routed here without them"
        )

    damage_report, fraud_report = state.damage_report, state.fraud_report
    payout = compute_payout(claim, policy_check, damage_report)

    # A denial rests on the contract alone, so it is scored on the contract alone. Anything
    # that pays rests on all three reports and is scored on the weakest of them.
    denying = policy_check.coverage_outcome is CoverageOutcome.NOT_COVERED
    confidence = compute_confidence(
        policy_check,
        None if denying else damage_report,
        None if denying else fraud_report,
    )

    reasons = escalation_reasons(
        confidence=confidence,
        payout=payout,
        policy_check=policy_check,
        damage_report=damage_report,
        fraud_report=fraud_report,
    )
    outcome, driving_reasons = decide(policy_check, reasons)
    citations = collect_citations(policy_check, fraud_report)

    justification = _write_justification(
        claim,
        policy_check,
        damage_report,
        fraud_report,
        outcome,
        payout,
        confidence,
        driving_reasons,
        citations,
        client,
        model or get_settings().text_model,
        attempts,
    )

    payout_estimate = 0.0 if outcome is DecisionOutcome.DENY else payout.estimate_usd

    logger.info(
        json.dumps(
            {
                "event": "adjudication",
                "agent": "adjudicator",
                "claim_id": claim.claim_id,
                "decision": outcome.value,
                "coverage": policy_check.coverage_outcome.value,
                "payout_usd": round(payout_estimate, 2),
                "confidence": round(confidence, 3),
                "fraud_score": fraud_report.risk_score if fraud_report else 0,
                "escalation_reasons": len(driving_reasons),
            }
        )
    )

    return Decision(
        claim_id=claim.claim_id,
        decision=outcome,
        coverage_outcome=policy_check.coverage_outcome,
        payout_estimate_usd=payout_estimate,
        payout_range_usd=payout.range_usd if outcome is not DecisionOutcome.DENY else None,
        confidence=confidence,
        fraud_score=fraud_report.risk_score if fraud_report else 0,
        justification=justification,
        cited_clauses=citations,
        escalation_reasons=driving_reasons,
        requires_human_review=outcome is DecisionOutcome.ESCALATE,
    )
