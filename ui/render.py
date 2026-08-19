"""How each agent's output is drawn on screen.

One function per Pydantic model, so the app's layout code stays a list of calls and every
report is rendered the same way wherever it appears — a `Decision` looks identical in the
submission view and in the reviewer's queue, because it is the same function drawing it.

Nothing here reaches for state or services; each function takes a validated model and
writes to whatever Streamlit container it is called inside.
"""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from schemas import (
    Claim,
    ClauseCitation,
    CostRange,
    CoverageOutcome,
    DamageReport,
    Decision,
    DecisionOutcome,
    FraudReport,
    PolicyCheck,
    ReviewQueueItem,
    Severity,
)

# Emoji rather than colour alone, so the verdict is legible without relying on hue.
DECISION_ICONS: dict[DecisionOutcome, str] = {
    DecisionOutcome.APPROVE: "✅",
    DecisionOutcome.DENY: "⛔",
    DecisionOutcome.ESCALATE: "⚠️",
}

SEVERITY_ICONS: dict[Severity, str] = {
    Severity.UNVERIFIED: "❔",
    Severity.MINOR: "🟢",
    Severity.MODERATE: "🟡",
    Severity.SEVERE: "🟠",
    Severity.TOTAL_LOSS: "🔴",
}


def plain(text: str) -> str:
    """Escape dollar signs so Streamlit renders money as money, not as LaTeX.

    Streamlit's markdown treats `$` as a math delimiter, so a justification reading
    "a $500 deductible against a $4,200 estimate" silently renders the span between the
    two signs as an italic formula. Free text written by an agent is full of dollar
    amounts, so it has to be escaped before it reaches `st.write` or `st.markdown`.
    """
    return text.replace("$", r"\$")


def money(amount: float | None) -> str:
    """Format dollars the way a claims file does, or an em dash for nothing."""
    return "—" if amount is None else f"${amount:,.0f}"


def cost_range(value: CostRange | None) -> str:
    """Format a low–high estimate."""
    return "—" if value is None else f"{money(value.low_usd)} – {money(value.high_usd)}"


def when(moment: datetime | None) -> str:
    """Format a timestamp to the minute, in UTC."""
    return "—" if moment is None else moment.strftime("%Y-%m-%d %H:%M UTC")


def citations(items: list[ClauseCitation], *, empty: str = "No clauses cited.") -> None:
    """Draw clause citations, each quoting the contract language it rests on."""
    if not items:
        st.caption(empty)
        return
    for citation in items:
        with st.expander(f"{citation.reference} · {citation.form.value}"):
            st.markdown(f"> {citation.quote}")
            if citation.note:
                st.caption(citation.note)


# --------------------------------------------------------------------------------------
# Agent outputs
# --------------------------------------------------------------------------------------


def claim_summary(claim: Claim) -> None:
    """Draw the structured claim intake extracted from the submission."""
    left, right = st.columns(2)
    with left:
        st.markdown(
            f"**Claim** `{claim.claim_id}`  \n"
            f"**Policy** `{claim.policy_number}` ({claim.policy_form.value})  \n"
            f"**Claimant** {claim.claimant_name}  \n"
            f"**Peril claimed** {claim.peril_claimed.value}"
        )
    with right:
        vehicle = claim.vehicle
        described = " ".join(
            str(part) for part in (vehicle.year, vehicle.make, vehicle.model) if part
        )
        st.markdown(
            f"**Date of loss** {claim.claim_date}  \n"
            f"**Reported** {claim.reported_date}  \n"
            f"**Vehicle** {described or '—'}"
            + (f" · ACV {money(vehicle.acv_usd)}" if vehicle.acv_usd else "")
            + "  \n"
            f"**Location** {claim.incident_location or '—'}"
        )

    if claim.extracted_facts:
        st.markdown("**Facts intake read out of the description**")
        for fact in claim.extracted_facts:
            st.markdown(f"- {fact}")


def policy_check(check: PolicyCheck) -> None:
    """Draw the coverage determination and the clauses it cites."""
    icon = {
        CoverageOutcome.COVERED: "✅",
        CoverageOutcome.PARTIALLY_COVERED: "🟡",
        CoverageOutcome.BELOW_DEDUCTIBLE: "🟡",
        CoverageOutcome.NOT_COVERED: "⛔",
        CoverageOutcome.UNDETERMINED: "❔",
    }[check.coverage_outcome]
    st.markdown(f"### {icon} {check.coverage_outcome.value.replace('_', ' ').title()}")

    columns = st.columns(4)
    columns[0].metric("Deductible", money(check.deductible_usd))
    columns[1].metric("Coverage limit", money(check.coverage_limit_usd))
    columns[2].metric("Total-loss threshold", f"{check.total_loss_threshold_pct or 0:.0f}%")
    columns[3].metric("Confidence", f"{check.confidence:.0%}")

    if check.deductible_waived:
        st.info(f"Deductible waived — {check.deductible_waiver_reason or 'no reason recorded'}")
    if check.notice_reduction_pct:
        st.warning(
            f"Late notice: the payout is reduced by {check.notice_reduction_pct:.0f}% "
            f"(notice was due within {check.notice_deadline_days} days)."
        )

    st.markdown("**Reasoning**")
    st.write(check.reasoning)

    st.markdown("**Clauses relied on**")
    citations(check.citations)

    if check.exclusions_applied:
        st.markdown("**Exclusions applied**")
        citations(check.exclusions_applied)

    if check.open_questions:
        st.markdown("**Open questions for a human**")
        for question in check.open_questions:
            st.markdown(f"- {question}")


def damage_report(report: DamageReport) -> None:
    """Draw the damage assessment: severity, line items, and what the photographs allowed."""
    icon = SEVERITY_ICONS.get(report.severity, "•")
    st.markdown(f"### {icon} {report.severity.value.replace('_', ' ').title()}")

    columns = st.columns(4)
    columns[0].metric("Repair estimate", cost_range(report.estimated_repair_cost))
    columns[1].metric("Photos analysed", f"{report.photos_analyzed}/{report.photos_provided}")
    columns[2].metric("Assessed from", report.assessment_basis.value.replace("_", " "))
    columns[3].metric("Confidence", f"{report.confidence:.0%}")

    if report.total_loss_likely:
        st.warning("The estimate is at or above the policy's total-loss threshold.")

    if report.items:
        st.dataframe(
            [
                {
                    "Area": item.area,
                    "Damage": item.label,
                    "Severity": item.severity.value,
                    "Action": item.repair_action.value,
                    "Estimate": cost_range(item.estimated_cost),
                    "Confidence": f"{item.confidence:.0%}",
                }
                for item in report.items
            ],
            hide_index=True,
        )
    else:
        st.caption("No priceable damage items were identified.")

    if report.inconsistencies_with_description:
        st.markdown("**Where the photographs and the description disagree**")
        for note in report.inconsistencies_with_description:
            st.markdown(f"- {note}")

    if report.photos_unreadable:
        st.caption("Unreadable photographs: " + ", ".join(report.photos_unreadable))
    if report.escalation_reasons:
        st.markdown("**Reasons this wants a human**")
        for reason in report.escalation_reasons:
            st.markdown(f"- {reason}")
    if report.notes:
        st.caption(report.notes)


def fraud_report(report: FraudReport) -> None:
    """Draw the fraud risk score and every signal that contributed to it."""
    icon = "🚩" if report.flagged else "🟢"
    st.markdown(f"### {icon} Risk score {report.risk_score}/100")
    st.progress(report.risk_score / 100)

    columns = st.columns(3)
    columns[0].metric("Flagged", "Yes" if report.flagged else "No")
    columns[1].metric("Signals", len(report.signals))
    columns[2].metric("Confidence", f"{report.confidence:.0%}")

    st.write(report.narrative)

    if report.signals:
        st.markdown("**Signals**")
        for signal in report.signals:
            reference = f" · {signal.clause.reference}" if signal.clause else ""
            st.markdown(
                f"- **+{signal.points}** `{signal.code.value}` "
                f"({signal.source.value}{reference}) — {signal.detail}"
            )

    if report.duplicate_claim_ids:
        st.markdown("**Similar claims already on file:** " + ", ".join(report.duplicate_claim_ids))
    if not report.consistency_pass_ran:
        st.caption("The photograph/description consistency pass did not run on this claim.")


def decision(verdict: Decision) -> None:
    """Draw the adjudicator's verdict, its money, and its justification."""
    icon = DECISION_ICONS.get(verdict.decision, "•")
    banner = {
        DecisionOutcome.APPROVE: st.success,
        DecisionOutcome.DENY: st.error,
        DecisionOutcome.ESCALATE: st.warning,
    }[verdict.decision]
    banner(f"{icon}  **{verdict.decision.value.upper()}** — {verdict.claim_id}")

    columns = st.columns(4)
    columns[0].metric("Payout estimate", money(verdict.payout_estimate_usd))
    columns[1].metric("Coverage", verdict.coverage_outcome.value.replace("_", " "))
    columns[2].metric("Confidence", f"{verdict.confidence:.0%}")
    columns[3].metric("Fraud score", f"{verdict.fraud_score}/100")

    if verdict.payout_range_usd:
        st.caption(plain(f"Payout range: {cost_range(verdict.payout_range_usd)}"))

    st.markdown("**Justification**")
    st.write(plain(verdict.justification))

    if verdict.escalation_reasons:
        st.markdown("**Why this was escalated**")
        for reason in verdict.escalation_reasons:
            st.markdown(f"- {plain(reason)}")

    st.markdown("**Clauses cited**")
    citations(verdict.cited_clauses)
    st.caption(f"Decided {when(verdict.decided_at)}")


def follow_up_questions(questions: list[str]) -> None:
    """Draw the questions intake stopped on, when a submission was incomplete."""
    st.warning("Intake needs more information before this claim can be assessed.")
    for question in questions:
        st.markdown(f"- {question}")


def review_headline(item: ReviewQueueItem) -> str:
    """A one-line title for a queue entry, for use as an expander label."""
    status = "🕓 pending" if not item.is_resolved else f"✔️ {item.status.value}"
    return (
        f"{item.claim_id} · {money(item.decision.payout_estimate_usd)} · "
        f"fraud {item.decision.fraud_score} · confidence {item.decision.confidence:.0%} · {status}"
    )


def review_resolution(item: ReviewQueueItem) -> None:
    """Draw what a human decided on a claim, once one has."""
    outcome = item.final_decision.value.upper() if item.final_decision else "—"
    st.markdown(
        f"**Human outcome** {outcome} · **paid** {money(item.final_payout_usd)}  \n"
        f"**Reviewer** {item.reviewer or 'unnamed'} · {when(item.resolved_at)}"
    )
    if item.reviewer_note:
        st.markdown("**Reviewer's note**")
        st.write(item.reviewer_note)
