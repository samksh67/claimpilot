"""Run the damage assessment agent against real photographs, or against the eval set.

`tests/test_damage_assessment.py` proves the plumbing: files are encoded, categories are
resolved, estimates add up, a claim with no photograph comes back unverified. None of that
tells you whether Claude can look at a crumpled fender and say `fender_replace`. This
script does, in two modes:

    python evals/run_damage_check.py --photos front.jpg side.jpg wheel.jpg
    python evals/run_damage_check.py                    # the eval claims, scored
    python evals/run_damage_check.py --ids CP-EVAL-029  # one claim, in full
    python evals/run_damage_check.py --json out.json    # machine-readable results

`--photos` builds a throwaway claim around the images you point at, so it works on
whatever you have downloaded — a Kaggle car-damage sample, a photo of your own car — and
prints the estimate the agent produced. The eval mode scores the agent against the labelled
severities instead, and reports how often the priced estimate covers the labelled payout.

Two numbers are reported per claim:

* **severity** — did the agent reach the labelled severity band? Cases labelled with no
  severity (CP-EVAL-029, the claim with no photograph) pass by coming back `unverified`.
* **payout** — does the estimate range overlap the labelled payout range? It is a loose
  check on purpose: the label is a payout after a deductible the damage agent knows
  nothing about, so a miss is a signal to read the case, not a failure.

It calls the live Anthropic API, so it needs a key in `.env`. The eval claims carry
placeholder photo paths with written captions, so eval mode exercises the caption fallback
rather than the vision model unless you have put real files at those paths.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:  # allow `python evals/run_damage_check.py` from anywhere
    sys.path.insert(0, str(ROOT_DIR))

from agents.damage_assessment import assess_damage  # noqa: E402
from repair_costs import load_repair_costs  # noqa: E402
from schemas import (  # noqa: E402
    AssessmentBasis,
    Claim,
    CostRange,
    DamageReport,
    EvalCase,
    EvalDataset,
    PerilType,
    PolicyForm,
    Severity,
    StrictModel,
    Vehicle,
)


class CaseResult(StrictModel):
    """One scored claim."""

    case_id: str
    expected_severity: Severity | None
    actual_severity: Severity
    expected_payout: CostRange | None
    estimate: CostRange
    basis: AssessmentBasis
    photos_analyzed: int
    total_loss_likely: bool
    escalated: bool
    items: list[str]
    inconsistencies: list[str]
    confidence: float
    seconds: float

    @property
    def severity_ok(self) -> bool:
        """Whether the severity matched the label.

        An unlabelled severity is the dataset saying "nobody could establish this", so the
        agent passes by saying the same thing.
        """
        if self.expected_severity is None:
            return self.actual_severity is Severity.UNVERIFIED
        return self.actual_severity is self.expected_severity

    @property
    def payout_ok(self) -> bool:
        """Whether the estimate range overlaps the labelled payout range."""
        if self.expected_payout is None:
            return True
        return (
            self.estimate.low_usd <= self.expected_payout.high_usd
            and self.estimate.high_usd >= self.expected_payout.low_usd
        )


def claim_from_photos(paths: Sequence[str], description: str) -> Claim:
    """Build a throwaway claim around some image files.

    Args:
        paths: The photographs to assess.
        description: The narrative to assess them against.

    Returns:
        A claim carrying nothing but what the assessment needs. The policy number is a
        synthetic Standard-form one; the damage agent does not read it, but `Claim`
        requires a valid one.
    """
    today = date.today()
    return Claim(
        claim_id="CP-ADHOC-000000",
        policy_number="MMA-STD-000000",
        policy_form=PolicyForm.STANDARD,
        claimant_name="Ad-hoc Run",
        description=description,
        claim_date=today,
        reported_date=today,
        vehicle=Vehicle(),
        photo_paths=list(paths),
        peril_claimed=PerilType.UNKNOWN,
    )


def score(case: EvalCase, report: DamageReport, seconds: float) -> CaseResult:
    """Compare one report against the ground truth.

    Args:
        case: The labelled case.
        report: What the agent produced.
        seconds: Wall time for the assessment.

    Returns:
        The scored result.
    """
    return CaseResult(
        case_id=case.id,
        expected_severity=case.ground_truth.expected_severity,
        actual_severity=report.severity,
        expected_payout=case.ground_truth.expected_payout_usd,
        estimate=report.estimated_repair_cost,
        basis=report.assessment_basis,
        photos_analyzed=report.photos_analyzed,
        total_loss_likely=report.total_loss_likely,
        escalated=report.requires_human_review,
        items=[item.damage_type_id for item in report.items],
        inconsistencies=list(report.inconsistencies_with_description),
        confidence=report.confidence,
        seconds=seconds,
    )


def print_report(claim: Claim, report: DamageReport) -> None:
    """Print one damage report in full, for a hand run."""
    print(f"\nclaim            : {claim.claim_id}")
    print(f"severity         : {report.severity.value}")
    print(f"estimate         : ${report.estimated_repair_cost.low_usd:,.0f}-"
          f"${report.estimated_repair_cost.high_usd:,.0f}")
    print(f"basis            : {report.assessment_basis.value} "
          f"({report.photos_analyzed}/{report.photos_provided} photographs analysed)")
    print(f"total loss likely: {report.total_loss_likely}")
    print(f"confidence       : {report.confidence:.2f}")
    print("lines            :")
    for item in report.items:
        print(
            f"  {item.damage_type_id:<38} {item.severity.value:<11}"
            f"${item.estimated_cost.low_usd:>7,.0f}-${item.estimated_cost.high_usd:>8,.0f}"
            f"  ({item.confidence:.2f})"
        )
        if item.notes:
            print(f"      {item.notes}")
    for path in report.photos_unreadable:
        print(f"  unreadable     : {path}")
    for conflict in report.inconsistencies_with_description:
        print(f"  inconsistency  : {conflict}")
    for reason in report.escalation_reasons:
        print(f"  escalation     : {reason}")
    if report.notes:
        print(f"notes            : {report.notes}")


def print_table(results: list[CaseResult]) -> None:
    """Print the per-claim result table."""
    header = (
        f"{'claim':<14}{'expected':<12}{'actual':<12}{'sev':<6}"
        f"{'estimate':<22}{'payout':<7}{'basis':<19}{'conf':<7}{'s':>5}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        estimate = (
            f"${result.estimate.low_usd:,.0f}-${result.estimate.high_usd:,.0f}"
        )
        print(
            f"{result.case_id:<14}"
            f"{(result.expected_severity.value if result.expected_severity else '-'):<12}"
            f"{result.actual_severity.value:<12}"
            f"{('ok' if result.severity_ok else 'MISS'):<6}"
            f"{estimate:<22}"
            f"{('ok' if result.payout_ok else 'MISS'):<7}"
            f"{result.basis.value:<19}{result.confidence:<7.2f}{result.seconds:>5.1f}"
        )


def print_summary(results: list[CaseResult]) -> None:
    """Print the aggregate line."""
    total = len(results)
    severity_ok = sum(1 for result in results if result.severity_ok)
    payout_ok = sum(1 for result in results if result.payout_ok)
    escalated = sum(1 for result in results if result.escalated)

    print(f"\n{'=' * 99}")
    print(f"severity accuracy   : {severity_ok}/{total} ({severity_ok / total:.0%})")
    print(f"estimate covers label: {payout_ok}/{total} ({payout_ok / total:.0%})")
    print(f"asked for a human   : {escalated}/{total}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the damage agent over some photographs or over the eval set."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photos", nargs="+", default=None, help="Assess these image files.")
    parser.add_argument(
        "--description",
        default="Assess the damage visible in these photographs.",
        help="The narrative to assess the photographs against, in --photos mode.",
    )
    parser.add_argument("--ids", nargs="+", default=None, help="Run specific eval case ids.")
    parser.add_argument("--json", default=None, help="Write the full results to a JSON file.")
    parser.add_argument("--dataset", default=str(ROOT_DIR / "evals" / "dataset.json"))
    args = parser.parse_args(argv)

    table = load_repair_costs()

    if args.photos:
        claim = claim_from_photos(args.photos, args.description)
        print(f"Damage assessment agent — {len(args.photos)} photograph(s)\n")
        report = assess_damage(claim, table=table)
        print_report(claim, report)
        return 0

    dataset = EvalDataset.load(args.dataset)
    wanted = set(args.ids or [])
    cases = [case for case in dataset.claims if not wanted or case.id in wanted]
    if not cases:
        print("no cases selected")
        return 1

    print(f"Damage assessment agent — {len(cases)} eval claim(s)\n")
    results: list[CaseResult] = []
    for case in cases:
        claim = case.to_claim()
        started = time.monotonic()
        report = assess_damage(
            claim,
            table=table,
            total_loss_threshold_pct=dataset.policy_forms[
                case.policy_form
            ].total_loss_threshold_pct,
        )
        results.append(score(case, report, time.monotonic() - started))
        if args.ids:
            print_report(claim, report)

    print_table(results)
    print_summary(results)

    if args.json:
        payload: list[dict[str, Any]] = [
            {
                **result.model_dump(mode="json"),
                "severity_ok": result.severity_ok,
                "payout_ok": result.payout_ok,
            }
            for result in results
        ]
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0 if all(result.severity_ok for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
