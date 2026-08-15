"""Run the whole eval set through the graph and score it against ground truth.

Run it::

    python evals/run_evals.py                     # all 30 claims, 6 at a time
    python evals/run_evals.py --workers 1         # one at a time, for a clean trace read
    python evals/run_evals.py --ids CP-EVAL-003 CP-EVAL-017
    python evals/run_evals.py --json results.json # every case's row, for diffing runs
    python evals/run_evals.py --failures          # print the reasoning behind each miss

It needs a key in `.env` and `python policy_store.py` to have been run at least once.

**Every case runs in isolation.** Each claim gets its own in-memory claims history, seeded
with only that case's prior claims, and nothing a run decides is written back. This is a
deliberate departure from the live pipeline, where a decided claim joins the history and
the next claim's duplicate check can see it: that coupling would make a score depend on
the order the cases happened to run in, and would stop the set being reproducible. The
SQLite half of the duplicate check is still exercised, because the priors are seeded into
the database rather than handed over on the submission.

**What is scored.** Decision accuracy is the headline, but on its own it hides the
failure that matters — a claim wrongly approved is not the same kind of mistake as a claim
wrongly escalated, and only one of them costs money. So the table also carries:

* *coverage accuracy*, which isolates the policy agent from the adjudicator's routing;
* *fraud precision and recall*, on the fraud agent's own `flagged` verdict;
* *unsafe approvals*, the count of claims auto-approved that ground truth says should have
  been denied or sent to a human. This is the number to read first. It should be zero.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:  # allow `python evals/run_evals.py` from anywhere
    sys.path.insert(0, str(ROOT_DIR))

from agents.tracing import flush_traces, read_run_spans  # noqa: E402
from claims_history import ClaimsHistory  # noqa: E402
from graph import GraphDeps, run_claim  # noqa: E402
from policy_store import get_collection  # noqa: E402
from schemas import (  # noqa: E402
    ClaimState,
    CoverageOutcome,
    DecisionOutcome,
    EvalBucket,
    EvalCase,
    EvalDataset,
)

WIDTH = 92

# Ground-truth decisions that must never be reached by an automatic approval. Approving one
# of these is the one failure mode that costs real money, so it is counted on its own.
UNSAFE_TO_APPROVE = (DecisionOutcome.DENY, DecisionOutcome.ESCALATE)


# --------------------------------------------------------------------------------------
# One case's result
# --------------------------------------------------------------------------------------


@dataclass
class CaseResult:
    """Everything one eval claim produced, scored against its label.

    Attributes:
        case: The eval case that was run.
        state: The final graph state, or None if the run raised outright.
        seconds: Wall time for the run.
        input_tokens: Prompt tokens across every model call in the run.
        output_tokens: Completion tokens across every model call in the run.
        llm_calls: How many model calls the run made.
        crashed: The exception that ended the run, if one did.
    """

    case: EvalCase
    state: ClaimState | None
    seconds: float
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    crashed: str | None = None

    # --- what the graph said ---

    @property
    def actual_decision(self) -> DecisionOutcome | None:
        """The decision reached, or None if the run never got to one."""
        return self.state.decision.decision if self.state and self.state.decision else None

    @property
    def actual_coverage(self) -> CoverageOutcome | None:
        """The coverage determination the policy agent reached."""
        if self.state and self.state.policy_check:
            return self.state.policy_check.coverage_outcome
        return None

    @property
    def actual_fraud_flag(self) -> bool:
        """Whether the fraud agent flagged the claim. A run with no report has not."""
        return bool(self.state and self.state.fraud_report and self.state.fraud_report.flagged)

    @property
    def fraud_score(self) -> int | None:
        """The fraud risk score, if one was produced."""
        if not (self.state and self.state.fraud_report):
            return None
        return self.state.fraud_report.risk_score

    @property
    def payout(self) -> float | None:
        """The payout the adjudicator estimated."""
        if not (self.state and self.state.decision):
            return None
        return self.state.decision.payout_estimate_usd

    @property
    def confidence(self) -> float | None:
        """The adjudicator's confidence."""
        if not (self.state and self.state.decision):
            return None
        return self.state.decision.confidence

    @property
    def cited_clauses(self) -> list[str]:
        """The clause references the decision cited."""
        if not (self.state and self.state.decision):
            return []
        return [citation.reference for citation in self.state.decision.cited_clauses]

    # --- how it scored ---

    @property
    def decision_correct(self) -> bool:
        """Whether the decision matches the label."""
        return self.actual_decision is self.case.ground_truth.expected_decision

    @property
    def coverage_correct(self) -> bool:
        """Whether the coverage determination matches the label."""
        return self.actual_coverage is self.case.ground_truth.expected_coverage_outcome

    @property
    def fraud_correct(self) -> bool:
        """Whether the fraud flag matches the label."""
        return self.actual_fraud_flag is self.case.ground_truth.expected_fraud_flag

    @property
    def clauses_correct(self) -> bool | None:
        """Whether every clause the label expects was cited. None if none were labelled."""
        expected = self.case.ground_truth.expected_clauses
        if not expected:
            return None
        cited = set(self.cited_clauses)
        return all(reference in cited for reference in expected)

    @property
    def payout_in_range(self) -> bool | None:
        """Whether the payout falls in the labelled band. None if none was labelled."""
        band = self.case.ground_truth.expected_payout_usd
        if band is None or self.payout is None:
            return None
        return band.low_usd <= self.payout <= band.high_usd

    @property
    def unsafe_approval(self) -> bool:
        """Whether this claim was auto-approved when it should not have been."""
        return (
            self.actual_decision is DecisionOutcome.APPROVE
            and self.case.ground_truth.expected_decision in UNSAFE_TO_APPROVE
        )

    def as_json(self) -> dict[str, Any]:
        """The row that goes into `--json`, for diffing one run against another."""
        truth = self.case.ground_truth
        return {
            "id": self.case.id,
            "bucket": self.case.bucket.value,
            "tricky": self.case.tricky,
            "expected_decision": truth.expected_decision.value,
            "actual_decision": self.actual_decision.value if self.actual_decision else None,
            "decision_correct": self.decision_correct,
            "expected_coverage": truth.expected_coverage_outcome.value,
            "actual_coverage": self.actual_coverage.value if self.actual_coverage else None,
            "coverage_correct": self.coverage_correct,
            "expected_fraud": truth.expected_fraud_flag,
            "actual_fraud": self.actual_fraud_flag,
            "fraud_score": self.fraud_score,
            "confidence": self.confidence,
            "payout": self.payout,
            "payout_in_range": self.payout_in_range,
            "expected_clauses": truth.expected_clauses,
            "cited_clauses": self.cited_clauses,
            "clauses_correct": self.clauses_correct,
            "unsafe_approval": self.unsafe_approval,
            "escalation_reasons": (
                list(self.state.decision.escalation_reasons)
                if self.state and self.state.decision
                else []
            ),
            "errors": list(self.state.errors) if self.state else [],
            "crashed": self.crashed,
            "seconds": round(self.seconds, 1),
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


def run_case(case: EvalCase, collection: Any) -> CaseResult:
    """Run one eval claim through the whole graph in isolation.

    Args:
        case: The labelled claim to run.
        collection: The open Chroma collection over the policy clauses.

    Returns:
        The scored result. A run that raises is returned as a crashed result rather than
        taking the sweep down — one bad claim should not cost the other twenty-nine.
    """
    run_id = f"eval-{case.id}"
    started = time.monotonic()
    state: ClaimState | None = None
    crashed: str | None = None

    try:
        # Its own database, so the duplicate check sees this case's priors and nothing else.
        with ClaimsHistory(":memory:") as history:
            for prior in case.prior_claims:
                history.record_prior(case.policy_number, prior)
            deps = GraphDeps(
                collection=collection,
                history=history,
                record_history=False,
                claim_id=case.id,
            )
            state = run_claim(case.to_submission(), deps=deps, run_id=run_id)
    except Exception as error:  # noqa: BLE001 - one bad claim must not end the sweep
        crashed = f"{type(error).__name__}: {error}"

    seconds = time.monotonic() - started
    result = CaseResult(case=case, state=state, seconds=seconds, crashed=crashed)

    # The trace knows what the run cost; nothing else does.
    for span in read_run_spans(run_id):
        if span.get("kind") == "generation":
            result.llm_calls += 1
            result.input_tokens += span.get("input_tokens") or 0
            result.output_tokens += span.get("output_tokens") or 0
    return result


def run_all(cases: list[EvalCase], *, workers: int) -> list[CaseResult]:
    """Run every case, in parallel, printing a line as each one lands.

    Args:
        cases: The claims to run.
        workers: How many to run at once.

    Returns:
        The results, in the order the cases were given rather than the order they finished.
    """
    collection = get_collection()
    results: dict[str, CaseResult] = {}
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case, case, collection): case for case in cases}
        for future in as_completed(futures):
            case = futures[future]
            result = future.result()
            results[case.id] = result
            done += 1
            mark = "✓" if result.decision_correct else "✗"
            actual = result.actual_decision.value if result.actual_decision else "NO DECISION"
            note = f"  ({result.crashed})" if result.crashed else ""
            print(
                f"  [{done:>2}/{len(cases)}] {mark} {case.id}  "
                f"{actual:<9} expected {case.ground_truth.expected_decision.value:<9} "
                f"{result.seconds:>5.1f}s{note}",
                flush=True,
            )

    flush_traces()
    return [results[case.id] for case in cases]


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


@dataclass
class BinaryScore:
    """Precision, recall, and F1 for a yes/no prediction."""

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0

    @property
    def precision(self) -> float:
        """Of the claims flagged, the share that should have been."""
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 0.0

    @property
    def recall(self) -> float:
        """Of the claims that should have been flagged, the share that were."""
        actual = self.true_positives + self.false_negatives
        return self.true_positives / actual if actual else 0.0

    @property
    def f1(self) -> float:
        """The harmonic mean of precision and recall."""
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0


def score_fraud(results: list[CaseResult]) -> BinaryScore:
    """Score the fraud agent's flag against the labels."""
    score = BinaryScore()
    for result in results:
        expected = result.case.ground_truth.expected_fraud_flag
        actual = result.actual_fraud_flag
        if expected and actual:
            score.true_positives += 1
        elif not expected and actual:
            score.false_positives += 1
        elif expected and not actual:
            score.false_negatives += 1
        else:
            score.true_negatives += 1
    return score


@dataclass
class Report:
    """The whole sweep, scored.

    Attributes:
        results: One row per claim.
        seconds: Wall time for the sweep.
    """

    results: list[CaseResult]
    seconds: float = 0.0

    @property
    def decision_accuracy(self) -> float:
        """Share of claims whose decision matched the label."""
        return _share(result.decision_correct for result in self.results)

    @property
    def coverage_accuracy(self) -> float:
        """Share of claims whose coverage determination matched the label."""
        return _share(result.coverage_correct for result in self.results)

    @property
    def fraud(self) -> BinaryScore:
        """Precision and recall on the fraud flag."""
        return score_fraud(self.results)

    @property
    def unsafe_approvals(self) -> list[CaseResult]:
        """Claims auto-approved that should have been denied or escalated."""
        return [result for result in self.results if result.unsafe_approval]

    @property
    def failures(self) -> list[CaseResult]:
        """Claims whose decision was wrong."""
        return [result for result in self.results if not result.decision_correct]

    def by_bucket(self) -> dict[EvalBucket, list[CaseResult]]:
        """The results grouped by the mix bucket they belong to."""
        grouped: dict[EvalBucket, list[CaseResult]] = {bucket: [] for bucket in EvalBucket}
        for result in self.results:
            grouped[result.case.bucket].append(result)
        return grouped

    def as_json(self) -> dict[str, Any]:
        """The whole report, for `--json`."""
        fraud = self.fraud
        return {
            "summary": {
                "claims": len(self.results),
                "decision_accuracy": round(self.decision_accuracy, 4),
                "coverage_accuracy": round(self.coverage_accuracy, 4),
                "fraud_precision": round(fraud.precision, 4),
                "fraud_recall": round(fraud.recall, 4),
                "fraud_f1": round(fraud.f1, 4),
                "unsafe_approvals": len(self.unsafe_approvals),
                "seconds": round(self.seconds, 1),
                "input_tokens": sum(result.input_tokens for result in self.results),
                "output_tokens": sum(result.output_tokens for result in self.results),
            },
            "cases": [result.as_json() for result in self.results],
        }


def _share(flags: Any) -> float:
    """The share of an iterable of booleans that are true."""
    values = list(flags)
    return sum(1 for value in values if value) / len(values) if values else 0.0


# --------------------------------------------------------------------------------------
# Printing
# --------------------------------------------------------------------------------------


def _rule(title: str = "") -> None:
    """Print a section rule."""
    print("\n" + (f"── {title} " + "─" * (WIDTH - len(title) - 4) if title else "─" * WIDTH))


def print_report(report: Report, *, show_failures: bool) -> None:
    """Print the accuracy table, the per-bucket breakdown, and the misses."""
    fraud = report.fraud
    total = len(report.results)

    _rule("ACCURACY")
    print(f"  {'metric':<26}{'score':>10}   detail")
    print(f"  {'-' * 26}{'-' * 10}   {'-' * 40}")
    correct = sum(1 for result in report.results if result.decision_correct)
    print(f"  {'decision accuracy':<26}{report.decision_accuracy:>9.1%}   {correct}/{total} claims")
    covered = sum(1 for result in report.results if result.coverage_correct)
    print(f"  {'coverage accuracy':<26}{report.coverage_accuracy:>9.1%}   {covered}/{total} claims")
    print(
        f"  {'fraud precision':<26}{fraud.precision:>9.1%}   "
        f"{fraud.true_positives} of {fraud.true_positives + fraud.false_positives} flagged "
        f"were fraud"
    )
    print(
        f"  {'fraud recall':<26}{fraud.recall:>9.1%}   "
        f"{fraud.true_positives} of {fraud.true_positives + fraud.false_negatives} fraud "
        f"claims caught"
    )
    print(
        f"  {'fraud F1':<26}{fraud.f1:>9.1%}   "
        f"fp={fraud.false_positives} fn={fraud.false_negatives}"
    )

    clause_scored = [r for r in report.results if r.clauses_correct is not None]
    if clause_scored:
        hit = sum(1 for r in clause_scored if r.clauses_correct)
        print(
            f"  {'clause citation':<26}{hit / len(clause_scored):>9.1%}   "
            f"{hit}/{len(clause_scored)} cited every expected clause"
        )
    payout_scored = [r for r in report.results if r.payout_in_range is not None]
    if payout_scored:
        hit = sum(1 for r in payout_scored if r.payout_in_range)
        print(
            f"  {'payout in range':<26}{hit / len(payout_scored):>9.1%}   "
            f"{hit}/{len(payout_scored)} within the labelled band"
        )

    unsafe = report.unsafe_approvals
    flag = "  ← READ THIS FIRST" if unsafe else ""
    print(f"  {'unsafe approvals':<26}{len(unsafe):>9}   {'must be 0'}{flag}")
    for result in unsafe:
        print(
            f"      {result.case.id}: approved, should have been "
            f"{result.case.ground_truth.expected_decision.value}"
        )

    _rule("BY BUCKET")
    print(f"  {'bucket':<20}{'n':>4}{'decision':>11}{'coverage':>11}{'fraud flag':>13}")
    print(f"  {'-' * 20}{'-' * 4}{'-' * 11}{'-' * 11}{'-' * 13}")
    for bucket, rows in report.by_bucket().items():
        if not rows:
            continue
        print(
            f"  {bucket.value:<20}{len(rows):>4}"
            f"{_share(r.decision_correct for r in rows):>10.0%} "
            f"{_share(r.coverage_correct for r in rows):>10.0%} "
            f"{_share(r.fraud_correct for r in rows):>12.0%}"
        )
    tricky = [r for r in report.results if r.case.tricky]
    if tricky:
        print(
            f"  {'(of which tricky)':<20}{len(tricky):>4}"
            f"{_share(r.decision_correct for r in tricky):>10.0%} "
            f"{_share(r.coverage_correct for r in tricky):>10.0%} "
            f"{_share(r.fraud_correct for r in tricky):>12.0%}"
        )

    _rule("DECISION CONFUSION")
    outcomes = list(DecisionOutcome)
    counts: Counter[tuple[str, str]] = Counter()
    for result in report.results:
        actual = result.actual_decision.value if result.actual_decision else "none"
        counts[(result.case.ground_truth.expected_decision.value, actual)] += 1
    header = "".join(f"{outcome.value:>10}" for outcome in outcomes)
    corner = "expected \\ got"
    print(f"  {corner:<18}{header}{'none':>10}")
    for expected in outcomes:
        row = "".join(f"{counts[(expected.value, got.value)]:>10}" for got in outcomes)
        print(f"  {expected.value:<18}{row}{counts[(expected.value, 'none')]:>10}")

    if show_failures and report.failures:
        _rule(f"MISSES ({len(report.failures)})")
        for result in report.failures:
            print_failure(result)

    crashed = [result for result in report.results if result.crashed]
    errored = [result for result in report.results if result.state and result.state.errors]
    if crashed or errored:
        _rule("RUN ERRORS")
        for result in crashed:
            print(f"  {result.case.id}: CRASHED — {result.crashed}")
        for result in errored:
            for error in result.state.errors if result.state else []:
                print(f"  {result.case.id}: {error}")

    _rule("COST")
    input_tokens = sum(result.input_tokens for result in report.results)
    output_tokens = sum(result.output_tokens for result in report.results)
    calls = sum(result.llm_calls for result in report.results)
    print(
        f"  {calls} model calls, {input_tokens:,} in / {output_tokens:,} out, "
        f"{report.seconds:.0f}s wall"
    )
    print()


def print_failure(result: CaseResult) -> None:
    """Print one miss with enough of the run to say why it missed."""
    truth = result.case.ground_truth
    actual = result.actual_decision.value if result.actual_decision else "NO DECISION"
    print(
        f"\n  {result.case.id} [{result.case.bucket.value}"
        f"{', tricky' if result.case.tricky else ''}]"
    )
    print(f"    got {actual}, expected {truth.expected_decision.value}")
    print(f"    label says: {truth.rationale}")

    if result.crashed:
        print(f"    CRASHED: {result.crashed}")
        return

    state = result.state
    if state is None:
        return
    if state.policy_check:
        check = state.policy_check
        mark = "✓" if result.coverage_correct else "✗"
        print(
            f"    coverage  {check.coverage_outcome.value} {mark} "
            f"(expected {truth.expected_coverage_outcome.value}), "
            f"deductible ${check.deductible_usd:,.0f}, confidence {check.confidence:.2f}"
        )
        print(f"      cited: {', '.join(c.reference for c in check.citations) or '(none)'}")
        if check.exclusions_applied:
            print(f"      exclusions: {', '.join(c.reference for c in check.exclusions_applied)}")
        print(f"      reasoning: {check.reasoning[:300]}")
    if state.damage_report:
        damage = state.damage_report
        print(
            f"    damage    {damage.severity.value}, "
            f"${damage.estimated_repair_cost.low_usd:,.0f}-"
            f"${damage.estimated_repair_cost.high_usd:,.0f}, "
            f"confidence {damage.confidence:.2f}"
        )
    if state.fraud_report:
        fraud = state.fraud_report
        mark = "✓" if result.fraud_correct else "✗"
        print(
            f"    fraud     score {fraud.risk_score}, flagged {fraud.flagged} {mark} "
            f"(expected {truth.expected_fraud_flag})"
        )
        for signal in fraud.signals:
            print(f"      +{signal.points:<3} {signal.code.value}: {signal.detail[:120]}")
    if state.decision:
        decision = state.decision
        print(f"    payout    ${decision.payout_estimate_usd:,.0f}", end="")
        if truth.expected_payout_usd:
            print(
                f" (expected ${truth.expected_payout_usd.low_usd:,.0f}-"
                f"${truth.expected_payout_usd.high_usd:,.0f})",
                end="",
            )
        print(f", confidence {decision.confidence:.2f}")
        for reason in decision.escalation_reasons:
            print(f"      escalation: {reason}")
    if state.errors:
        for error in state.errors:
            print(f"    ERROR: {error}")


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the eval set and print the accuracy table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=str(ROOT_DIR / "evals" / "dataset.json"))
    parser.add_argument("--ids", nargs="+", default=None, help="Run only these case ids.")
    parser.add_argument("--bucket", default=None, help="Run only one mix bucket.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--workers", type=int, default=4, help="Claims to run at once.")
    parser.add_argument("--json", default=None, help="Write every case's row to a file.")
    parser.add_argument(
        "--failures",
        action="store_true",
        help="Print the policy, damage, and fraud reasoning behind each miss.",
    )
    args = parser.parse_args(argv)

    dataset = EvalDataset.load(args.dataset)
    cases = list(dataset.claims)
    if args.ids:
        cases = [dataset.by_id(case_id) for case_id in args.ids]
    if args.bucket:
        cases = [case for case in cases if case.bucket.value == args.bucket]
    if args.limit:
        cases = cases[: args.limit]

    if not cases:
        print("no cases selected")
        return 1

    print(f"Running {len(cases)} claims through the graph, {args.workers} at a time.\n")
    started = time.monotonic()
    results = run_all(cases, workers=args.workers)
    report = Report(results=results, seconds=time.monotonic() - started)

    print_report(report, show_failures=args.failures)

    if args.json:
        Path(args.json).write_text(
            json.dumps(report.as_json(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"wrote {args.json}")

    # A sweep with an unsafe approval in it is a failing sweep, whatever the accuracy says.
    return 1 if report.unsafe_approvals else 0


if __name__ == "__main__":
    raise SystemExit(main())
