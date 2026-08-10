"""Score the policy verification agent on its own, against the eval ground truth.

`evals/run_evals.py` will one day run the whole graph. This runs one node, which is what
you want while that node is being built: a wrong answer here is the policy agent's, not a
mistake inherited from intake or a fraud score that tipped the decision.

By default it selects the claims whose ground truth turns on an exclusion — every case
labelled `NOT_COVERED` or `PARTIALLY_COVERED`. Those are the ones a coverage agent has to
get right: approving a claim the contract does not cover is the expensive failure, and it
is the failure an eager model makes.

Three numbers are reported per claim:

* **outcome** — did the agent reach the labelled coverage outcome?
* **caught** — did it cite a *labelled* clause as the exclusion, rather than denying for a
  reason of its own invention? A denial under the wrong clause is a wrong denial.
* **recall** — what fraction of the labelled clauses appear anywhere in the citations.

Run it::

    python evals/run_policy_check.py                  # the exclusion claims
    python evals/run_policy_check.py --all            # all thirty
    python evals/run_policy_check.py --ids CP-EVAL-009
    python evals/run_policy_check.py --intake         # run intake first, as the graph will
    python evals/run_policy_check.py --json out.json  # machine-readable results

It calls the live Anthropic API and the persistent Chroma index, so it needs a key in
`.env` and `python policy_store.py` to have been run at least once.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:  # allow `python evals/run_policy_check.py` from anywhere
    sys.path.insert(0, str(ROOT_DIR))

from agents.intake import run_intake  # noqa: E402
from agents.policy_verification import verify_policy  # noqa: E402
from policy_store import get_collection  # noqa: E402
from schemas import (  # noqa: E402
    Claim,
    CoverageOutcome,
    EvalCase,
    EvalDataset,
    PolicyCheck,
    StrictModel,
)

# The outcomes that mean "an exclusion or a condition decided this claim".
EXCLUSION_OUTCOMES = {CoverageOutcome.NOT_COVERED, CoverageOutcome.PARTIALLY_COVERED}


class CaseResult(StrictModel):
    """One scored claim."""

    case_id: str
    form: str
    tricky: bool
    expected_outcome: CoverageOutcome
    actual_outcome: CoverageOutcome
    expected_clauses: list[str]
    cited_clauses: list[str]
    exclusion_clauses: list[str]
    matched_clauses: list[str]
    missed_clauses: list[str]
    caught_expected_exclusion: bool
    confidence: float
    open_questions: list[str]
    reasoning: str
    seconds: float

    @property
    def outcome_ok(self) -> bool:
        """Whether the coverage outcome matched the label."""
        return self.actual_outcome is self.expected_outcome

    @property
    def clause_recall(self) -> float:
        """Fraction of the labelled clauses the agent cited somewhere."""
        if not self.expected_clauses:
            return 1.0
        return len(self.matched_clauses) / len(self.expected_clauses)

    @property
    def passed(self) -> bool:
        """A pass needs the right outcome and, for a denial, the right reason."""
        if not self.outcome_ok:
            return False
        if self.expected_outcome in EXCLUSION_OUTCOMES:
            return self.caught_expected_exclusion
        return True


def select_cases(
    dataset: EvalDataset, *, ids: Sequence[str] | None, everything: bool
) -> list[EvalCase]:
    """Choose the claims to run.

    Args:
        dataset: The loaded eval dataset.
        ids: Explicit case ids, or None.
        everything: Run all thirty rather than only the exclusion claims.

    Returns:
        The selected cases in dataset order.
    """
    if ids:
        wanted = set(ids)
        return [case for case in dataset.claims if case.id in wanted]
    if everything:
        return list(dataset.claims)
    return [
        case
        for case in dataset.claims
        if case.ground_truth.expected_coverage_outcome in EXCLUSION_OUTCOMES
    ]


def build_claim(case: EvalCase, *, use_intake: bool) -> Claim:
    """Turn an eval case into the claim the policy agent receives.

    Args:
        case: The eval case.
        use_intake: Run the real intake agent first, as the graph will. Off by default so
            a failure here belongs to the policy agent alone.

    Returns:
        The claim.

    Raises:
        RuntimeError: If intake was asked for and returned follow-up questions instead.
    """
    if not use_intake:
        return case.to_claim()

    result = run_intake(case.to_submission(), claim_id=case.id)
    if result.claim is None:
        raise RuntimeError(f"intake blocked {case.id}: {result.follow_up_questions}")
    return result.claim


def score(case: EvalCase, check: PolicyCheck, seconds: float) -> CaseResult:
    """Compare one determination against the ground truth.

    Args:
        case: The labelled case.
        check: What the agent decided.
        seconds: Wall time for the determination.

    Returns:
        The scored result.
    """
    expected = list(case.ground_truth.expected_clauses)
    cited = [citation.reference for citation in check.citations]
    exclusions = [citation.reference for citation in check.exclusions_applied]
    matched = [reference for reference in expected if reference in cited]

    return CaseResult(
        case_id=case.id,
        form=case.policy_form.value,
        tricky=case.tricky,
        expected_outcome=case.ground_truth.expected_coverage_outcome,
        actual_outcome=check.coverage_outcome,
        expected_clauses=expected,
        cited_clauses=cited,
        exclusion_clauses=exclusions,
        matched_clauses=matched,
        missed_clauses=[reference for reference in expected if reference not in cited],
        caught_expected_exclusion=any(reference in exclusions for reference in expected),
        confidence=check.confidence,
        open_questions=list(check.open_questions),
        reasoning=check.reasoning,
        seconds=seconds,
    )


def print_table(results: list[CaseResult]) -> None:
    """Print the per-claim result table."""
    header = (
        f"{'claim':<14}{'form':<11}{'expected':<19}{'actual':<19}"
        f"{'out':<5}{'caught':<8}{'recall':<9}{'conf':<7}{'s':>5}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        caught = (
            ("yes" if result.caught_expected_exclusion else "NO")
            if result.expected_outcome in EXCLUSION_OUTCOMES
            else "-"
        )
        print(
            f"{result.case_id:<14}{result.form:<11}"
            f"{result.expected_outcome.value:<19}{result.actual_outcome.value:<19}"
            f"{'ok' if result.outcome_ok else 'MISS':<5}{caught:<8}"
            f"{len(result.matched_clauses)}/{len(result.expected_clauses):<7}"
            f"{result.confidence:<7.2f}{result.seconds:>5.1f}"
        )


def print_failures(results: list[CaseResult]) -> None:
    """Print the full record of every claim that did not pass."""
    failures = [result for result in results if not result.passed]
    if not failures:
        return

    print(f"\n{'=' * 88}\nFAILURES ({len(failures)})\n{'=' * 88}")
    for result in failures:
        print(f"\n{result.case_id}  [{result.form}]{'  (tricky)' if result.tricky else ''}")
        print(f"  expected outcome : {result.expected_outcome.value}")
        print(f"  actual outcome   : {result.actual_outcome.value}")
        print(f"  expected clauses : {', '.join(result.expected_clauses) or '(none)'}")
        print(f"  cited as exclusion: {', '.join(result.exclusion_clauses) or '(none)'}")
        print(f"  all citations    : {', '.join(result.cited_clauses)}")
        print(f"  missed           : {', '.join(result.missed_clauses) or '(none)'}")
        print(f"  confidence       : {result.confidence:.2f}")
        for question in result.open_questions:
            print(f"  open question    : {question}")
        print("  reasoning        :")
        for line in result.reasoning.splitlines():
            print(f"    {line}")


def print_summary(results: list[CaseResult]) -> None:
    """Print the aggregate line."""
    total = len(results)
    outcome_ok = sum(1 for result in results if result.outcome_ok)
    passed = sum(1 for result in results if result.passed)
    exclusion_cases = [r for r in results if r.expected_outcome in EXCLUSION_OUTCOMES]
    caught = sum(1 for result in exclusion_cases if result.caught_expected_exclusion)
    recall = sum(result.clause_recall for result in results) / total if total else 0.0

    print(f"\n{'=' * 88}")
    print(f"coverage outcome accuracy : {outcome_ok}/{total} ({outcome_ok / total:.0%})")
    if exclusion_cases:
        share = caught / len(exclusion_cases)
        print(
            f"exclusions caught         : {caught}/{len(exclusion_cases)} ({share:.0%}) "
            "— denied under a labelled clause"
        )
    print(f"clause recall (mean)      : {recall:.0%}")
    print(f"passed                    : {passed}/{total}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the policy agent over a slice of the eval set and score it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="Run all thirty claims.")
    parser.add_argument("--ids", nargs="+", default=None, help="Run specific case ids.")
    parser.add_argument(
        "--intake", action="store_true", help="Run the intake agent first, as the graph will."
    )
    parser.add_argument("--json", default=None, help="Write the full results to a JSON file.")
    parser.add_argument("--dataset", default=str(ROOT_DIR / "evals" / "dataset.json"))
    args = parser.parse_args(argv)

    dataset = EvalDataset.load(args.dataset)
    cases = select_cases(dataset, ids=args.ids, everything=args.all)
    if not cases:
        print("no cases selected")
        return 1

    label = "all claims" if args.all else ("selected claims" if args.ids else "exclusion claims")
    print(f"Policy verification agent — {len(cases)} {label}\n")

    collection = get_collection()
    results: list[CaseResult] = []
    for case in cases:
        claim = build_claim(case, use_intake=args.intake)
        started = time.monotonic()
        check = verify_policy(claim, collection=collection)
        results.append(score(case, check, time.monotonic() - started))

    print_table(results)
    print_failures(results)
    print_summary(results)

    if args.json:
        payload: list[dict[str, Any]] = [
            {**result.model_dump(mode="json"), "passed": result.passed} for result in results
        ]
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")

    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
