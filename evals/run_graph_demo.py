"""Run claims through the whole graph and print the state after every node.

`evals/run_evals.py` scores the graph against ground truth. This watches one run happen:
it streams the state graph and prints the complete `ClaimState` as each node writes to it,
so you can see the claim being built up rather than only the decision it ended at.

Run it::

    python evals/run_graph_demo.py                        # CP-EVAL-001 and CP-EVAL-004
    python evals/run_graph_demo.py --ids CP-EVAL-013
    python evals/run_graph_demo.py --json runs.json       # the complete untruncated state
    python evals/run_graph_demo.py --quote-chars 0        # do not elide clause quotes

Policy clause quotes run to a thousand characters each and a state carries a dozen of
them, so on screen they are elided to `--quote-chars` (160 by default) with a `…`. Nothing
else is abbreviated, and `--json` writes every field at full length.

It calls the live Anthropic API and the persistent Chroma index, so it needs a key in
`.env` and `python policy_store.py` to have been run at least once. Claim history is kept
in a scratch database so a demo run never writes to the real one.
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
if str(ROOT_DIR) not in sys.path:  # allow `python evals/run_graph_demo.py` from anywhere
    sys.path.insert(0, str(ROOT_DIR))

from claims_history import ClaimsHistory  # noqa: E402
from graph import GraphDeps, build_graph, initial_state  # noqa: E402
from policy_store import get_collection  # noqa: E402
from schemas import ClaimState, EvalCase, EvalDataset  # noqa: E402

DEFAULT_IDS = ("CP-EVAL-001", "CP-EVAL-004")
WIDTH = 96


def elide_quotes(payload: Any, limit: int) -> Any:
    """Shorten the `quote` field of every clause citation in a dumped state.

    Args:
        payload: A JSON-ready structure.
        limit: Maximum quote length; 0 leaves quotes untouched.

    Returns:
        The same structure with long quotes elided.
    """
    if limit <= 0:
        return payload
    if isinstance(payload, dict):
        return {
            key: (
                value[:limit] + "…"
                if key == "quote" and isinstance(value, str) and len(value) > limit
                else elide_quotes(value, limit)
            )
            for key, value in payload.items()
        }
    if isinstance(payload, list):
        return [elide_quotes(entry, limit) for entry in payload]
    return payload


def print_header(case: EvalCase) -> None:
    """Print what is about to be run and what the ground truth says it should do."""
    truth = case.ground_truth
    print("\n" + "█" * WIDTH)
    print(f"█ {case.id} — {case.bucket.value}{'  (tricky)' if case.tricky else ''}")
    print(f"█ {case.claimant_name}, policy {case.policy_number} ({case.policy_form.value})")
    print(f"█ loss {case.claim_date}, reported {case.reported_date}, {case.vehicle}")
    print("█" * WIDTH)
    print(f"\nSUBMITTED DESCRIPTION\n  {case.description}")
    if case.photo_descriptions:
        print("\nPHOTOGRAPH CAPTIONS (standing in for image files that are not in the repo)")
        for index, caption in enumerate(case.photo_descriptions, start=1):
            print(f"  {index}. {caption}")
    if case.prior_claims:
        print("\nPRIOR CLAIMS ON THIS POLICY")
        for prior in case.prior_claims:
            facility = f" [{prior.repair_facility}]" if prior.repair_facility else ""
            print(f"  {prior.claim_id} ({prior.claim_date}){facility}: {prior.description}")
    if case.policy_context:
        print("\nDECLARATIONS CONTEXT")
        print("  " + json.dumps(case.policy_context, indent=2, default=str).replace("\n", "\n  "))
    print(
        f"\nGROUND TRUTH  decision={truth.expected_decision.value}  "
        f"coverage={truth.expected_coverage_outcome.value}  fraud={truth.expected_fraud_flag}"
    )
    print(f"  {truth.rationale}")


def print_node(node: str, changes: dict[str, Any], state: ClaimState, quote_chars: int) -> None:
    """Print one node's writes and the whole state as it stands after them."""
    written = ", ".join(changes) or "(nothing)"
    print("\n" + "─" * WIDTH)
    print(f"NODE: {node}   →  wrote: {written}")
    print("─" * WIDTH)

    populated = [
        name
        for name in ("claim", "policy_check", "damage_report", "fraud_report", "decision")
        if getattr(state, name) is not None
    ]
    print(f"state carries: {', '.join(populated) or '(only the submission)'}")
    if state.errors:
        print(f"errors: {state.errors}")

    dumped = elide_quotes(state.model_dump(mode="json"), quote_chars)
    print(json.dumps(dumped, indent=2, ensure_ascii=False))


def print_summary(case: EvalCase, state: ClaimState, seconds: float) -> None:
    """Print the decision next to the ground truth."""
    print("\n" + "═" * WIDTH)
    print(f"RESULT — {case.id}  ({seconds:.1f}s)")
    print("═" * WIDTH)

    if state.decision is None:
        print("No decision was reached.")
        for question in state.follow_up_questions:
            print(f"  follow-up question: {question}")
        return

    decision = state.decision
    truth = case.ground_truth
    fraud_flagged = state.fraud_report.flagged if state.fraud_report else False
    verdict = "✓" if decision.decision is truth.expected_decision else "✗"
    coverage = "✓" if decision.coverage_outcome is truth.expected_coverage_outcome else "✗"
    fraud = "✓" if fraud_flagged is truth.expected_fraud_flag else "✗"

    print(
        f"  decision  {decision.decision.value:<10} expected {truth.expected_decision.value:<10} "
        f"{verdict}"
    )
    print(
        f"  coverage  {decision.coverage_outcome.value:<10} "
        f"expected {truth.expected_coverage_outcome.value:<10} {coverage}"
    )
    print(
        f"  fraud     {str(fraud_flagged):<10} "
        f"expected {str(truth.expected_fraud_flag):<10} {fraud}"
    )
    print(f"  payout    ${decision.payout_estimate_usd:,.0f}", end="")
    if truth.expected_payout_usd:
        print(
            f"   expected ${truth.expected_payout_usd.low_usd:,.0f}"
            f"-${truth.expected_payout_usd.high_usd:,.0f}"
        )
    else:
        print()
    print(f"  fraud score {decision.fraud_score}   confidence {decision.confidence:.2f}")

    if state.fraud_report and state.fraud_report.signals:
        print("\n  FRAUD SIGNALS")
        for signal in state.fraud_report.signals:
            clause = f" [{signal.clause.reference}]" if signal.clause else ""
            print(f"    {signal.points:>3}  {signal.code.value} ({signal.source.value}){clause}")
            print(f"         {signal.detail}")

    if decision.escalation_reasons:
        print("\n  ESCALATION REASONS")
        for reason in decision.escalation_reasons:
            print(f"    - {reason}")

    print("\n  CITED CLAUSES")
    print("    " + ", ".join(citation.reference for citation in decision.cited_clauses))
    print(f"\n  JUSTIFICATION\n    {decision.justification}")


def run_case(case: EvalCase, deps: GraphDeps, quote_chars: int) -> tuple[ClaimState, float]:
    """Stream one claim through the graph, printing the state after every node.

    Args:
        case: The eval case to run.
        deps: The services the nodes talk to.
        quote_chars: How much of each clause quote to print.

    Returns:
        The final state and the wall time the run took.
    """
    print_header(case)
    graph = build_graph(deps)
    state = initial_state(case.to_submission(), run_id=f"demo-{case.id}")

    started = time.monotonic()
    for update in graph.stream(state, stream_mode="updates"):
        for node, changes in update.items():
            # A node that wrote nothing — the review queue is one — reports None here.
            changes = changes or {}
            state = ClaimState.model_validate({**state.model_dump(), **changes})
            print_node(node, changes, state, quote_chars)
    seconds = time.monotonic() - started

    print_summary(case, state, seconds)
    return state, seconds


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected claims through the graph and print every node's state."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ids", nargs="+", default=list(DEFAULT_IDS), help="Case ids to run.")
    parser.add_argument(
        "--quote-chars",
        type=int,
        default=160,
        help="Elide clause quotes past this many characters; 0 prints them in full.",
    )
    parser.add_argument("--json", default=None, help="Write the complete final states to a file.")
    parser.add_argument("--dataset", default=str(ROOT_DIR / "evals" / "dataset.json"))
    parser.add_argument(
        "--db",
        default=str(ROOT_DIR / "data" / "demo_claims.db"),
        help="Claim history to use. Defaults to a scratch database, not the real one.",
    )
    args = parser.parse_args(argv)

    dataset = EvalDataset.load(args.dataset)
    cases = [dataset.by_id(case_id) for case_id in args.ids]

    collection = get_collection()
    states: dict[str, ClaimState] = {}

    with ClaimsHistory(args.db) as history:
        deps = GraphDeps(collection=collection, history=history)
        for case in cases:
            # The eval set ships each case's history inline, and the fraud agent reads both
            # sources. Seeding here as well proves the SQLite half of the duplicate check is
            # doing its job rather than the submission's own list carrying it.
            for prior in case.prior_claims:
                history.record_prior(case.policy_number, prior)
            state, _ = run_case(case, deps, args.quote_chars)
            states[case.id] = state

        pending = history.pending_reviews()

    print("\n" + "═" * WIDTH)
    print(f"HUMAN REVIEW QUEUE — {len(pending)} claim(s) pending")
    print("═" * WIDTH)
    for item in pending:
        print(
            f"  {item.claim_id}  ${item.decision.payout_estimate_usd:,.0f}  "
            f"fraud {item.decision.fraud_score}  conf {item.decision.confidence:.2f}"
        )
        for reason in item.decision.escalation_reasons:
            print(f"      - {reason}")

    if args.json:
        payload = {case_id: state.model_dump(mode="json") for case_id, state in states.items()}
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
