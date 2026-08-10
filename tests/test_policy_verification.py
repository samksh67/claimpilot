"""Tests for the policy verification agent.

The agent's job splits cleanly in two, and so do these tests.

* **What Python decides** — which deductible applies, where the report date lands on the
  form's late-notice ladder, which searches a narrative should fire, and whether every
  anchor clause named in `FORM_PROFILES` actually exists in the documents. None of that
  needs a model, and all of it is where a silent wrong number would come from.
* **What the model decides** — the coverage outcome and the clauses behind it. Those tests
  inject `StubAnthropic` and assert on the *handling* of an answer rather than its
  quality: a citation the form does not contain must be dropped, a denial with no
  exclusion must not become a `PolicyCheck`, and a broken call must produce an honest
  UNDETERMINED rather than an accidental coverage opinion.

Whether the agent gets real claims right is a question for `evals/run_policy_check.py`,
which calls the live model. This file runs offline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.policy_verification import (
    FORM_PROFILES,
    MAX_EXPANSION,
    MAX_RETRIEVED_CLAUSES,
    PROBES,
    TOOL_NAME,
    _build_queries,
    assess_notice,
    deductible_for,
    gather_clauses,
    verify_policy,
)
from policy_store import fetch_clause, ingest_policies
from schemas import Claim, CoverageOutcome, EvalCase, EvalDataset, PerilType, PolicyForm
from tests.conftest import StubAnthropic

POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"


@pytest.fixture(scope="module")
def collection():  # type: ignore[no-untyped-def]
    """An in-memory index of all four policy forms.

    Module-scoped: ingestion is the slow part, and nothing here writes to the index.
    """
    import chromadb

    from tests.conftest import HashEmbeddingFunction

    client = chromadb.EphemeralClient()
    collection, _ = ingest_policies(
        POLICY_DIR,
        client=client,
        collection_name="policy_clauses_agent_test",
        embedding_function=HashEmbeddingFunction(),
    )
    return collection


def claim_from(case: EvalCase, **overrides: Any) -> Claim:
    """The `Claim` intake would produce for an eval case, with fields overridable."""
    claim = case.to_claim()
    return claim.model_copy(update=overrides) if overrides else claim


def determination(**overrides: Any) -> dict[str, Any]:
    """A well-formed tool input, overridable field by field."""
    base: dict[str, Any] = {
        "peril": "collision",
        "coverage_outcome": "COVERED",
        "coverage_code": "D-1",
        "granting_clauses": ["§5.2.1"],
        "exclusions": [],
        "supporting_clauses": ["§5.9.1"],
        "deductible_waived": False,
        "deductible_waiver_clause": None,
        "deductible_waiver_reason": None,
        "coverage_limit_usd": None,
        "open_questions": [],
        "reasoning": "A rear-end impact is a collision loss under §5.2.1 and nothing excludes it.",
        "confidence": 0.92,
    }
    return {**base, **overrides}


def stub(tool_input: dict[str, Any] | None, **kwargs: Any) -> StubAnthropic:
    """A stub client answering under this agent's tool name."""
    return StubAnthropic(tool_input, tool_name=kwargs.pop("tool_name", TOOL_NAME), **kwargs)


# --------------------------------------------------------------------------------------
# The per-form facts
# --------------------------------------------------------------------------------------


def test_every_form_has_a_profile() -> None:
    assert set(FORM_PROFILES) == set(PolicyForm)


@pytest.mark.parametrize("form", list(PolicyForm))
def test_every_anchor_clause_exists_in_its_document(form: PolicyForm, collection) -> None:  # type: ignore[no-untyped-def]
    """A mistyped anchor would silently drop the clause the whole form turns on.

    The anchors are the one part of retrieval that cannot fail gracefully — they are
    addressed by number, so a wrong number returns nothing rather than something close.
    """
    profile = FORM_PROFILES[form]
    references = (
        *profile.anchor_clauses,
        profile.deductible_clause,
        profile.single_deductible_clause,
        profile.total_loss_clause,
        *(tier.clause for tier in profile.notice_tiers),
    )
    missing = [
        reference
        for reference in references
        if fetch_clause(f"{form.value} {reference}", collection=collection) is None
    ]
    assert missing == []


@pytest.mark.parametrize(
    ("form", "peril", "expected"),
    [
        (PolicyForm.STANDARD, PerilType.COLLISION, 1000.0),
        (PolicyForm.STANDARD, PerilType.COMPREHENSIVE, 500.0),
        (PolicyForm.STANDARD, PerilType.COLLISION_AND_COMPREHENSIVE, 1000.0),
        (PolicyForm.PREMIUM, PerilType.COMPREHENSIVE, 100.0),
        (PolicyForm.LEGACY_PLUS, PerilType.COLLISION_AND_COMPREHENSIVE, 500.0),
        # BAS-2026 has no comprehensive coverage, so there is no comprehensive deductible
        # to apply; the collision figure stands and the absent-coverage clause decides.
        (PolicyForm.BASIC, PerilType.COMPREHENSIVE, 1500.0),
    ],
)
def test_deductible_follows_the_peril(form: PolicyForm, peril: PerilType, expected: float) -> None:
    amount, clause = deductible_for(peril, FORM_PROFILES[form])

    assert amount == expected
    assert clause.startswith("§")


@pytest.mark.parametrize(
    ("days", "reduction", "denies", "clause"),
    [(0, 0.0, False, "§9.1.1"), (3, 0.0, False, "§9.1.1"), (9, 25.0, False, "§9.1.2")],
)
def test_legacy_plus_notice_ladder(
    dataset: EvalDataset, days: int, reduction: float, denies: bool, clause: str
) -> None:
    """LGP-2019 §9.1 cuts payment by 25% after 72 hours and denies after 15 days."""
    from datetime import timedelta

    case = dataset.by_id("CP-EVAL-012")
    claim = claim_from(case, reported_date=case.claim_date + timedelta(days=days))
    notice = assess_notice(claim, FORM_PROFILES[PolicyForm.LEGACY_PLUS])

    assert (notice.reduction_pct, notice.denies, notice.clause) == (reduction, denies, clause)


def test_legacy_plus_denies_notice_after_fifteen_days(dataset: EvalDataset) -> None:
    from datetime import timedelta

    case = dataset.by_id("CP-EVAL-012")
    claim = claim_from(case, reported_date=case.claim_date + timedelta(days=40))
    notice = assess_notice(claim, FORM_PROFILES[PolicyForm.LEGACY_PLUS])

    assert notice.denies is True
    assert notice.clause == "§9.1.3"


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------


def test_probe_patterns_are_disjoint_enough_to_be_useful(dataset: EvalDataset) -> None:
    """Every eval claim must fire at least one fact-triggered probe.

    A claim that fires none is a claim retrieved on its narrative alone, which is exactly
    the case where an unmentioned condition goes unread.
    """
    silent = []
    for case in dataset.claims:
        haystack = " ".join([case.description, *case.photo_descriptions])
        if not any(pattern.search(haystack) for pattern, _ in PROBES):
            silent.append(case.id)

    assert silent == []


def test_a_rideshare_narrative_pulls_the_for_hire_clauses(dataset: EvalDataset) -> None:
    claim = claim_from(dataset.by_id("CP-EVAL-009"))
    queries = _build_queries(claim, FORM_PROFILES[PolicyForm.STANDARD])

    assert any("for compensation" in query for query in queries)


def test_legacy_plus_always_reads_its_conditions(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The narrative in CP-EVAL-022 never mentions operators or territory.

    On Legacy Plus that silence is not evidence of anything: §14.2 requires the conditions
    to be checked in order, so the standing probes fetch them regardless.
    """
    claim = claim_from(dataset.by_id("CP-EVAL-022"))
    profile = FORM_PROFILES[PolicyForm.LEGACY_PLUS]
    anchors, searched, queries = gather_clauses(claim, profile, collection)

    assert {"§14.2", "§17.1"} <= {hit.clause for hit in anchors}
    assert any("named operators" in query for query in queries)
    # §14.2 lists its order of analysis in sub-clauses; the parent alone says nothing.
    assert "§14.2.1" in {hit.clause for hit in searched}
    assert len(searched) <= MAX_RETRIEVED_CLAUSES + MAX_EXPANSION
    assert all(hit.form is PolicyForm.LEGACY_PLUS for hit in anchors + searched)


# --------------------------------------------------------------------------------------
# Turning a determination into a PolicyCheck
# --------------------------------------------------------------------------------------


def test_a_covered_claim_produces_grounded_citations(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    check = verify_policy(claim, client=stub(determination()), collection=collection)

    assert check.coverage_outcome is CoverageOutcome.COVERED
    assert check.deductible_usd == 1000.0
    assert check.total_loss_threshold_pct == 75.0
    assert check.notice_deadline_days == 30
    assert "§5.2.1" in {citation.clause for citation in check.citations}
    for citation in check.citations:
        stored = fetch_clause(citation.reference, collection=collection)
        assert stored is not None, f"{citation.reference} is not in the index"
        assert citation.quote in stored.text, "the quote must come from the document"


def test_a_denial_carries_the_exclusion_it_relied_on(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-009"))
    check = verify_policy(
        claim,
        client=stub(
            determination(
                coverage_outcome="NOT_COVERED",
                granting_clauses=["§5.2.1"],
                exclusions=[{"clause": "§9.7", "why": "The trip was active when the van hit."}],
                reasoning="Carrying a passenger for compensation is excluded by §9.7.",
            )
        ),
        collection=collection,
    )

    assert check.coverage_outcome is CoverageOutcome.NOT_COVERED
    assert [citation.clause for citation in check.exclusions_applied] == ["§9.7"]
    assert check.exclusions_applied[0].note == "The trip was active when the van hit."
    assert "for compensation" in check.exclusions_applied[0].quote


def test_an_invented_clause_number_is_dropped_and_declared(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    """The whole point of resolving citations ourselves: §99.9 does not exist."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    check = verify_policy(
        claim,
        client=stub(determination(supporting_clauses=["§99.9"], confidence=0.9)),
        collection=collection,
    )

    assert "§99.9" not in {citation.clause for citation in check.citations}
    assert any("§99.9" in question for question in check.open_questions)
    assert check.confidence < 0.9


def test_a_clause_retrieval_missed_is_still_citable(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A real clause the search did not surface is fetched by address, not rejected."""
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    check = verify_policy(
        claim,
        client=stub(determination(supporting_clauses=["§12.7"])),
        collection=collection,
    )

    assert "§12.7" in {citation.clause for citation in check.citations}
    assert check.open_questions == []


def test_a_waiver_nobody_can_point_to_is_not_granted(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    check = verify_policy(
        claim,
        client=stub(
            determination(
                deductible_waived=True,
                deductible_waiver_clause="§77.7",
                deductible_waiver_reason="the other driver admitted fault",
            )
        ),
        collection=collection,
    )

    assert check.deductible_waived is False
    assert check.effective_deductible_usd == 1000.0


def test_a_real_waiver_clause_is_honoured(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    check = verify_policy(
        claim,
        client=stub(
            determination(
                deductible_waived=True,
                deductible_waiver_clause="§5.9.2",
                deductible_waiver_reason="the third party's insurer accepted liability in writing",
            )
        ),
        collection=collection,
    )

    assert check.deductible_waived is True
    assert check.effective_deductible_usd == 0.0
    assert "§5.9.2" in (check.deductible_waiver_reason or "")


# --------------------------------------------------------------------------------------
# Degradation
# --------------------------------------------------------------------------------------


def test_a_denial_without_an_exclusion_is_refused(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """`PolicyCheck` forbids an unexplained denial, so the agent must not manufacture one.

    The stub answers the same way both times, so the retry is exhausted and the run ends
    at UNDETERMINED — a claim a human has to look at, not a denial nobody can justify.
    """
    claim = claim_from(dataset.by_id("CP-EVAL-002"))
    client = stub(determination(coverage_outcome="NOT_COVERED", exclusions=[]))
    check = verify_policy(claim, client=client, collection=collection)

    assert len(client.calls) == 2, "the agent must retry with the problem stated"
    assert "REJECTED" in client.calls[1]["messages"][0]["content"]
    assert check.coverage_outcome is CoverageOutcome.UNDETERMINED
    assert check.confidence == 0.0
    assert check.citations, "even a failed check cites the form it could not apply"


def test_a_broken_model_call_never_looks_like_a_coverage_opinion(
    dataset: EvalDataset, collection
) -> None:  # type: ignore[no-untyped-def]
    claim = claim_from(dataset.by_id("CP-EVAL-002"))
    check = verify_policy(
        claim, client=stub(None, error=RuntimeError("connection reset")), collection=collection
    )

    assert check.coverage_outcome is CoverageOutcome.UNDETERMINED
    assert check.confidence == 0.0
    assert check.deductible_usd == 1500.0
    assert any("human adjuster" in question for question in check.open_questions)


def test_a_second_attempt_can_succeed(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """The retry exists to be used: a corrected answer must be accepted."""

    class Recovering(StubAnthropic):
        """Answers with an unexplained denial once, then cites the exclusion."""

        def __init__(self) -> None:
            super().__init__(determination(coverage_outcome="NOT_COVERED"), tool_name=TOOL_NAME)

        def _next(self) -> None:
            from tests.conftest import StubToolUse

            fixed = determination(
                coverage_outcome="NOT_COVERED",
                exclusions=[{"clause": "§7.3.3", "why": "Hail is a comprehensive peril."}],
            )
            self.content = [StubToolUse(TOOL_NAME, fixed)]

    client = Recovering()
    original_create = client.messages.create

    def create(**kwargs: Any):  # type: ignore[no-untyped-def]
        response = original_create(**kwargs)
        client._next()
        return response

    client.messages.create = create  # type: ignore[method-assign]

    claim = claim_from(dataset.by_id("CP-EVAL-002"))
    check = verify_policy(claim, client=client, collection=collection)

    assert check.coverage_outcome is CoverageOutcome.NOT_COVERED
    assert [citation.clause for citation in check.exclusions_applied] == ["§7.3.3"]


def test_a_missing_confidence_is_not_read_as_zero(dataset: EvalDataset, collection) -> None:  # type: ignore[no-untyped-def]
    """A silent 0.0 would escalate a sound determination for a reason that never happened.

    The stub omits the field on both attempts, so the run ends at the honest fallback
    rather than at a COVERED check nobody would trust.
    """
    incomplete = determination()
    del incomplete["confidence"]
    claim = claim_from(dataset.by_id("CP-EVAL-001"))
    client = stub(incomplete)
    check = verify_policy(claim, client=client, collection=collection)

    assert len(client.calls) == 2
    assert check.coverage_outcome is CoverageOutcome.UNDETERMINED
