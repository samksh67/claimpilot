"""Tests for clause chunking and the ChromaDB policy index.

Two halves. The first checks the chunker as a pure function — it reads the real policy
documents but needs no database and no model. The second runs a real Chroma collection in
memory with the deterministic embedding function from `conftest.py`, which exercises
Chroma's storage, metadata filtering, and query paths without a download.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from policy_store import (
    MAX_CHUNK_CHARS,
    PolicyChunk,
    chunk_policies,
    fetch_clause,
    get_collection,
    index_chunks,
    ingest_policies,
    parse_policy_document,
    query_policies,
)
from schemas import CLAUSE_REFERENCE_PATTERN, EvalDataset, PolicyForm

POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"

# The chunker's contract in one line: one chunk per `**§...**` marker in the source.
CLAUSE_MARKER = re.compile(r"^\*\*§(\d+(?:\.\d+)*)", re.MULTILINE)


@pytest.fixture(scope="module")
def chunks() -> list[PolicyChunk]:
    """Every chunk from all four policy documents."""
    return chunk_policies(POLICY_DIR)


@pytest.fixture(scope="module")
def by_id(chunks: list[PolicyChunk]) -> dict[str, PolicyChunk]:
    """The chunks keyed by id."""
    return {chunk.chunk_id: chunk for chunk in chunks}


# --------------------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "document",
    ["basic_auto.md", "standard_auto.md", "premium_auto.md", "legacy_plus_auto.md"],
)
def test_every_clause_in_the_source_becomes_a_chunk(document: str) -> None:
    """No clause is dropped and none is invented, counting distinct clause numbers."""
    source = (POLICY_DIR / document).read_text(encoding="utf-8")
    expected = {f"§{number}" for number in CLAUSE_MARKER.findall(source)}

    parsed = parse_policy_document(POLICY_DIR / document)
    actual = {chunk.clause for chunk in parsed if chunk.is_clause}

    assert actual == expected


def test_chunk_ids_are_unique(chunks: list[PolicyChunk]) -> None:
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))


def test_all_four_forms_are_indexed(chunks: list[PolicyChunk]) -> None:
    assert {chunk.form for chunk in chunks} == set(PolicyForm)


def test_clause_references_are_citable(chunks: list[PolicyChunk]) -> None:
    """Every clause chunk's reference is a legal `FORM §clause` string.

    `ClauseCitation` and the eval ground truth both validate against this pattern, so a
    reference the chunker cannot produce is a citation the adjudicator cannot make.
    """
    for chunk in chunks:
        if chunk.is_clause:
            assert re.match(CLAUSE_REFERENCE_PATTERN, chunk.reference), chunk.chunk_id


def test_subclause_carries_its_parent_lead_in(by_id: dict[str, PolicyChunk]) -> None:
    """`§8.1.1` is meaningless without the `§8.1` sentence that introduces it."""
    child = by_id["STD-2026#§8.1.1"]

    assert "A person seeking coverage must" in child.text
    assert "Notify us promptly" in child.text
    assert child.parent_clause == "§8.1"


def test_clause_metadata_is_addressable(by_id: dict[str, PolicyChunk]) -> None:
    """The not-at-fault waiver clause, checked field by field."""
    chunk = by_id["STD-2026#§5.9.2"]

    assert chunk.form is PolicyForm.STANDARD
    assert chunk.clause == "§5.9.2"
    assert chunk.parent_clause == "§5.9"
    assert chunk.depth == 3
    assert chunk.section == 5
    assert chunk.reference == "STD-2026 §5.9.2"
    assert "deductible is waived" in chunk.text

    metadata = chunk.to_metadata()
    assert metadata["is_clause"] is True
    assert all(value is not None for value in metadata.values()), "Chroma rejects null metadata"


def test_top_of_chunk_names_the_form_and_clause(by_id: dict[str, PolicyChunk]) -> None:
    """The address line is embedded with the text so a form-specific query can land."""
    assert by_id["BAS-2026#§7.3.3"].text.startswith("BAS-2026 §7.3.3 — Section 7:")


def test_front_matter_is_kept_but_marked_as_non_clause(by_id: dict[str, PolicyChunk]) -> None:
    """LGP-2019's 'read first' notice is not a clause, yet it is the key fact about the form."""
    front = by_id["LGP-2019#front#p1"]

    assert front.is_clause is False
    assert front.clause == ""
    assert "CLOSED TO NEW BUSINESS" in front.text


def test_no_chunk_exceeds_the_embedding_ceiling(chunks: list[PolicyChunk]) -> None:
    """Text past the ceiling would be stored but never embedded, so it must not exist."""
    oversized = [
        (chunk.chunk_id, len(chunk.text))
        for chunk in chunks
        if len(chunk.text) > MAX_CHUNK_CHARS
    ]
    assert oversized == []


def test_split_tables_repeat_their_header(by_id: dict[str, PolicyChunk]) -> None:
    """A quick-reference table split across chunks stays readable in every piece."""
    second = by_id["STD-2026#§14.1#p2"]

    assert second.parts > 1
    assert second.has_table
    assert "| Question | Answer under STD-2026 | Clause |" in second.text


def test_every_ground_truth_clause_exists_in_the_index(chunks: list[PolicyChunk]) -> None:
    """The eval labels and the index must agree on clause numbering.

    If a hand-written `expected_clauses` entry names a clause the chunker never produces,
    either the label is wrong or the parser is — and the eval harness would score against a
    citation the policy agent could not possibly retrieve.
    """
    indexed = {chunk.reference for chunk in chunks if chunk.is_clause}
    dataset = EvalDataset.load(Path(__file__).resolve().parents[1] / "evals" / "dataset.json")

    missing = {
        (case.id, reference)
        for case in dataset.claims
        for reference in case.ground_truth.expected_clauses
        if reference not in indexed
    }
    assert missing == set()


def test_missing_policy_directory_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no policy documents"):
        chunk_policies(tmp_path)


# --------------------------------------------------------------------------------------
# Chroma ingestion
# --------------------------------------------------------------------------------------


@pytest.fixture
def collection(embedding_function):  # type: ignore[no-untyped-def]
    """An in-memory collection loaded with every policy chunk."""
    import chromadb

    client = chromadb.EphemeralClient()
    collection, _ = ingest_policies(
        POLICY_DIR,
        client=client,
        collection_name="policy_clauses_test",
        embedding_function=embedding_function,
    )
    return collection


def test_ingestion_writes_every_chunk(collection, chunks: list[PolicyChunk]) -> None:  # type: ignore[no-untyped-def]
    assert collection.count() == len(chunks)


def test_reingestion_upserts_rather_than_duplicates(collection, chunks: list[PolicyChunk]) -> None:  # type: ignore[no-untyped-def]
    """Editing a policy document and re-running ingestion must not double the index."""
    before = collection.count()
    index_chunks(collection, chunks)

    assert collection.count() == before


def test_query_filters_to_one_form(collection) -> None:  # type: ignore[no-untyped-def]
    """A claim is governed by exactly one document, so the filter has to be exact."""
    hits = query_policies(
        "hail damage to the roof and hood", form=PolicyForm.STANDARD, k=5, collection=collection
    )

    assert hits
    assert all(hit.form is PolicyForm.STANDARD for hit in hits)
    assert all(hit.clause for hit in hits), "clauses_only must exclude front matter"


def test_a_hit_converts_to_a_clause_citation(collection) -> None:  # type: ignore[no-untyped-def]
    """Retrieval hands the policy agent a citation, not a string to parse."""
    hits = query_policies("deductible", form=PolicyForm.STANDARD, k=1, collection=collection)
    citation = hits[0].as_citation(note="retrieved for the deductible check")

    assert citation.form is PolicyForm.STANDARD
    assert citation.reference == hits[0].reference
    assert citation.quote


def test_front_matter_cannot_be_cited_as_a_clause(collection, embedding_function) -> None:  # type: ignore[no-untyped-def]
    hits = query_policies(
        "closed to new business", form=PolicyForm.LEGACY_PLUS, k=1, collection=collection,
        clauses_only=False,
    )
    front = [hit for hit in hits if not hit.clause]
    if front:
        with pytest.raises(ValueError, match="front matter"):
            front[0].as_citation()


def test_a_clause_can_be_fetched_by_address(collection) -> None:  # type: ignore[no-untyped-def]
    """Deductibles and thresholds are looked up, not searched for."""
    clause = fetch_clause("STD-2026 §5.9.2", collection=collection)

    assert clause is not None
    assert clause.clause == "§5.9.2"
    assert "deductible is waived" in clause.text
    assert clause.as_citation().reference == "STD-2026 §5.9.2"


def test_fetching_a_split_clause_rejoins_its_parts(collection) -> None:  # type: ignore[no-untyped-def]
    """A quick-reference table split for embedding is served back whole."""
    clause = fetch_clause("STD-2026 §14.1", collection=collection)

    assert clause is not None
    assert "Collision deductible" in clause.text
    assert "Total loss threshold" in clause.text, "the tail of the table must come back too"


def test_fetching_an_unknown_clause_returns_none(collection) -> None:  # type: ignore[no-untyped-def]
    assert fetch_clause("STD-2026 §99.9", collection=collection) is None


def test_fetching_a_malformed_reference_is_an_error(collection) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="not a 'FORM"):
        fetch_clause("STD-2026 section 5", collection=collection)


def test_every_ground_truth_clause_is_fetchable(collection, dataset: EvalDataset) -> None:  # type: ignore[no-untyped-def]
    """The end-to-end version of the chunk-level check, through Chroma this time."""
    references = {
        reference
        for case in dataset.claims
        for reference in case.ground_truth.expected_clauses
    }
    missing = [
        reference
        for reference in sorted(references)
        if fetch_clause(reference, collection=collection) is None
    ]

    assert missing == []


def test_reset_clears_stale_ids(embedding_function) -> None:  # type: ignore[no-untyped-def]
    """A clause renamed in the source must not linger under its old id."""
    import chromadb

    client = chromadb.EphemeralClient()
    collection = get_collection(
        client=client,
        collection_name="policy_clauses_reset",
        embedding_function=embedding_function,
    )
    collection.upsert(ids=["STD-2026#§99.9"], documents=["a clause that no longer exists"])

    _, written = ingest_policies(
        POLICY_DIR,
        client=client,
        collection_name="policy_clauses_reset",
        embedding_function=embedding_function,
        reset=True,
    )

    assert collection.count() == len(written)
    assert collection.get(ids=["STD-2026#§99.9"])["ids"] == []
