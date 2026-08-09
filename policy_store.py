"""ChromaDB index over the synthetic policy documents, chunked one clause at a time.

The policy verification agent has to cite a *specific* clause (`STD-2026 §5.9.2`), so the
retrieval unit here is the clause, not a fixed-size window of characters. Each clause in
`data/policies/*.md` becomes one chunk whose metadata carries the clause number, the form
it belongs to, and its section — which means a retrieved chunk can be turned straight into
a `ClauseCitation` with no string parsing at the agent layer.

Two details make the chunks usable on their own:

* **Sub-clauses inherit their parent's lead-in.** `§8.1.1` reads "Notify us promptly..." and
  means nothing without `§8.1` "A person seeking coverage must:". The parent sentence is
  prepended to the child's text while the metadata still points at the child alone.
* **Every chunk is prefixed with its own address.** The embedded text opens with
  `STD-2026 §5.9.2 — Section 5: COVERAGE D: COLLISION`, so a query naming a form or a
  coverage lands in the right document.

Run it directly to build or refresh the index::

    python policy_store.py                       # chunk + upsert into data/chroma
    python policy_store.py --dry-run             # chunk only, print a summary
    python policy_store.py --query "is hail covered" --form STD-2026
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field

from config import get_settings
from schemas import ClauseCitation, PolicyForm, StrictModel

if TYPE_CHECKING:  # pragma: no cover - import cost only matters at runtime
    from chromadb.api.models.Collection import Collection

# `## SECTION 5 — COVERAGE D: COLLISION` (em dash, as written in the documents).
SECTION_PATTERN = re.compile(r"^##\s+SECTION\s+(?P<number>\d+)\s*[—-]\s*(?P<title>.+?)\s*$")

# `**§5.9.2** Body...` or `**§5.9 Deductible provisions.** Body...`
CLAUSE_PATTERN = re.compile(r"^\*\*§(?P<number>\d+(?:\.\d+)*)(?P<title>[^*]*)\*\*(?P<body>.*)$")

# `**Policy Form:** STD-2026`
FORM_PATTERN = re.compile(r"^\*\*Policy Form:\*\*\s*(?P<form>\S+)")

# `*End of form STD-2026 (Edition 03-2026). ...*` — the document's closing line.
END_OF_FORM_PATTERN = re.compile(r"^\*End of form\b")

# Chunks longer than this are split. Chroma's default embedder (all-MiniLM-L6-v2) truncates
# at 256 word-pieces — roughly 1000 characters — so text beyond the ceiling would be stored
# but never actually embedded. The median clause is under 300 characters; only the
# quick-reference tables in §14/§17 come anywhere near this.
MAX_CHUNK_CHARS = 1200

# How much of a parent clause is prepended to a sub-clause as lead-in context.
MAX_PARENT_LEAD_CHARS = 320


class PolicyChunk(StrictModel):
    """One retrievable piece of a policy document, addressed by form and clause."""

    chunk_id: str
    form: PolicyForm
    document: str = Field(description="Source filename, e.g. `standard_auto.md`.")
    section: int = Field(ge=0, description="Section number; 0 for document front matter.")
    section_title: str
    clause: str = Field(default="", description="`§5.9.2`, or empty for front matter.")
    clause_title: str = ""
    parent_clause: str = ""
    depth: int = Field(default=0, ge=0, description="1 for `§5`, 2 for `§5.9`, 3 for `§5.9.2`.")
    text: str = Field(min_length=1, description="The embedded text, address line included.")
    part: int = Field(default=1, ge=1, description="1-based index when a clause was split.")
    parts: int = Field(default=1, ge=1, description="How many pieces the clause was split into.")
    has_table: bool = False

    @property
    def is_clause(self) -> bool:
        """Whether this chunk is a numbered clause rather than front matter."""
        return bool(self.clause)

    @property
    def reference(self) -> str:
        """The citation form, e.g. `STD-2026 §5.9.2`."""
        return f"{self.form.value} {self.clause}" if self.clause else self.form.value

    def to_metadata(self) -> dict[str, str | int | bool]:
        """Flatten to Chroma metadata (scalars only, never `None`)."""
        return {
            "form": self.form.value,
            "document": self.document,
            "section": self.section,
            "section_title": self.section_title,
            "clause": self.clause,
            "clause_title": self.clause_title,
            "parent_clause": self.parent_clause,
            "depth": self.depth,
            "reference": self.reference,
            "part": self.part,
            "parts": self.parts,
            "has_table": self.has_table,
            "is_clause": self.is_clause,
            "chars": len(self.text),
        }


class RetrievedClause(StrictModel):
    """A search hit, ready to be quoted and cited by the policy verification agent."""

    chunk_id: str
    form: PolicyForm
    clause: str
    clause_title: str
    section_title: str
    reference: str
    text: str
    distance: float | None = None

    def as_citation(self, note: str | None = None) -> ClauseCitation:
        """Convert the hit into a `ClauseCitation`.

        Args:
            note: Optional adjuster note recorded alongside the quote.

        Returns:
            A citation carrying this chunk's text as the quote.

        Raises:
            ValueError: If the hit is document front matter and has no clause number.
        """
        if not self.clause:
            raise ValueError(f"{self.chunk_id} is front matter and cannot be cited as a clause")
        return ClauseCitation(
            form=self.form,
            clause=self.clause,
            quote=self.text[:2000],
            note=note,
        )


# --------------------------------------------------------------------------------------
# Parsing and chunking
# --------------------------------------------------------------------------------------


class _RawClause(StrictModel):
    """A clause as read off the page, before parent context or splitting is applied."""

    number: str
    title: str
    section: int
    section_title: str
    lines: list[str] = Field(default_factory=list)

    @property
    def body(self) -> str:
        """The clause body with blank-line padding trimmed."""
        return "\n".join(self.lines).strip()


def _clause_depth(number: str) -> int:
    """Depth of a bare clause number: `5` is 1, `5.9` is 2, `5.9.2` is 3."""
    return len(number.split("."))


def _parent_number(number: str) -> str:
    """The parent of a clause number, or empty string for a top-level clause."""
    head, _, _ = number.rpartition(".")
    return head


def _read_form(lines: Sequence[str]) -> PolicyForm:
    """Read the policy form off a document's front matter.

    Args:
        lines: The document's lines.

    Returns:
        The declared `PolicyForm`.

    Raises:
        ValueError: If no `**Policy Form:**` line is present.
    """
    for line in lines[:40]:
        match = FORM_PATTERN.match(line)
        if match:
            return PolicyForm(match.group("form"))
    raise ValueError("document has no '**Policy Form:**' line in its front matter")


def _is_table(paragraph: str) -> bool:
    """Whether a paragraph is a markdown table (a run of pipe-delimited rows)."""
    lines = [line for line in paragraph.splitlines() if line.strip()]
    return len(lines) >= 2 and all(line.lstrip().startswith("|") for line in lines)


def _split_table(table: str, max_chars: int) -> list[str]:
    """Split an oversized markdown table by rows, repeating the header in each piece.

    The quick-reference tables (`§14.1`, `§17.1`) are among the most useful things in these
    documents, but a headerless run of rows is unreadable and unsearchable. Each piece
    therefore carries the header and separator rows.

    Args:
        table: The full table, header rows included.
        max_chars: Soft ceiling for one piece.

    Returns:
        One or more tables, each with its own header.
    """
    lines = [line for line in table.splitlines() if line.strip()]
    header, rows = lines[:2], lines[2:]
    header_len = sum(len(line) + 1 for line in header)

    pieces: list[str] = []
    current: list[str] = []
    current_len = header_len
    for row in rows:
        if current and current_len + len(row) + 1 > max_chars:
            pieces.append("\n".join(header + current))
            current, current_len = [], header_len
        current.append(row)
        current_len += len(row) + 1
    if current:
        pieces.append("\n".join(header + current))
    return pieces or [table]


def _split_oversized(body: str, max_chars: int) -> list[str]:
    """Split a long clause body on paragraph boundaries, and long tables on rows.

    Args:
        body: The clause body.
        max_chars: Soft ceiling for one piece.

    Returns:
        One or more pieces, each under `max_chars` unless a single unsplittable paragraph
        exceeds it on its own.
    """
    if len(body) <= max_chars:
        return [body]

    blocks: list[str] = []
    for paragraph in body.split("\n\n"):
        if len(paragraph) > max_chars and _is_table(paragraph):
            blocks.extend(_split_table(paragraph, max_chars))
        else:
            blocks.append(paragraph)

    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in blocks:
        addition = len(block) + 2
        if current and current_len + addition > max_chars:
            pieces.append("\n\n".join(current))
            current, current_len = [], 0
        current.append(block)
        current_len += addition
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def _compose_text(
    form: PolicyForm,
    clause: _RawClause,
    piece: str,
    parent_lead: str,
    part: int,
    parts: int,
) -> str:
    """Assemble the text that actually gets embedded.

    The address line comes first so the form and clause number are part of the vector, then
    the parent lead-in (for sub-clauses), then the clause text itself.
    """
    address = f"{form.value} §{clause.number} — Section {clause.section}: {clause.section_title}"
    if parts > 1:
        address = f"{address} (part {part} of {parts})"
    header = f"§{clause.number}{clause.title}".rstrip()

    lines = [address]
    if parent_lead:
        lines.append(f"Context — {parent_lead}")
    lines.append(f"{header} {piece}".strip())
    return "\n".join(lines)


def _parent_lead(parent: _RawClause | None) -> str:
    """A one-line summary of a parent clause, used as context for its children."""
    if parent is None:
        return ""
    lead = " ".join(parent.body.split())
    if len(lead) > MAX_PARENT_LEAD_CHARS:
        lead = lead[:MAX_PARENT_LEAD_CHARS].rsplit(" ", 1)[0] + "..."
    header = f"§{parent.number}{parent.title}".rstrip()
    return f"{header} {lead}".strip()


def parse_policy_document(
    path: str | Path, *, max_chars: int = MAX_CHUNK_CHARS
) -> list[PolicyChunk]:
    """Chunk one policy markdown file by clause.

    Args:
        path: Path to a policy document such as `data/policies/standard_auto.md`.
        max_chars: Soft ceiling per chunk; longer clauses are split on paragraphs.

    Returns:
        The document's chunks in document order, front matter first.

    Raises:
        ValueError: If the document declares no policy form.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    form = _read_form(lines)

    front_matter: list[str] = []
    clauses: list[_RawClause] = []
    section, section_title = 0, "Front matter"
    current: _RawClause | None = None

    for line in lines:
        if END_OF_FORM_PATTERN.match(line):
            break

        section_match = SECTION_PATTERN.match(line)
        if section_match:
            current = None
            section = int(section_match.group("number"))
            section_title = section_match.group("title").strip()
            continue

        clause_match = CLAUSE_PATTERN.match(line)
        if clause_match:
            current = _RawClause(
                number=clause_match.group("number"),
                title=clause_match.group("title").rstrip(),
                section=section,
                section_title=section_title,
                lines=[clause_match.group("body").strip()],
            )
            clauses.append(current)
            continue

        if line.strip() == "---":
            continue
        if current is not None:
            current.lines.append(line)
        elif section == 0:
            front_matter.append(line)

    by_number = {clause.number: clause for clause in clauses}
    chunks: list[PolicyChunk] = []

    preamble = "\n".join(front_matter).strip()
    if preamble:
        heading = f"{form.value} — front matter and how to cite this form"
        pieces = _split_oversized(preamble, max_chars - len(heading) - 1)
        for index, piece in enumerate(pieces, start=1):
            suffix = "" if len(pieces) == 1 else f"#p{index}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{form.value}#front{suffix}",
                    form=form,
                    document=path.name,
                    section=0,
                    section_title="Front matter",
                    text=f"{heading}\n{piece}",
                    part=index,
                    parts=len(pieces),
                    has_table="|" in piece,
                )
            )

    for clause in clauses:
        parent_number = _parent_number(clause.number)
        lead = _parent_lead(by_number.get(parent_number))
        # Split the body against the room left once the address line, the parent lead-in,
        # and the clause header have been prepended, so the finished chunk honours the
        # ceiling rather than the raw body doing so.
        overhead = len(_compose_text(form, clause, "", lead, 1, 2))
        pieces = _split_oversized(clause.body, max(400, max_chars - overhead))
        for index, piece in enumerate(pieces, start=1):
            suffix = "" if len(pieces) == 1 else f"#p{index}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{form.value}#§{clause.number}{suffix}",
                    form=form,
                    document=path.name,
                    section=clause.section,
                    section_title=clause.section_title,
                    clause=f"§{clause.number}",
                    clause_title=clause.title.strip().rstrip("."),
                    parent_clause=f"§{parent_number}" if parent_number else "",
                    depth=_clause_depth(clause.number),
                    text=_compose_text(form, clause, piece, lead, index, len(pieces)),
                    part=index,
                    parts=len(pieces),
                    has_table="|" in piece,
                )
            )

    return chunks


def chunk_policies(
    policy_dir: str | Path | None = None, *, max_chars: int = MAX_CHUNK_CHARS
) -> list[PolicyChunk]:
    """Chunk every policy document in a directory.

    Args:
        policy_dir: Directory of markdown policy forms; defaults to the configured one.
        max_chars: Soft ceiling per chunk.

    Returns:
        Chunks from every `*.md` file, sorted by filename then document order.

    Raises:
        FileNotFoundError: If the directory holds no markdown documents.
    """
    directory = Path(policy_dir) if policy_dir else get_settings().policy_dir_path
    documents = sorted(directory.glob("*.md"))
    if not documents:
        raise FileNotFoundError(f"no policy documents found in {directory}")

    chunks: list[PolicyChunk] = []
    for document in documents:
        chunks.extend(parse_policy_document(document, max_chars=max_chars))
    return chunks


# --------------------------------------------------------------------------------------
# Chroma index
# --------------------------------------------------------------------------------------


def get_collection(
    *,
    client: Any | None = None,
    collection_name: str | None = None,
    embedding_function: Any | None = None,
) -> Collection:
    """Open (or create) the policy clause collection.

    Args:
        client: A Chroma client; defaults to a `PersistentClient` at the configured path.
        collection_name: Collection name; defaults to the configured one.
        embedding_function: Embedding function; defaults to Chroma's built-in model. Tests
            inject a deterministic stub so no model download is needed.

    Returns:
        The Chroma collection holding policy clauses.
    """
    import chromadb

    settings = get_settings()
    if client is None:
        settings.chroma_dir_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(settings.chroma_dir_path))

    kwargs: dict[str, Any] = {
        "name": collection_name or settings.policy_collection,
        "metadata": {"hnsw:space": "cosine", "content": "policy clauses, one chunk per clause"},
    }
    if embedding_function is not None:
        kwargs["embedding_function"] = embedding_function
    return client.get_or_create_collection(**kwargs)


def index_chunks(
    collection: Collection, chunks: Iterable[PolicyChunk], *, batch_size: int = 100
) -> int:
    """Upsert chunks into a collection.

    Upsert rather than add, so re-running ingestion after editing a policy document
    refreshes the affected clauses instead of duplicating them.

    Args:
        collection: Target collection.
        chunks: Chunks to write.
        batch_size: How many chunks to send per call.

    Returns:
        The number of chunks written.
    """
    batch = list(chunks)
    for start in range(0, len(batch), batch_size):
        window = batch[start : start + batch_size]
        collection.upsert(
            ids=[chunk.chunk_id for chunk in window],
            documents=[chunk.text for chunk in window],
            metadatas=[chunk.to_metadata() for chunk in window],
        )
    return len(batch)


def ingest_policies(
    policy_dir: str | Path | None = None,
    *,
    client: Any | None = None,
    collection_name: str | None = None,
    embedding_function: Any | None = None,
    reset: bool = False,
) -> tuple[Collection, list[PolicyChunk]]:
    """Chunk the policy documents and write them to Chroma.

    Args:
        policy_dir: Directory of policy documents; defaults to the configured one.
        client: Chroma client; defaults to the persistent one.
        collection_name: Collection name; defaults to the configured one.
        embedding_function: Embedding function; defaults to Chroma's built-in model.
        reset: Delete every existing document in the collection before writing. Use it when
            clause numbers have been renamed and stale ids would otherwise linger.

    Returns:
        The collection and the chunks that were written.
    """
    chunks = chunk_policies(policy_dir)
    collection = get_collection(
        client=client, collection_name=collection_name, embedding_function=embedding_function
    )
    if reset and collection.count():
        collection.delete(ids=collection.get(include=[])["ids"])
    index_chunks(collection, chunks)
    return collection, chunks


def query_policies(
    query: str,
    *,
    form: PolicyForm | str | None = None,
    k: int = 5,
    collection: Collection | None = None,
    clauses_only: bool = True,
) -> list[RetrievedClause]:
    """Search the clause index.

    Args:
        query: Natural-language question, e.g. "is hail damage covered".
        form: Restrict to one policy form — the usual case, since a claim is governed by
            exactly one document.
        k: How many hits to return.
        collection: An open collection; defaults to the configured persistent one.
        clauses_only: Exclude document front matter from the results.

    Returns:
        Hits ordered best-first.
    """
    collection = collection if collection is not None else get_collection()

    conditions: list[dict[str, Any]] = []
    if form is not None:
        conditions.append({"form": form.value if isinstance(form, PolicyForm) else form})
    if clauses_only:
        conditions.append({"is_clause": True})
    where: dict[str, Any] | None = None
    if len(conditions) == 1:
        where = conditions[0]
    elif conditions:
        where = {"$and": conditions}

    result = collection.query(
        query_texts=[query],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma types every result field as optional because it depends on `include`; we asked
    # for all three, so unpack defensively rather than indexing straight into a maybe-None.
    ids: list[str] = result["ids"][0]
    raw_documents = result["documents"]
    raw_metadatas = result["metadatas"]
    raw_distances = result["distances"]
    documents: list[str] = list(raw_documents[0]) if raw_documents else [""] * len(ids)
    metadatas: list[Mapping[str, Any]] = (
        list(raw_metadatas[0]) if raw_metadatas else [{}] * len(ids)
    )
    distances: list[float | None] = (
        list(raw_distances[0]) if raw_distances else [None] * len(ids)
    )

    hits: list[RetrievedClause] = []
    for chunk_id, text, metadata, distance in zip(
        ids, documents, metadatas, distances, strict=True
    ):
        hits.append(
            RetrievedClause(
                chunk_id=chunk_id,
                form=PolicyForm(str(metadata["form"])),
                clause=str(metadata.get("clause", "")),
                clause_title=str(metadata.get("clause_title", "")),
                section_title=str(metadata.get("section_title", "")),
                reference=str(metadata.get("reference", "")),
                text=text,
                distance=distance,
            )
        )
    return hits


def fetch_clause(reference: str, *, collection: Collection | None = None) -> RetrievedClause | None:
    """Look a clause up by address rather than by similarity.

    Some facts are addressed, not searched for: the deductible table is always `§1.2` and
    the total-loss threshold is always `§2.16`. Reading those by reference is both exact and
    cheaper than hoping an embedding lands on them. Where a clause was split across chunks
    the pieces are rejoined in order.

    Args:
        reference: A citation such as `STD-2026 §5.9.2`.
        collection: An open collection; defaults to the configured persistent one.

    Returns:
        The clause, or None if the reference names nothing in the index.

    Raises:
        ValueError: If `reference` is not a `FORM §clause` string.
    """
    form_value, _, clause = reference.partition(" ")
    if not clause.startswith("§"):
        raise ValueError(f"{reference!r} is not a 'FORM §clause' reference")
    form = PolicyForm(form_value)

    collection = collection if collection is not None else get_collection()
    found = collection.get(
        where={"$and": [{"form": form.value}, {"clause": clause}]},
        include=["documents", "metadatas"],
    )
    if not found["ids"]:
        return None

    documents: list[str] = list(found["documents"] or [])
    metadatas: list[Mapping[str, Any]] = list(found["metadatas"] or [])
    ordered = sorted(
        zip(documents, metadatas, strict=True),
        key=lambda pair: int(pair[1].get("part", 1) or 1),
    )
    first = ordered[0][1]
    return RetrievedClause(
        chunk_id=f"{form.value}#{clause}",
        form=form,
        clause=clause,
        clause_title=str(first.get("clause_title", "")),
        section_title=str(first.get("section_title", "")),
        reference=reference,
        text="\n\n".join(document for document, _ in ordered),
    )


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _summarize(chunks: Sequence[PolicyChunk]) -> str:
    """A one-block summary of a chunk set, for the CLI."""
    lines = [f"{len(chunks)} chunks from {len({chunk.document for chunk in chunks})} documents"]
    for form in PolicyForm:
        subset = [chunk for chunk in chunks if chunk.form is form]
        if not subset:
            continue
        longest = max(len(chunk.text) for chunk in subset)
        split = sum(1 for chunk in subset if chunk.parts > 1)
        lines.append(
            f"  {form.value}: {len(subset):>4} chunks, "
            f"longest {longest:>5} chars, {split} split pieces"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the policy index, or inspect it, from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy-dir", default=None, help="Directory of policy markdown files.")
    parser.add_argument("--dry-run", action="store_true", help="Chunk only; do not touch Chroma.")
    parser.add_argument("--reset", action="store_true", help="Clear the collection first.")
    parser.add_argument("--query", default=None, help="Run a search after ingesting.")
    parser.add_argument("--form", default=None, help="Restrict --query to one form, e.g. STD-2026.")
    parser.add_argument("-k", type=int, default=5, help="Hits to show for --query.")
    args = parser.parse_args(argv)

    if args.dry_run:
        chunks = chunk_policies(args.policy_dir)
        print(_summarize(chunks))
        return 0

    collection, chunks = ingest_policies(args.policy_dir, reset=args.reset)
    print(_summarize(chunks))
    print(f"collection '{collection.name}' now holds {collection.count()} chunks")

    if args.query:
        print(f"\nquery: {args.query!r}")
        for hit in query_policies(args.query, form=args.form, k=args.k, collection=collection):
            headline = " ".join(hit.text.splitlines()[-1].split())[:120]
            print(f"  {hit.reference:<18} distance={hit.distance:.4f}  {headline}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
