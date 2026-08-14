"""SQLite store for closed claims and the human review queue.

Two tables in one file, because they are the two things the graph needs to remember
between runs:

* **`claims`** — every claim that reached a decision. The fraud agent's duplicate check
  reads it: "two or more claims within twelve months sharing substantially similar facts,
  damage patterns, or repair facilities" is an indicator on all four policy forms, and it
  cannot be evaluated from the submission in front of you.
* **`review_queue`** — the claims the adjudicator escalated, with the whole `Decision`
  stored as JSON so a reviewer sees exactly what the graph saw.

The store is deliberately dumb. It holds rows and hands them back; every judgement about
what a row *means* belongs to an agent, and the one state transition it does own — a
pending review becoming a resolved one — is delegated to `ReviewQueueItem.resolve`, so the
rule that a resolution carries a verdict, a payout, and a timestamp is enforced by the
schema rather than by this file. Rows are written with `INSERT OR REPLACE`, so re-running
the same claim through the graph updates its record rather than accumulating duplicates
that the duplicate check would then trip over.

The queue row keeps the whole item as JSON in `payload`; the columns beside it exist so the
queue can be filtered without parsing every row. `payload` is the record of truth, and the
amount a claim finally closed on belongs to the `claims` table, which is where anything
asking about money should look.

A submission can also carry `prior_claims` inline, which is how the eval set ships claim
history without a seeded database. The fraud agent merges both sources; this module is only
responsible for the persistent half.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import date, timedelta
from pathlib import Path
from types import TracebackType
from typing import Self

from config import get_settings
from schemas import (
    Claim,
    Decision,
    DecisionOutcome,
    PriorClaim,
    ReviewQueueItem,
    ReviewStatus,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS claims (
    claim_id        TEXT PRIMARY KEY,
    policy_number   TEXT NOT NULL,
    claim_date      TEXT NOT NULL,
    reported_date   TEXT NOT NULL,
    description     TEXT NOT NULL,
    repair_facility TEXT,
    paid_usd        REAL,
    decision        TEXT,
    recorded_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS claims_by_policy ON claims (policy_number, claim_date);

CREATE TABLE IF NOT EXISTS review_queue (
    claim_id       TEXT PRIMARY KEY,
    status         TEXT NOT NULL,
    queued_at      TEXT NOT NULL,
    payload        TEXT NOT NULL,
    reviewer       TEXT,
    reviewer_note  TEXT,
    final_decision TEXT,
    resolved_at    TEXT
);

CREATE INDEX IF NOT EXISTS review_queue_by_status ON review_queue (status, queued_at);
"""

# The window every form's duplicate-claim indicator is written against.
DUPLICATE_WINDOW_DAYS = 365


class ReviewNotFound(LookupError):
    """No claim with that id was ever escalated."""


class ReviewAlreadyResolved(RuntimeError):
    """A human has already decided this claim; deciding it twice would lose the first."""


class ClaimsHistory:
    """A connection to the claims database.

    Usable as a context manager::

        with ClaimsHistory() as history:
            priors = history.prior_claims("MMA-STD-880214", before=date(2026, 3, 9))

    One instance is safe to share across threads, which is what the FastAPI app does: the
    connection is opened with `check_same_thread=False` and every statement runs under a
    lock. SQLite would otherwise refuse a connection used from a thread other than the one
    that opened it, and FastAPI runs synchronous endpoints on a thread pool.

    Args:
        path: Location of the database file. Defaults to the configured `db_path`.
            Pass `":memory:"` for a throwaway store, which is what the tests use.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        settings = get_settings()
        resolved = path if path is not None else settings.resolve(settings.db_path)
        if resolved != ":memory:":
            resolved = Path(resolved)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved = str(resolved)
        self.path = resolved
        # Reentrant, because the read-modify-write in `resolve_review` holds the lock
        # across statements that take it again.
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(resolved, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.executescript(SCHEMA)
            self._connection.commit()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying connection."""
        with self._lock:
            self._connection.close()

    def _execute(self, sql: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        """Run one statement under the lock and return whatever it selected.

        Committing after a read is a no-op, so reads and writes can share one path.

        Args:
            sql: The statement.
            parameters: Its bound parameters.

        Returns:
            The rows the statement produced; empty for a write.
        """
        with self._lock:
            rows = self._connection.execute(sql, parameters).fetchall()
            self._connection.commit()
            return rows

    # ----------------------------------------------------------------------------------
    # Claims
    # ----------------------------------------------------------------------------------

    def record_claim(
        self,
        claim: Claim,
        *,
        decision: Decision | None = None,
        repair_facility: str | None = None,
    ) -> None:
        """Write a claim to the history, replacing any earlier record of the same id.

        Args:
            claim: The claim as intake parsed it.
            decision: The adjudicator's outcome, when the run reached one.
            repair_facility: The shop handling the repair, where it is known. The
                duplicate check compares facilities across claims, so this is worth
                recording even though nothing else reads it yet.
        """
        self._execute(
            """
            INSERT OR REPLACE INTO claims
                (claim_id, policy_number, claim_date, reported_date, description,
                 repair_facility, paid_usd, decision)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim.claim_id,
                claim.policy_number,
                claim.claim_date.isoformat(),
                claim.reported_date.isoformat(),
                claim.description,
                repair_facility,
                decision.payout_estimate_usd if decision is not None else None,
                decision.decision.value if decision is not None else None,
            ),
        )

    def record_prior(self, policy_number: str, prior: PriorClaim) -> None:
        """Write a historical claim straight from a `PriorClaim`.

        `record_claim` is for claims this graph has just processed; this is for history
        that arrived some other way — a seeded fixture, or the `prior_claims` a submission
        carried inline that ought to be remembered for next time.

        Args:
            policy_number: The policy the claim belongs to.
            prior: The historical claim.
        """
        self._execute(
            """
            INSERT OR REPLACE INTO claims
                (claim_id, policy_number, claim_date, reported_date, description,
                 repair_facility, paid_usd, decision)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prior.claim_id,
                policy_number,
                prior.claim_date.isoformat(),
                prior.claim_date.isoformat(),
                prior.description,
                prior.repair_facility,
                prior.paid_usd,
                "APPROVE" if prior.paid_usd else None,
            ),
        )

    def prior_claims(
        self,
        policy_number: str,
        *,
        before: date,
        within_days: int = DUPLICATE_WINDOW_DAYS,
        exclude_claim_id: str | None = None,
    ) -> list[PriorClaim]:
        """Every earlier claim on one policy, most recent first.

        Args:
            policy_number: The policy to look up.
            before: The date of the claim being assessed; only losses strictly earlier
                than this are returned.
            within_days: How far back to look. Defaults to the twelve-month window the
                duplicate-claim indicator is written against.
            exclude_claim_id: A claim id to leave out — the one being assessed, when it
                has already been written to the history by an earlier run.

        Returns:
            The matching prior claims.
        """
        rows = self._execute(
            """
            SELECT claim_id, claim_date, description, repair_facility, paid_usd
            FROM claims
            WHERE policy_number = ?
              AND claim_date < ?
              AND claim_date >= ?
              AND claim_id IS NOT ?
            ORDER BY claim_date DESC
            """,
            (
                policy_number,
                before.isoformat(),
                (before - timedelta(days=within_days)).isoformat(),
                exclude_claim_id,
            ),
        )

        return [
            PriorClaim(
                claim_id=row["claim_id"],
                claim_date=date.fromisoformat(row["claim_date"]),
                description=row["description"],
                paid_usd=row["paid_usd"],
                repair_facility=row["repair_facility"],
            )
            for row in rows
        ]

    # ----------------------------------------------------------------------------------
    # Review queue
    # ----------------------------------------------------------------------------------

    def enqueue_review(self, item: ReviewQueueItem) -> None:
        """Add an escalated claim to the review queue, replacing any earlier entry."""
        self._write_review(item)

    def _write_review(self, item: ReviewQueueItem) -> None:
        """Write a queue entry, whether it is newly escalated or freshly resolved."""
        self._execute(
            """
            INSERT OR REPLACE INTO review_queue
                (claim_id, status, queued_at, payload, reviewer, reviewer_note,
                 final_decision, resolved_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item.claim_id,
                item.status.value,
                item.queued_at.isoformat(),
                item.model_dump_json(),
                item.reviewer,
                item.reviewer_note,
                item.final_decision.value if item.final_decision else None,
                item.resolved_at.isoformat() if item.resolved_at else None,
            ),
        )

    def reviews(self, *, status: ReviewStatus | None = None) -> list[ReviewQueueItem]:
        """Queue entries, oldest first.

        Args:
            status: Only entries in this state. Defaults to None, which returns the whole
                queue including the claims a human has already closed.

        Returns:
            The matching entries.
        """
        if status is None:
            rows = self._execute("SELECT payload FROM review_queue ORDER BY queued_at")
        else:
            rows = self._execute(
                "SELECT payload FROM review_queue WHERE status = ? ORDER BY queued_at",
                (status.value,),
            )
        return [ReviewQueueItem.model_validate_json(row["payload"]) for row in rows]

    def pending_reviews(self) -> list[ReviewQueueItem]:
        """Every claim still waiting on a human adjuster, oldest first."""
        return self.reviews(status=ReviewStatus.PENDING)

    def get_review(self, claim_id: str) -> ReviewQueueItem | None:
        """One queue entry by claim id, or None when the claim was never escalated."""
        rows = self._execute("SELECT payload FROM review_queue WHERE claim_id = ?", (claim_id,))
        return ReviewQueueItem.model_validate_json(rows[0]["payload"]) if rows else None

    def resolve_review(
        self,
        claim_id: str,
        *,
        outcome: DecisionOutcome,
        reviewer: str | None = None,
        note: str | None = None,
    ) -> ReviewQueueItem:
        """Record a human adjuster's verdict and close the claim on it.

        Two rows move together, which is why this is one method rather than two calls: the
        queue entry becomes resolved, and the claim's own record in `claims` is restated to
        the human's outcome and the amount it closed on. Leaving the second half undone
        would mean the next claim's duplicate check reads a payout the adjuster overruled.

        Args:
            claim_id: The escalated claim.
            outcome: `APPROVE` or `DENY`.
            reviewer: Who decided it.
            note: The reviewer's reasoning.

        Returns:
            The resolved queue entry.

        Raises:
            ReviewNotFound: If the claim was never escalated.
            ReviewAlreadyResolved: If a human has already decided it.
            ValueError: If the outcome is `ESCALATE`.
        """
        with self._lock:
            item = self.get_review(claim_id)
            if item is None:
                raise ReviewNotFound(claim_id)
            if item.is_resolved:
                raise ReviewAlreadyResolved(
                    f"{claim_id} was already resolved as {item.status.value}"
                )

            resolved = item.resolve(outcome, reviewer=reviewer, note=note)
            self._write_review(resolved)
            self._execute(
                "UPDATE claims SET decision = ?, paid_usd = ? WHERE claim_id = ?",
                (outcome.value, resolved.final_payout_usd, claim_id),
            )
            return resolved


def seed_history(claims: list[tuple[str, PriorClaim]], *, path: str | Path | None = None) -> int:
    """Write `(policy_number, PriorClaim)` pairs into the history, for demos and fixtures.

    Args:
        claims: The pairs to write.
        path: Database location; defaults to the configured one.

    Returns:
        How many rows were written.
    """
    with ClaimsHistory(path) as history:
        for policy_number, prior in claims:
            history.record_prior(policy_number, prior)
    return len(claims)
