"""FastAPI application: submit a claim, and work the human review queue.

Run with: `uvicorn api.main:app --reload`

Routes:

* `POST /claims` — run one submission through the whole graph and return every agent's
  output. An escalated decision is already in the review queue by the time this responds,
  because the graph puts it there.
* `GET /review-queue` — the claims waiting on a human, oldest first.
* `GET /review-queue/{claim_id}` — one queue entry, with the decision the graph made.
* `POST /review-queue/{claim_id}/resolve` — a human's approve/deny plus a note, which
  closes the claim.
* `GET /health` — liveness, plus how deep the queue is.

Two design notes worth stating, because they are what make this thing testable:

**Everything external arrives through a dependency.** `get_history` and `get_graph_deps`
are the only places the app reaches for a database, an Anthropic client, or a Chroma
collection. The test suite overrides both and exercises the real routes against an
in-memory store and a scripted model — no network, no files on disk.

**Nothing is opened until something asks for it.** Building the graph's dependencies means
constructing an API client and opening the policy index, which is slow and needs a key.
Doing that at import time would make the module unimportable without one; doing it on first
use means `GET /health` works on a machine that has never been configured.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, status

from api.models import ClaimRunResponse, ReviewResolution, RunStatus
from claims_history import ClaimsHistory, ReviewAlreadyResolved, ReviewNotFound
from graph import GraphDeps, run_claim
from schemas import ClaimSubmission, ReviewQueueItem, ReviewStatus


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Hold the lazily-built dependencies for the life of the process."""
    app.state.history = None
    app.state.graph_deps = None
    try:
        yield
    finally:
        history: ClaimsHistory | None = app.state.history
        if history is not None:
            history.close()


app = FastAPI(
    title="ClaimPilot",
    version="0.1.0",
    summary="Agentic auto insurance claims processing, with human review for the hard ones.",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------------------
# Dependencies
# --------------------------------------------------------------------------------------


def get_history(request: Request) -> ClaimsHistory:
    """The process-wide claims database, opened on first use.

    One `ClaimsHistory` is shared by every request. It is safe across the thread pool
    FastAPI runs synchronous endpoints on — see the locking note in `claims_history`.
    """
    if request.app.state.history is None:
        request.app.state.history = ClaimsHistory()
    return request.app.state.history  # type: ignore[no-any-return]


def get_graph_deps(request: Request) -> GraphDeps:
    """The services the graph nodes talk to, built on first use.

    Raises:
        HTTPException: 503 when the pipeline cannot be built — almost always a missing
            `ANTHROPIC_API_KEY`, which is a configuration problem the caller should see
            stated rather than a stack trace.
    """
    if request.app.state.graph_deps is None:
        from agents.llm import default_client
        from policy_store import get_collection

        try:
            request.app.state.graph_deps = GraphDeps(
                client=default_client(),
                collection=get_collection(),
                history=get_history(request),
            )
        except Exception as error:  # noqa: BLE001 - reported to the caller, not swallowed
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"the claims pipeline is not available: {error}",
            ) from error
    return request.app.state.graph_deps  # type: ignore[no-any-return]


# The two injected services, named once so every route reads as an ordinary function.
HistoryDep = Annotated[ClaimsHistory, Depends(get_history)]
PipelineDep = Annotated[GraphDeps, Depends(get_graph_deps)]
ClaimIdPath = Annotated[str, Path(description="The escalated claim's id.")]


# --------------------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------------------


@app.post("/claims", response_model=ClaimRunResponse, tags=["claims"])
def submit_claim(submission: ClaimSubmission, deps: PipelineDep) -> ClaimRunResponse:
    """Run one claim through intake, policy, damage, fraud, and adjudication.

    The response carries every agent's output, not just the verdict, so the UI can show its
    working. A submission intake could not complete comes back as a 200 with follow-up
    questions — the claimant is being asked something, which is not a client error.

    Args:
        submission: The raw claim.
        deps: The services the graph talks to.

    Returns:
        The run's outcome: a decision, or the questions blocking one.

    Raises:
        HTTPException: 500 if the run reached neither a decision nor a question.
    """
    result = ClaimRunResponse.from_state(run_claim(submission, deps=deps))
    if result.status is RunStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message": "the claim did not reach a decision",
                "run_id": result.run_id,
                "errors": result.errors,
            },
        )
    return result


# --------------------------------------------------------------------------------------
# Human review queue
# --------------------------------------------------------------------------------------


@app.get("/review-queue", response_model=list[ReviewQueueItem], tags=["review"])
def list_review_queue(
    history: HistoryDep,
    review_status: Annotated[
        ReviewStatus,
        Query(
            alias="status",
            description="Which entries to list. Defaults to the claims still awaiting a human.",
        ),
    ] = ReviewStatus.PENDING,
) -> list[ReviewQueueItem]:
    """List escalated claims, oldest first.

    Each entry carries the whole `Decision` the graph made, so the reviewer opens the file
    the pipeline actually decided on rather than a summary of it.

    Args:
        review_status: Status filter, `pending` by default.
        history: The claims database.

    Returns:
        The matching queue entries.
    """
    return history.reviews(status=review_status)


@app.get("/review-queue/{claim_id}", response_model=ReviewQueueItem, tags=["review"])
def get_review(claim_id: ClaimIdPath, history: HistoryDep) -> ReviewQueueItem:
    """Fetch one queue entry.

    Raises:
        HTTPException: 404 if the claim was never escalated.
    """
    item = history.get_review(claim_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{claim_id} is not in the review queue",
        )
    return item


@app.post("/review-queue/{claim_id}/resolve", response_model=ReviewQueueItem, tags=["review"])
def resolve_review(
    claim_id: ClaimIdPath, resolution: ReviewResolution, history: HistoryDep
) -> ReviewQueueItem:
    """Record a human adjuster's verdict, which finalizes the claim.

    The graph's decision is kept as it was written; the human's outcome, note, and the
    amount the claim closed on are recorded alongside it, and the claim's own history row is
    restated to match. Resolving twice is a 409 rather than a silent overwrite: the first
    reviewer's reasoning is part of the file.

    Args:
        resolution: The reviewer's approve/deny, note, and name.
        claim_id: The escalated claim.
        history: The claims database.

    Returns:
        The resolved queue entry.

    Raises:
        HTTPException: 404 if the claim was never escalated, 409 if it is already resolved.
    """
    try:
        return history.resolve_review(
            claim_id,
            outcome=resolution.decision,
            reviewer=resolution.reviewer,
            note=resolution.note,
        )
    except ReviewNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"{claim_id} is not in the review queue",
        ) from error
    except ReviewAlreadyResolved as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error


# --------------------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------------------


@app.get("/health", tags=["ops"])
def health(history: HistoryDep) -> dict[str, Any]:
    """Liveness, plus how many claims are waiting on a human."""
    return {"status": "ok", "pending_reviews": len(history.pending_reviews())}
