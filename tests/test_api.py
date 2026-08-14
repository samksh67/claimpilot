"""Tests for the HTTP surface: submitting a claim and working the review queue.

These exercise the real routes and the real graph — only the two external services are
stood in for. `app.dependency_overrides` swaps the Anthropic client for `ScriptedAnthropic`
and the database for an in-memory one, which is the whole reason `get_history` and
`get_graph_deps` exist as dependencies rather than as module-level globals.

What is worth asserting here, over and above the graph tests:

* An escalated claim is in the queue by the time the POST responds. The caller should not
  have to do anything to put it there.
* A human's verdict closes the claim, and closing it twice is a conflict rather than a
  silent overwrite.
* An incomplete intake is a 200 with questions, not a 4xx. The claimant left something out;
  they did not make a bad request.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agents.policy_verification import TOOL_NAME as POLICY_TOOL
from api.main import app, get_graph_deps, get_history
from claims_history import ClaimsHistory
from config import get_settings
from schemas import DecisionOutcome, EvalDataset, ReviewStatus
from tests.conftest import ScriptedAnthropic, script, submission_for


@pytest.fixture
def scripted() -> ScriptedAnthropic:
    """A client that answers every agent with a clean, covered, approvable run."""
    return ScriptedAnthropic(script())


def client_for(
    scripted: ScriptedAnthropic, collection: Any, history: ClaimsHistory
) -> Iterator[TestClient]:
    """A test client whose two external dependencies are the offline stand-ins."""
    from graph import GraphDeps

    app.dependency_overrides[get_history] = lambda: history
    app.dependency_overrides[get_graph_deps] = lambda: GraphDeps(
        client=scripted, collection=collection, history=history
    )
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def client(
    scripted: ScriptedAnthropic, collection: Any, history: ClaimsHistory
) -> Iterator[TestClient]:
    """The default client: every agent answers cleanly."""
    yield from client_for(scripted, collection, history)


@pytest.fixture
def escalating_client(collection: Any, history: ClaimsHistory) -> Iterator[TestClient]:
    """A client whose policy agent is unsure, so every claim escalates."""
    floor = get_settings().min_confidence
    unsure = ScriptedAnthropic(
        script(**{POLICY_TOOL: {**script()[POLICY_TOOL], "confidence": floor - 0.2}})
    )
    yield from client_for(unsure, collection, history)


def submit(client: TestClient, dataset: EvalDataset, case_id: str, **overrides: Any) -> Any:
    """POST one eval case and return the decoded body."""
    submission = submission_for(dataset, case_id, **overrides)
    response = client.post("/claims", json=submission.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    return response.json()


# --------------------------------------------------------------------------------------
# Submission
# --------------------------------------------------------------------------------------


def test_a_clean_claim_comes_back_decided(client: TestClient, dataset: EvalDataset) -> None:
    body = submit(client, dataset, "CP-EVAL-001")

    assert body["status"] == "decided"
    assert body["decision"]["decision"] == DecisionOutcome.APPROVE
    assert body["queued_for_review"] is False
    assert body["errors"] == []


def test_the_response_shows_every_agents_work(client: TestClient, dataset: EvalDataset) -> None:
    """The UI renders each agent's output, so the API has to carry all of it."""
    body = submit(client, dataset, "CP-EVAL-001")

    assert body["policy_check"]["citations"]
    assert body["damage_report"]["estimated_repair_cost"]["low_usd"] > 0
    assert body["fraud_report"]["narrative"]
    assert body["decision"]["cited_clauses"]


def test_an_incomplete_submission_asks_questions_rather_than_failing(
    client: TestClient, dataset: EvalDataset
) -> None:
    body = submit(client, dataset, "CP-EVAL-001", claim_date=None)

    assert body["status"] == "needs_info"
    assert body["decision"] is None
    assert body["follow_up_questions"]


def test_a_malformed_policy_number_is_a_422(client: TestClient, dataset: EvalDataset) -> None:
    """Schema validation is the API's, not an agent's: this never reaches the graph."""
    submission = submission_for(dataset, "CP-EVAL-001").model_dump(mode="json")
    submission["policy_number"] = "not-a-policy"

    assert client.post("/claims", json=submission).status_code == 422


# --------------------------------------------------------------------------------------
# The review queue
# --------------------------------------------------------------------------------------


def test_an_escalated_claim_is_already_queued_when_the_post_returns(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    body = submit(escalating_client, dataset, "CP-EVAL-001")
    queue = escalating_client.get("/review-queue").json()

    assert body["decision"]["decision"] == DecisionOutcome.ESCALATE
    assert body["queued_for_review"] is True
    assert [item["claim_id"] for item in queue] == [body["claim_id"]]
    assert queue[0]["decision"]["escalation_reasons"]


def test_an_approved_claim_never_reaches_the_queue(
    client: TestClient, dataset: EvalDataset
) -> None:
    submit(client, dataset, "CP-EVAL-001")

    assert client.get("/review-queue").json() == []


def test_a_queue_entry_can_be_fetched_on_its_own(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    body = submit(escalating_client, dataset, "CP-EVAL-001")
    item = escalating_client.get(f"/review-queue/{body['claim_id']}").json()

    assert item["status"] == ReviewStatus.PENDING
    assert item["decision"]["claim_id"] == body["claim_id"]


def test_an_unqueued_claim_is_a_404(client: TestClient) -> None:
    assert client.get("/review-queue/CP-NOBODY").status_code == 404


# --------------------------------------------------------------------------------------
# Human decisions
# --------------------------------------------------------------------------------------


def test_a_human_approval_finalizes_the_claim(
    escalating_client: TestClient, dataset: EvalDataset, history: ClaimsHistory
) -> None:
    body = submit(escalating_client, dataset, "CP-EVAL-001")
    claim_id = body["claim_id"]

    response = escalating_client.post(
        f"/review-queue/{claim_id}/resolve",
        json={
            "decision": "APPROVE",
            "reviewer": "A. Adjuster",
            "note": "The photographs support the estimate; releasing payment.",
        },
    )
    resolved = response.json()

    assert response.status_code == 200, response.text
    assert resolved["status"] == ReviewStatus.APPROVED
    assert resolved["final_decision"] == DecisionOutcome.APPROVE
    assert resolved["final_payout_usd"] == body["decision"]["payout_estimate_usd"]
    assert resolved["reviewer"] == "A. Adjuster"
    assert escalating_client.get("/review-queue").json() == []
    assert [item.claim_id for item in history.reviews(status=ReviewStatus.APPROVED)] == [claim_id]


def test_a_human_denial_closes_the_claim_on_nothing(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    claim_id = submit(escalating_client, dataset, "CP-EVAL-001")["claim_id"]

    resolved = escalating_client.post(
        f"/review-queue/{claim_id}/resolve",
        json={"decision": "DENY", "note": "The loss falls outside the policy period."},
    ).json()

    assert resolved["status"] == ReviewStatus.DENIED
    assert resolved["final_payout_usd"] == 0.0


def test_resolving_the_same_claim_twice_is_a_conflict(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    claim_id = submit(escalating_client, dataset, "CP-EVAL-001")["claim_id"]
    payload = {"decision": "APPROVE", "note": "Paying it."}
    escalating_client.post(f"/review-queue/{claim_id}/resolve", json=payload)

    second = escalating_client.post(
        f"/review-queue/{claim_id}/resolve",
        json={"decision": "DENY", "note": "On reflection, no."},
    )

    assert second.status_code == 409


def test_resolving_an_unqueued_claim_is_a_404(client: TestClient) -> None:
    response = client.post(
        "/review-queue/CP-NOBODY/resolve", json={"decision": "APPROVE", "note": "Paying it."}
    )

    assert response.status_code == 404


def test_a_reviewer_cannot_escalate_or_skip_the_note(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    """Both rules live in the request model, so both are 422s before anything is written."""
    claim_id = submit(escalating_client, dataset, "CP-EVAL-001")["claim_id"]

    escalated = escalating_client.post(
        f"/review-queue/{claim_id}/resolve", json={"decision": "ESCALATE", "note": "Unsure."}
    )
    unexplained = escalating_client.post(
        f"/review-queue/{claim_id}/resolve", json={"decision": "APPROVE"}
    )

    assert escalated.status_code == 422
    assert unexplained.status_code == 422
    assert escalating_client.get("/review-queue").json()[0]["status"] == ReviewStatus.PENDING


# --------------------------------------------------------------------------------------
# Ops
# --------------------------------------------------------------------------------------


def test_health_reports_the_queue_depth(
    escalating_client: TestClient, dataset: EvalDataset
) -> None:
    submit(escalating_client, dataset, "CP-EVAL-001")
    body = escalating_client.get("/health").json()

    assert body == {"status": "ok", "pending_reviews": 1}
