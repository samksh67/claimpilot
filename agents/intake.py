"""Intake agent — turns a raw submission into a validated `Claim`.

Input: free-text description, photo paths, policy number, optional police report PDF.
Output: a `Claim`, or a list of follow-up questions when required fields are missing.
An incomplete intake stops the graph rather than guessing.

The division of labour matters more than the model call. Anything derivable from the
submission is derived in Python — the policy form comes out of the policy number, the
report date defaults to the moment the submission reached us, and the required-field gate
is a plain dictionary lookup. Claude is asked only to do what needs reading comprehension:
classify the peril from a narrative, notice that a third party or an injury was mentioned,
and say when the story is too vague to identify a loss at all.

That split is what makes the node testable offline. `run_intake` takes a `client`, so the
tests inject a stub and never touch the network, and a model that returns nonsense degrades
to a deterministic claim with `peril_claimed=UNKNOWN` instead of crashing the graph.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, date, datetime
from typing import Any, Protocol

from pydantic import Field, ValidationError

from config import get_settings
from schemas import (
    Claim,
    ClaimSubmission,
    IntakeResult,
    PerilType,
    StrictModel,
    Vehicle,
    policy_form_from_number,
)

logger = logging.getLogger("claimpilot.intake")

# The fields intake refuses to invent. Everything else can be left blank and filled in by a
# later node; without these there is no claim to process at all.
REQUIRED_FIELD_QUESTIONS: dict[str, str] = {
    "claimant_name": (
        "Who is the named insured making this claim? Please give the full name as it "
        "appears on the policy."
    ),
    "claim_date": (
        "On what date did the loss happen? If you are unsure of the exact day, the closest "
        "date you can confirm is enough to open the claim."
    ),
}

TOOL_NAME = "record_claim_facts"

# Hand-written rather than generated from the Pydantic model: the tool schema is what the
# model actually reads, so it is worth keeping explicit and readable.
EXTRACTION_TOOL: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Record the structured facts an auto insurance claim narrative supports. Use null "
        "for anything the narrative does not state — do not guess."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "peril_claimed": {
                "type": "string",
                "enum": [peril.value for peril in PerilType],
                "description": (
                    "Which coverage the loss falls under. This is about the mechanism of "
                    "damage, NOT about who was at fault. "
                    "'collision': the insured's own vehicle was damaged by impact with a "
                    "vehicle or object, upset, or a pothole or curb strike — including "
                    "when someone else caused it and has admitted fault. "
                    "'comprehensive': the insured's own vehicle was damaged by theft, "
                    "fire, hail, flood, vandalism, glass breakage, or animal contact. "
                    "'collision+comprehensive': one event clearly caused both. "
                    "'liability': the claim is for injury or property damage the insured "
                    "caused to somebody else, with no damage claimed to the insured's own "
                    "vehicle. A claimant describing damage to their own car is never "
                    "'liability', however clearly the other driver was to blame. "
                    "'unknown': the narrative does not say what happened."
                ),
            },
            "third_party_involved": {
                "type": ["boolean", "null"],
                "description": "True if another identified person or vehicle was involved.",
            },
            "injuries_reported": {
                "type": ["boolean", "null"],
                "description": "True if anyone is described as hurt. Null if not mentioned.",
            },
            "incident_location": {
                "type": ["string", "null"],
                "description": "Where the loss happened, if the narrative names a place.",
            },
            "vehicle_year": {"type": ["integer", "null"]},
            "vehicle_make": {"type": ["string", "null"]},
            "vehicle_model": {"type": ["string", "null"]},
            "extracted_facts": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Each discrete fact the narrative asserts, one short sentence per "
                    "entry, in the claimant's own terms. Later agents compare these "
                    "against the photographs, so record what is claimed, not what is true."
                ),
            },
            "blocking_questions": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Questions that must be answered before the claim can be assessed at "
                    "all, because the narrative does not describe an identifiable loss. "
                    "Leave empty whenever the loss is identifiable — a merely thin "
                    "description is not blocking."
                ),
            },
        },
        "required": ["peril_claimed", "extracted_facts", "blocking_questions"],
    },
}

SYSTEM_PROMPT = (
    "You are the intake officer for an auto insurance claims system. You read a "
    "policyholder's own account of a loss and record what it says — nothing more. You do "
    "not decide coverage, estimate damage, or judge credibility; other specialists do "
    "that. Never invent a detail the claimant did not give you: an honest null is worth "
    "more downstream than a plausible guess."
)


class _MessagesClient(Protocol):
    """The slice of the Anthropic client this agent uses.

    Declared as a protocol so tests can pass a stub with the same shape.
    """

    @property
    def messages(self) -> Any: ...


class _IntakeExtraction(StrictModel):
    """What the model is asked to read out of the narrative."""

    peril_claimed: PerilType = PerilType.UNKNOWN
    third_party_involved: bool | None = None
    injuries_reported: bool | None = None
    incident_location: str | None = None
    vehicle_year: int | None = None
    vehicle_make: str | None = None
    vehicle_model: str | None = None
    extracted_facts: list[str] = Field(default_factory=list)
    blocking_questions: list[str] = Field(default_factory=list)


def _default_client() -> _MessagesClient:
    """Build an Anthropic client from settings.

    Returns:
        A configured client.

    Raises:
        RuntimeError: If no API key is configured.
    """
    from anthropic import Anthropic

    settings = get_settings()
    if settings.anthropic_api_key is None:
        raise RuntimeError("ANTHROPIC_API_KEY is not set; add it to .env (see .env.example)")
    return Anthropic(api_key=settings.anthropic_api_key.get_secret_value())


def _build_prompt(submission: ClaimSubmission) -> str:
    """Render the submission into the user turn of the extraction call."""
    known: dict[str, Any] = {
        "policy_number": submission.policy_number,
        "claimant_name": submission.claimant_name,
        "date_of_loss": str(submission.claim_date) if submission.claim_date else None,
        "incident_location": submission.incident_location,
        "vehicle": submission.vehicle.model_dump(exclude_none=True) or None,
        "police_report_number": submission.police_report_number,
    }
    parts = [
        "Already recorded on the submission form (do not contradict these):",
        json.dumps({key: value for key, value in known.items() if value is not None}, indent=2),
        "",
        "The claimant's account of the loss:",
        submission.description.strip(),
    ]
    if submission.photo_descriptions:
        parts += [
            "",
            "Captions supplied with the photographs:",
            *(f"- {caption}" for caption in submission.photo_descriptions),
        ]
    parts += ["", f"Record the facts with the {TOOL_NAME} tool."]
    return "\n".join(parts)


def _extract_with_llm(
    submission: ClaimSubmission, client: _MessagesClient, model: str
) -> _IntakeExtraction:
    """Ask Claude to read the narrative and return structured facts.

    Args:
        submission: The raw submission.
        client: An Anthropic-shaped client.
        model: The model id to call.

    Returns:
        The validated extraction.

    Raises:
        ValueError: If the response carries no usable tool call.
        ValidationError: If the tool input does not match `_IntakeExtraction`.
    """
    started = datetime.now(UTC)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        tools=[EXTRACTION_TOOL],
        tool_choice={"type": "tool", "name": TOOL_NAME},
        messages=[{"role": "user", "content": _build_prompt(submission)}],
    )

    usage = getattr(response, "usage", None)
    logger.info(
        json.dumps(
            {
                "event": "llm_call",
                "agent": "intake",
                "model": model,
                "policy_number": submission.policy_number,
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "latency_ms": round((datetime.now(UTC) - started).total_seconds() * 1000),
            }
        )
    )

    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", "") == TOOL_NAME:
            return _IntakeExtraction.model_validate(block.input)
    raise ValueError(f"model response contained no {TOOL_NAME} tool call")


def _extract(
    submission: ClaimSubmission, client: _MessagesClient | None, model: str, attempts: int = 2
) -> tuple[_IntakeExtraction, str | None]:
    """Run extraction with one retry, degrading to an empty extraction on failure.

    A claim is too important to drop because a model call misbehaved. If extraction cannot
    be completed the deterministic fields still produce a `Claim`; it simply carries
    `peril_claimed=UNKNOWN`, and the policy agent treats that as a fact to establish.

    Args:
        submission: The raw submission.
        client: An Anthropic-shaped client, or None to build the configured one.
        model: The model id to call.
        attempts: How many times to try before giving up.

    Returns:
        The extraction, and a note explaining any degradation.
    """
    try:
        client = client if client is not None else _default_client()
    except RuntimeError as error:
        return _IntakeExtraction(), f"Narrative extraction skipped: {error}."

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return _extract_with_llm(submission, client, model), None
        except Exception as error:  # noqa: BLE001 - any failure here degrades, never raises
            last_error = error
            logger.warning("intake extraction attempt %s/%s failed: %s", attempt, attempts, error)

    return (
        _IntakeExtraction(),
        f"Narrative extraction failed after {attempts} attempts ({last_error}); "
        "the claim was built from the submitted fields alone.",
    )


def _merge_vehicle(submitted: Vehicle, extraction: _IntakeExtraction) -> Vehicle:
    """Fill blank vehicle fields from the narrative, never overwriting a submitted one."""
    return submitted.model_copy(
        update={
            "year": submitted.year if submitted.year is not None else extraction.vehicle_year,
            "make": submitted.make if submitted.make is not None else extraction.vehicle_make,
            "model": submitted.model if submitted.model is not None else extraction.vehicle_model,
        }
    )


def _generate_claim_id(claim_date: date | None) -> str:
    """Mint a claim id such as `CP-20260119-3F9A2C`."""
    stamp = (claim_date or datetime.now(UTC).date()).strftime("%Y%m%d")
    return f"CP-{stamp}-{uuid.uuid4().hex[:6].upper()}"


def run_intake(
    submission: ClaimSubmission,
    *,
    client: _MessagesClient | None = None,
    model: str | None = None,
    claim_id: str | None = None,
) -> IntakeResult:
    """Parse a raw submission into a validated `Claim`, or ask for what is missing.

    Args:
        submission: The raw submission from the API or the Streamlit form.
        client: An Anthropic-shaped client. Defaults to one built from settings; tests
            inject a stub so the node runs offline.
        model: Model id for the extraction call. Defaults to the configured text model.
        claim_id: Claim id to use. Defaults to a generated one.

    Returns:
        An `IntakeResult` carrying either a complete `Claim` or the questions blocking it.
    """
    model = model or get_settings().text_model
    extraction, degradation_note = _extract(submission, client, model)

    missing_fields = [
        field
        for field in REQUIRED_FIELD_QUESTIONS
        if getattr(submission, field, None) in (None, "")
    ]
    questions = [REQUIRED_FIELD_QUESTIONS[field] for field in missing_fields]
    questions += [
        question for question in extraction.blocking_questions if question not in questions
    ]

    notes: list[str] = []
    if degradation_note:
        notes.append(degradation_note)
    if not submission.photo_paths:
        notes.append(
            "No photographs were supplied; damage assessment will fall back to the "
            "written description."
        )

    if questions:
        return IntakeResult(
            complete=False,
            missing_fields=missing_fields,
            follow_up_questions=questions,
            notes=" ".join(notes) or None,
        )

    assert submission.claimant_name is not None  # guaranteed by the required-field gate
    assert submission.claim_date is not None

    try:
        claim = Claim(
            claim_id=claim_id or _generate_claim_id(submission.claim_date),
            policy_number=submission.policy_number,
            policy_form=policy_form_from_number(submission.policy_number),
            claimant_name=submission.claimant_name,
            description=submission.description,
            claim_date=submission.claim_date,
            reported_date=submission.reported_date or submission.submitted_at.date(),
            policy_start_date=submission.policy_start_date,
            incident_location=submission.incident_location or extraction.incident_location,
            vehicle=_merge_vehicle(submission.vehicle, extraction),
            photo_paths=list(submission.photo_paths),
            photo_descriptions=list(submission.photo_descriptions),
            police_report_number=submission.police_report_number,
            police_report_path=submission.police_report_path,
            peril_claimed=extraction.peril_claimed,
            third_party_involved=extraction.third_party_involved,
            injuries_reported=extraction.injuries_reported,
            extracted_facts=list(extraction.extracted_facts),
            prior_claims=list(submission.prior_claims),
            policy_context=dict(submission.policy_context),
        )
    except ValidationError as error:
        # The dates contradict each other or the policy period. That is a real question for
        # the claimant, not a crash: a loss dated before inception is either a typo or a
        # coverage problem, and either way a human needs the answer before we proceed.
        return IntakeResult(
            complete=False,
            missing_fields=["claim_date"],
            follow_up_questions=[
                "The dates on this claim do not line up — please confirm the date of loss "
                "and the date you reported it. "
                f"({_first_error_message(error)})"
            ],
            notes=" ".join(notes) or None,
        )

    return IntakeResult(complete=True, claim=claim, notes=" ".join(notes) or None)


def _first_error_message(error: ValidationError) -> str:
    """The first validation message, for quoting back in a follow-up question."""
    errors = error.errors()
    if not errors:
        return "validation failed"
    return str(errors[0].get("msg", "validation failed")).removeprefix("Value error, ")
