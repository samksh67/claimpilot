"""Streamlit front end.

Run with: `streamlit run ui/app.py`

Two screens. **Submit a claim** takes a description, a policy number, and photographs, then
streams the claim through the five agents so each one's output appears as it is produced,
ending in the decision with its justification and the policy clauses it rests on. **Review
queue** is the adjuster's side: the claims the graph escalated, each with the file it
decided on and an approve/deny control that closes it.

The screen layout lives here. Talking to the pipeline lives in `ui/services.py`, and
drawing each agent's report lives in `ui/render.py`.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import ValidationError

# `streamlit run ui/app.py` puts `ui/` on the path, not the repo root, so the project's
# own modules are unimportable until the root is added.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(ROOT_DIR))

from claims_history import ReviewAlreadyResolved, ReviewNotFound  # noqa: E402
from config import get_settings  # noqa: E402
from graph import ADJUDICATE, DAMAGE, FRAUD, INTAKE, POLICY, REVIEW_QUEUE  # noqa: E402
from schemas import (  # noqa: E402
    ClaimState,
    ClaimSubmission,
    DecisionOutcome,
    ReviewStatus,
    Vehicle,
)
from ui import render, services  # noqa: E402
from ui.services import PIPELINE_STEPS, PipelineStep, PipelineUnavailable  # noqa: E402

st.set_page_config(page_title="ClaimPilot", page_icon="🚗", layout="wide")

# What a blank form starts from, in one place so "clear" and "load a sample" are the same
# operation with different values. These are *defaults* handed to the widgets rather than
# widget keys: a widget whose default changes is re-created with the new value, which is
# what makes pre-filling the form from a sample claim work without fighting session state.
BLANK_FORM: dict[str, Any] = {
    "policy_number": "",
    "description": "",
    "claimant_name": "",
    "claim_date": None,
    "reported_date": None,
    "policy_start_date": None,
    "incident_location": "",
    "vehicle_year": None,
    "vehicle_make": "",
    "vehicle_model": "",
    "vehicle_odometer": None,
    "vehicle_acv": None,
    "vehicle_vin": "",
    "police_report_number": "",
    "captions": "",
    "policy_context": "",
}


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------


def draw_sidebar() -> None:
    """Draw configuration status, the routing thresholds, and the synthetic-data notice."""
    settings = get_settings()
    with st.sidebar:
        st.title("🚗 ClaimPilot")
        st.caption("Agentic auto insurance claims processing.")

        readiness = services.check_readiness()
        if readiness.ready:
            st.success(f"Ready · {readiness.policy_clauses} policy clauses indexed")
        else:
            st.error("Not ready to run claims")
            for blocker in readiness.blockers:
                st.markdown(f"- {blocker}")

        st.divider()
        st.markdown("**Escalation thresholds**")
        st.markdown(
            f"- Confidence below **{settings.min_confidence:.0%}**\n"
            f"- Payout above **${settings.max_auto_payout_usd:,.0f}**\n"
            f"- Fraud score above **{settings.max_fraud_score}**"
        )
        st.caption("Any one of these sends the claim to a human. Nothing auto-approves past them.")

        st.divider()
        st.markdown(
            f"**Models**  \ntext `{settings.text_model}`  \nvision `{settings.vision_model}`"
        )
        st.caption(f"Tracing: `{settings.tracing_mode}`")

        st.divider()
        st.caption(
            "Every policy, claim, name, VIN, and photograph in this demo is synthetic. "
            "No real personal data is used."
        )


# --------------------------------------------------------------------------------------
# Submission form
# --------------------------------------------------------------------------------------


def form_defaults() -> dict[str, Any]:
    """The values the form's widgets are currently defaulted to."""
    return st.session_state.setdefault("form_defaults", dict(BLANK_FORM))


def apply_form_values(values: dict[str, Any]) -> None:
    """Replace the form's defaults, so the next script run draws the new values."""
    st.session_state["form_defaults"] = {**BLANK_FORM, **values}


def draw_sample_picker() -> None:
    """Offer the eval-set claims as one-click form fills.

    These are the same thirty claims the eval harness scores, so a demonstration runs a case
    whose right answer is already written down — including the deniable ones and the ones
    that should escalate.
    """
    samples = services.sample_claims()
    if not samples:
        return

    left, middle, right = st.columns([6, 1, 1])
    with left:
        choice = st.selectbox(
            "Load a sample claim from the eval set",
            options=list(samples),
            format_func=lambda case_id: services.sample_label(samples[case_id]),
            index=None,
            placeholder="Start from a known case, or fill the form in yourself…",
            key="sample_choice",
        )
    with middle:
        st.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
        load = st.button("Load", use_container_width=True, disabled=choice is None)
    with right:
        st.markdown("<div style='height:1.85rem'></div>", unsafe_allow_html=True)
        clear = st.button("Clear", use_container_width=True)

    if load and choice is not None:
        case = samples[choice]
        apply_form_values(
            {
                "policy_number": case.policy_number,
                "description": case.description,
                "claimant_name": case.claimant_name,
                "claim_date": case.claim_date,
                "reported_date": case.reported_date,
                "policy_start_date": case.policy_start_date,
                "incident_location": case.incident_location,
                "vehicle_year": case.vehicle.year,
                "vehicle_make": case.vehicle.make or "",
                "vehicle_model": case.vehicle.model or "",
                "vehicle_odometer": case.vehicle.odometer_miles,
                "vehicle_acv": case.vehicle.acv_usd,
                "vehicle_vin": case.vehicle.vin or "",
                "police_report_number": case.police_report_number or "",
                "captions": "\n".join(case.photo_descriptions),
                "policy_context": services.dump_policy_context(case.policy_context),
            }
        )
        # Carried outside the form because they have no widget: the sample's photograph
        # paths and its prior claims, which the fraud agent's duplicate check reads.
        st.session_state["sample_photo_paths"] = list(case.photos)
        st.session_state["sample_prior_claims"] = list(case.prior_claims)
        st.session_state.pop("last_run", None)
        st.rerun()

    if clear:
        apply_form_values({})
        st.session_state["sample_photo_paths"] = []
        st.session_state["sample_prior_claims"] = []
        st.session_state.pop("last_run", None)
        st.rerun()


def draw_form() -> ClaimSubmission | None:
    """Draw the claim submission form.

    Returns:
        The validated submission when the form was submitted and every field parsed;
        None while the form is only being filled in, or when validation failed and the
        problem has been shown on screen.
    """
    defaults = form_defaults()
    values: dict[str, Any] = {}

    with st.form("claim_form"):
        st.markdown("#### The loss")
        first, second = st.columns([1, 2])
        with first:
            values["policy_number"] = st.text_input(
                "Policy number",
                value=defaults["policy_number"],
                placeholder="MMA-STD-880214",
                help="Form tiers: BAS Basic, STD Standard, PRM Premium, LGP Legacy Plus.",
            )
            values["claimant_name"] = st.text_input(
                "Claimant name", value=defaults["claimant_name"]
            )
            values["incident_location"] = st.text_input(
                "Where it happened", value=defaults["incident_location"]
            )
        with second:
            values["description"] = st.text_area(
                "What happened?",
                value=defaults["description"],
                height=142,
                placeholder="In the claimant's own words — the fuller the account, the fewer "
                "follow-up questions intake comes back with.",
            )

        dates = st.columns(3)
        with dates[0]:
            values["claim_date"] = st.date_input(
                "Date of loss", value=defaults["claim_date"], format="YYYY-MM-DD"
            )
        with dates[1]:
            values["reported_date"] = st.date_input(
                "Date reported", value=defaults["reported_date"], format="YYYY-MM-DD"
            )
        with dates[2]:
            values["policy_start_date"] = st.date_input(
                "Policy start date",
                value=defaults["policy_start_date"],
                format="YYYY-MM-DD",
                help="From the declarations page. The fraud agent measures inception "
                "proximity against it.",
            )

        st.markdown("#### The vehicle")
        fields = st.columns(6)
        with fields[0]:
            values["vehicle_year"] = st.number_input(
                "Year",
                value=defaults["vehicle_year"],
                min_value=1950,
                max_value=2035,
                step=1,
                format="%d",
            )
        with fields[1]:
            values["vehicle_make"] = st.text_input("Make", value=defaults["vehicle_make"])
        with fields[2]:
            values["vehicle_model"] = st.text_input("Model", value=defaults["vehicle_model"])
        with fields[3]:
            values["vehicle_odometer"] = st.number_input(
                "Odometer (mi)",
                value=defaults["vehicle_odometer"],
                min_value=0,
                step=1_000,
                format="%d",
            )
        with fields[4]:
            values["vehicle_acv"] = st.number_input(
                "Cash value ($)",
                value=defaults["vehicle_acv"],
                min_value=0.0,
                step=500.0,
                help="Used for the total-loss test: an estimate past the form's threshold "
                "settles as a total loss.",
            )
        with fields[5]:
            values["vehicle_vin"] = st.text_input("VIN", value=defaults["vehicle_vin"])

        st.markdown("#### Evidence")
        uploads = st.file_uploader(
            "Damage photographs",
            type=["jpg", "jpeg", "png", "gif", "webp"],
            accept_multiple_files=True,
            help="The first six are sent to the vision model; anything over 3.5 MB is "
            "reported as unreadable rather than silently dropped.",
        )
        values["captions"] = st.text_area(
            "Photo captions — one line per photograph",
            value=defaults["captions"],
            height=90,
            help="Captions stand in for photographs the model cannot read, and let you run "
            "a claim end to end with no images at all.",
        )
        values["police_report_number"] = st.text_input(
            "Police report number", value=defaults["police_report_number"]
        )

        with st.expander("Declarations context (optional JSON)"):
            st.caption(
                "Facts from the declarations page the claim turns on: named operators, "
                "endorsements, mid-term coverage changes, declared modifications."
            )
            values["policy_context"] = st.text_area(
                "policy_context",
                value=defaults["policy_context"],
                height=110,
                label_visibility="collapsed",
            )

        priors = st.session_state.get("sample_prior_claims") or []
        if priors:
            st.caption(
                f"{len(priors)} prior claim(s) from the loaded sample will be submitted with "
                "this claim, for the fraud agent's duplicate check."
            )

        submitted = st.form_submit_button("Run the pipeline", type="primary")

    if not submitted:
        return None

    return build_submission(values, uploads)


def build_submission(values: dict[str, Any], uploads: list[Any]) -> ClaimSubmission | None:
    """Turn the form's contents into a validated `ClaimSubmission`.

    Args:
        values: What each widget returned.
        uploads: Whatever the file uploader returned.

    Returns:
        The submission, or None when something did not validate — in which case the reason
        is already on screen.
    """
    try:
        context = services.parse_policy_context(values["policy_context"])
    except ValueError as error:
        st.error(str(error))
        return None

    photo_paths, captions = services.build_photo_fields(
        services.save_uploaded_photos(uploads),
        values["captions"],
        fallback_paths=st.session_state.get("sample_photo_paths") or [],
    )

    def text(field: str) -> str | None:
        """The field's contents, or None when the claimant left it blank."""
        return values[field].strip() or None

    try:
        return ClaimSubmission(
            policy_number=values["policy_number"].strip(),
            description=values["description"].strip(),
            claimant_name=text("claimant_name"),
            claim_date=values["claim_date"],
            reported_date=values["reported_date"] or date.today(),
            policy_start_date=values["policy_start_date"],
            incident_location=text("incident_location"),
            vehicle=Vehicle(
                year=values["vehicle_year"],
                make=text("vehicle_make"),
                model=text("vehicle_model"),
                odometer_miles=values["vehicle_odometer"],
                acv_usd=values["vehicle_acv"],
                vin=text("vehicle_vin"),
            ),
            photo_paths=photo_paths,
            photo_descriptions=captions,
            police_report_number=text("police_report_number"),
            prior_claims=list(st.session_state.get("sample_prior_claims") or []),
            policy_context=context,
        )
    except ValidationError as error:
        st.error("The submission is not valid yet:")
        for problem in error.errors():
            field = " → ".join(str(part) for part in problem["loc"]) or "submission"
            st.markdown(f"- **{field}**: {problem['msg']}")
        return None


# --------------------------------------------------------------------------------------
# The live pipeline view
# --------------------------------------------------------------------------------------

STEP_ICONS = {"complete": "✅", "running": "⏳", "pending": "⚪", "skipped": "⏭️"}


def step_body(step: PipelineStep, state: ClaimState) -> None:
    """Draw whatever the given node wrote onto the state."""
    if step.node == INTAKE:
        if state.claim is not None:
            render.claim_summary(state.claim)
        elif state.follow_up_questions:
            render.follow_up_questions(state.follow_up_questions)
    elif step.node == POLICY and state.policy_check is not None:
        render.policy_check(state.policy_check)
    elif step.node == DAMAGE and state.damage_report is not None:
        render.damage_report(state.damage_report)
    elif step.node == FRAUD and state.fraud_report is not None:
        render.fraud_report(state.fraud_report)
    elif step.node == ADJUDICATE and state.decision is not None:
        render.decision(state.decision)
    elif step.node == REVIEW_QUEUE and state.decision is not None:
        st.info(
            f"{state.decision.claim_id} is in the human review queue. "
            "Open the **Review queue** tab to work it."
        )
    else:
        st.caption("This node wrote nothing — see the run's errors below.")


def skip_reason(step: PipelineStep, state: ClaimState) -> str:
    """Explain why a node never ran on a finished run."""
    if step.node == REVIEW_QUEUE:
        return "not needed — the decision did not escalate"
    if state.claim is None:
        return "skipped — intake needs more information first"
    return "did not run"


def draw_pipeline(state: ClaimState, *, completed: list[str], finished: bool) -> None:
    """Draw every step of the graph with its current status.

    The whole strip is redrawn on each node event rather than patched in place: five
    redraws a run is nothing, and one drawing function means a run reloaded from session
    state looks exactly like the run that was watched live.

    Args:
        state: The run state as it stands.
        completed: Node names that have finished, in order.
        finished: Whether the run is over, which turns unreached steps from pending
            into skipped.
    """
    running = None
    if not finished:
        remaining = [step.node for step in PIPELINE_STEPS if step.node not in completed]
        running = remaining[0] if remaining else None

    for step in PIPELINE_STEPS:
        if step.node in completed:
            status, label = "complete", step.label
        elif step.node == running:
            status, label = "running", f"{step.label} — working…"
        elif finished:
            status, label = "skipped", f"{step.label} — {skip_reason(step, state)}"
        else:
            status, label = "pending", f"{step.label} — {step.blurb}"

        if status == "complete":
            # Only the step that just finished opens itself, so the strip stays readable.
            newest = completed[-1] == step.node and not finished
            with st.status(f"{STEP_ICONS[status]} {label}", state="complete", expanded=newest):
                step_body(step, state)
        elif status == "running":
            st.status(f"{STEP_ICONS[status]} {label}", state="running", expanded=False)
        else:
            st.markdown(f"{STEP_ICONS[status]} {label}")


def draw_outcome(state: ClaimState) -> None:
    """Draw the run's headline result underneath the pipeline strip."""
    st.divider()
    if state.decision is not None:
        st.markdown("### Decision")
        render.decision(state.decision)
    elif state.follow_up_questions:
        st.markdown("### More information needed")
        render.follow_up_questions(state.follow_up_questions)
    else:
        st.error("The run reached neither a decision nor a follow-up question.")

    if state.errors:
        with st.expander(f"⚠️ {len(state.errors)} node error(s) the run degraded past"):
            for error in state.errors:
                st.markdown(f"- `{error}`")

    st.caption(f"Run `{state.run_id}` · traced under this id in Langfuse and `logs/`.")


def run_pipeline(submission: ClaimSubmission) -> None:
    """Stream one claim through the graph, drawing each agent's output as it lands."""
    try:
        deps = services.get_deps()
    except PipelineUnavailable as error:
        st.error(f"The pipeline is not available: {error}")
        return

    st.markdown("### Pipeline")
    strip = st.empty()
    completed: list[str] = []
    state: ClaimState | None = None

    with strip.container():
        draw_pipeline(services.blank_state(submission), completed=[], finished=False)

    try:
        for event in services.stream_claim(submission, deps=deps):
            completed.append(event.node)
            state = event.state
            with strip.container():
                draw_pipeline(state, completed=completed, finished=False)
    except Exception as error:  # noqa: BLE001 - a broken run is shown, not swallowed
        st.exception(error)
        return

    if state is None:
        st.error("The graph produced no nodes at all, which should not be possible.")
        return

    with strip.container():
        draw_pipeline(state, completed=completed, finished=True)

    st.session_state["last_run"] = state
    draw_outcome(state)


def submit_view() -> None:
    """The claim submission screen."""
    st.subheader("Submit a claim")
    draw_sample_picker()
    submission = draw_form()

    if submission is not None:
        st.session_state.pop("last_run", None)
        run_pipeline(submission)
        return

    previous: ClaimState | None = st.session_state.get("last_run")
    if previous is not None:
        st.markdown("### Pipeline")
        st.caption("The last run on this session.")
        draw_pipeline(
            previous,
            completed=[
                step.node for step in PIPELINE_STEPS if services.node_ran(step.node, previous)
            ],
            finished=True,
        )
        draw_outcome(previous)


# --------------------------------------------------------------------------------------
# Reviewer view
# --------------------------------------------------------------------------------------


def resolve_form(claim_id: str) -> None:
    """Draw the approve/deny controls for one pending claim and act on them."""
    history = services.get_history()
    with st.form(f"resolve-{claim_id}"):
        st.markdown("**Close this claim**")
        reviewer = st.text_input("Your name", key=f"reviewer-{claim_id}")
        note = st.text_area(
            "Why?",
            key=f"note-{claim_id}",
            height=90,
            help="Required. An escalation means the system could not decide safely, so the "
            "record of why a person decided otherwise is the most valuable thing in the file.",
        )
        buttons = st.columns([1, 1, 6])
        approve = buttons[0].form_submit_button("Approve", type="primary")
        deny = buttons[1].form_submit_button("Deny")

    if not (approve or deny):
        return
    if not note.strip():
        st.error("A note is required before a claim can be closed.")
        return

    outcome = DecisionOutcome.APPROVE if approve else DecisionOutcome.DENY
    try:
        resolved = history.resolve_review(
            claim_id, outcome=outcome, reviewer=reviewer.strip() or None, note=note.strip()
        )
    except ReviewNotFound:
        st.error(f"{claim_id} is no longer in the review queue.")
        return
    except ReviewAlreadyResolved as error:
        st.error(str(error))
        return

    st.session_state["review_flash"] = (
        f"{claim_id} closed as {outcome.value} for {render.money(resolved.final_payout_usd)}."
    )
    st.rerun()


def review_view() -> None:
    """The adjuster's screen: the escalated claims, and the controls that close them."""
    history = services.get_history()

    flash = st.session_state.pop("review_flash", None)
    if flash:
        st.success(flash)

    st.subheader("Human review queue")
    st.caption(
        "Claims the graph would not decide on its own: low confidence, a large payout, or a "
        "fraud score over the threshold."
    )

    everything = history.reviews()
    pending = [item for item in everything if not item.is_resolved]
    at_stake = sum(item.decision.payout_estimate_usd for item in pending)

    metrics = st.columns(4)
    metrics[0].metric("Pending", len(pending))
    metrics[1].metric("Resolved", len(everything) - len(pending))
    metrics[2].metric("Payout at stake", render.money(at_stake))
    with metrics[3]:
        st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
        if st.button("Refresh", use_container_width=True):
            st.rerun()

    which = st.radio(
        "Show", ["Pending", "Resolved", "All"], horizontal=True, label_visibility="collapsed"
    )
    if which == "Pending":
        items = pending
    elif which == "Resolved":
        items = [item for item in everything if item.is_resolved]
    else:
        items = everything

    if not items:
        st.info(
            "Nothing here yet. Submit a claim that escalates — a large payout, a fraudy "
            "history, or a thin description — and it will appear."
        )
        return

    for item in items:
        with st.expander(render.review_headline(item), expanded=len(items) == 1):
            st.caption(f"Queued {render.when(item.queued_at)}")
            render.decision(item.decision)
            st.divider()
            if item.is_resolved:
                render.review_resolution(item)
            else:
                resolve_form(item.claim_id)


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------


def main() -> None:
    """Draw the whole page."""
    draw_sidebar()

    pending = len(services.get_history().reviews(status=ReviewStatus.PENDING))
    submit_tab, review_tab = st.tabs(["Submit a claim", f"Review queue ({pending})"])
    with submit_tab:
        submit_view()
    with review_tab:
        review_view()


main()
