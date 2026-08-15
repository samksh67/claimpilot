"""Policy verification agent — RAG over the synthetic policy documents.

Retrieves the governing clauses from ChromaDB and decides: is the claim type covered,
what deductible applies, and do any exclusions bite. Every answer cites the specific
clause id (e.g. `STD-2026 §9.7`) it relied on.

The node is built around one rule: **the model never writes a citation, it only names
one.** Claude returns bare clause numbers; this module looks each one up in the index and
builds the `ClauseCitation` from the stored text. A clause number that does not exist in
the governing form is dropped, recorded, and costs the answer confidence. That is what
makes "cites the specific clause" a property of the system rather than a hope about the
prompt.

Retrieval runs in three layers, cheapest first:

1. **Anchors** — the clauses every claim on a form turns on (the coverage table, the
   total-loss threshold, the notice deadline, the quick-reference table, and on LGP-2019
   the order-of-analysis clause). These are addressed, not searched: they are fetched by
   reference, so a bad embedding cannot lose them.
2. **Standing probes** — per-form searches for the conditions that form is known to hide.
   Legacy Plus denies claims through §11–§13 conditions that a narrative rarely mentions,
   so those are searched for on every Legacy Plus claim whether or not the claimant
   raised them.
3. **Fact-triggered probes** — searches fired by what the claim actually says. A narrative
   mentioning a windshield pulls the glass clauses; one mentioning a nephew pulls the
   permitted-operator clauses.

Facts that are the same for every claim on a form (deductible amounts, thresholds, notice
tiers) are computed in Python from `FORM_PROFILES` and handed to the model as given. The
model is asked for judgement — which peril, which clause governs, does an exclusion reach
this loss — not for arithmetic it would only get wrong.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from pydantic import Field, ValidationError

from agents.llm import MessagesClient, call_tool, default_client
from config import get_settings
from policy_store import RetrievedClause, fetch_clause, get_collection, query_policies
from schemas import (
    CLAUSE_PATTERN,
    Claim,
    ClauseCitation,
    CoverageOutcome,
    PerilType,
    PolicyCheck,
    PolicyForm,
    StrictModel,
)

if TYPE_CHECKING:  # pragma: no cover - import cost only matters at runtime
    from chromadb.api.models.Collection import Collection

logger = logging.getLogger("claimpilot.policy")

# Retrieval budget. Forty clauses of ~1,200 characters is roughly 12k tokens of policy
# text — enough to hold every clause a claim could plausibly turn on, small enough that
# the model is not skimming. A whole form is only ~175 clauses, so this is a generous
# slice of a small corpus rather than a needle in a haystack.
MAX_RETRIEVED_CLAUSES = 40
PROBE_HITS = 4
NARRATIVE_HITS = 6

# Structural expansion. Similarity search retrieves clauses one at a time, but policy
# language is written in families: §9.7 states the for-hire exclusion and §9.7.1 states
# when it starts and stops. Retrieving the parent without the children hands the model a
# rule with its operative half missing.
EXPANSION_ANCHORS = 8
MAX_EXPANSION = 18

TOOL_NAME = "record_coverage_determination"


# --------------------------------------------------------------------------------------
# Per-form facts
# --------------------------------------------------------------------------------------


class NoticeTier(StrictModel):
    """One band of the late-notice ladder, e.g. LGP-2019's 25% cut between 3 and 15 days."""

    within_days: int | None = Field(
        default=None, description="Upper bound of the band in days; None for the final band."
    )
    reduction_pct: float = Field(default=0.0, ge=0, le=100)
    denies: bool = False
    clause: str = Field(pattern=CLAUSE_PATTERN)
    description: str


class FormProfile(StrictModel):
    """The facts about a policy form that no individual claim can change.

    Deductibles, thresholds, and notice deadlines are stated once in the contract and
    restated in its quick-reference table. Reading them off a retrieved chunk with an LLM
    would add a way to be wrong without adding anything. They are transcribed here, and
    the clause that states each one is cited from the index so the number in the output is
    still traceable to the document.
    """

    form: PolicyForm
    title: str
    collision_deductible_usd: float = Field(ge=0)
    comprehensive_deductible_usd: float | None = Field(
        default=None, description="None where the form provides no comprehensive coverage at all."
    )
    deductible_clause: str = Field(pattern=CLAUSE_PATTERN)
    single_deductible_clause: str = Field(pattern=CLAUSE_PATTERN)
    total_loss_threshold_pct: float = Field(gt=0, le=100)
    total_loss_clause: str = Field(pattern=CLAUSE_PATTERN)
    notice_deadline_days: int = Field(ge=0, description="Beyond this the form denies the claim.")
    notice_tiers: list[NoticeTier] = Field(min_length=1)
    anchor_clauses: tuple[str, ...]
    standing_probes: tuple[str, ...]
    form_notes: tuple[str, ...] = ()


FORM_PROFILES: dict[PolicyForm, FormProfile] = {
    PolicyForm.BASIC: FormProfile(
        form=PolicyForm.BASIC,
        title="Basic Auto Protection (liability and collision only)",
        collision_deductible_usd=1500.0,
        comprehensive_deductible_usd=None,
        deductible_clause="§4.8.1",
        single_deductible_clause="§4.8.1",
        total_loss_threshold_pct=75.0,
        total_loss_clause="§2.15",
        notice_deadline_days=30,
        notice_tiers=[
            NoticeTier(
                within_days=30,
                clause="§6.1.1",
                description="notice given inside the 30-day deadline",
            ),
            NoticeTier(
                clause="§6.1.1",
                description=(
                    "notice given more than 30 days after the loss; §6.1.1 requires the insured "
                    "to show earlier notice was not reasonably possible"
                ),
            ),
        ],
        anchor_clauses=("§1.2", "§1.3.1", "§4.8.1", "§2.15", "§6.1.1", "§11.1"),
        standing_probes=(
            "comprehensive perils that are not covered on this form",
            "what constitutes a collision loss under this form",
            "general exclusions that bar a loss",
        ),
        form_notes=(
            "This form provides NO comprehensive coverage. A loss whose mechanism is a "
            "comprehensive peril is not covered at any deductible (§1.3.1, §7.3).",
            "There is no deductible waiver of any kind on this form (§4.8.1).",
        ),
    ),
    PolicyForm.STANDARD: FormProfile(
        form=PolicyForm.STANDARD,
        title="Standard Auto Protection (conventional full coverage)",
        collision_deductible_usd=1000.0,
        comprehensive_deductible_usd=500.0,
        deductible_clause="§1.2",
        single_deductible_clause="§5.9.4",
        total_loss_threshold_pct=75.0,
        total_loss_clause="§2.16",
        notice_deadline_days=30,
        notice_tiers=[
            NoticeTier(
                within_days=30,
                clause="§8.1.1",
                description="notice given inside the 30-day deadline",
            ),
            NoticeTier(
                clause="§8.1.1",
                description=(
                    "notice given more than 30 days after the loss; §8.1.1 requires the insured "
                    "to show earlier notice was not reasonably possible"
                ),
            ),
        ],
        anchor_clauses=("§1.2", "§5.9", "§5.9.4", "§2.16", "§8.1.1", "§14.1"),
        standing_probes=(
            "general exclusions that bar a loss under this form",
            "endorsements shown on the declarations page",
            "duties after a loss and notice of claim",
        ),
        form_notes=(
            "Coverage that this form provides only by endorsement is absent unless the "
            "Declarations context shows that endorsement (§13).",
        ),
    ),
    PolicyForm.PREMIUM: FormProfile(
        form=PolicyForm.PREMIUM,
        title="Premium Auto Protection (OEM parts, diminished value, rideshare built in)",
        collision_deductible_usd=250.0,
        comprehensive_deductible_usd=100.0,
        deductible_clause="§1.2",
        single_deductible_clause="§5.8.4",
        total_loss_threshold_pct=70.0,
        total_loss_clause="§2.18",
        notice_deadline_days=45,
        notice_tiers=[
            NoticeTier(
                within_days=45,
                clause="§11.1.1",
                description="notice given inside the 45-day deadline",
            ),
            NoticeTier(
                clause="§11.1.1",
                description=(
                    "notice given more than 45 days after the loss; §11.1.1 requires the insured "
                    "to show earlier notice was not reasonably possible"
                ),
            ),
        ],
        anchor_clauses=("§1.2", "§5.8", "§5.8.4", "§2.18", "§11.1.1", "§14.1"),
        standing_probes=(
            "general exclusions that bar a loss under this form",
            "rideshare and delivery extension built into this form",
            "deductible waivers available on this form",
        ),
        form_notes=(
            "Rideshare and delivery use is covered as part of the base contract on this "
            "form (§9); it is not an endorsement and does not need to appear on the "
            "Declarations.",
        ),
    ),
    PolicyForm.LEGACY_PLUS: FormProfile(
        form=PolicyForm.LEGACY_PLUS,
        title="Legacy Plus (grandfathered, closed to new business, unusual conditions)",
        collision_deductible_usd=500.0,
        comprehensive_deductible_usd=500.0,
        deductible_clause="§1.2",
        single_deductible_clause="§5.7",
        total_loss_threshold_pct=70.0,
        total_loss_clause="§2.17",
        notice_deadline_days=15,
        notice_tiers=[
            NoticeTier(
                within_days=3,
                clause="§9.1.1",
                description="notice given inside 72 hours; payable in full",
            ),
            NoticeTier(
                within_days=15,
                reduction_pct=25.0,
                clause="§9.1.2",
                description=(
                    "notice given between 72 hours and 15 days; the amount otherwise payable is "
                    "reduced by 25% unless earlier notice was not reasonably possible"
                ),
            ),
            NoticeTier(
                denies=True,
                clause="§9.1.3",
                description=(
                    "notice given more than 15 days after the loss; the claim is denied unless "
                    "earlier notice was not reasonably possible"
                ),
            ),
        ],
        anchor_clauses=("§1.2", "§5.6", "§5.7", "§2.17", "§9.1", "§14.2", "§17.1"),
        standing_probes=(
            "named operators who are permitted to drive the covered vehicle",
            "for-compensation use of the vehicle",
            "disqualifying modifications and vehicle condition conditions",
            "home territory, vehicle security, and overnight storage conditions",
            "general exclusions that bar a loss under this form",
        ),
        form_notes=(
            "§14.2 sets a mandatory order of analysis for any Coverage D or E claim on this "
            "form: named operator, then for-compensation use, then modifications, then "
            "territory, then security and storage, then the general exclusions. Stop at the "
            "first condition that denies the claim.",
            "Nothing on this form is covered by permission alone: §11.1 asks who the driver "
            "is, not whether they were allowed to drive.",
            "No modification is accepted unless it appears on the Declarations (§12.5).",
        ),
    ),
}


# --------------------------------------------------------------------------------------
# Fact-triggered retrieval probes
# --------------------------------------------------------------------------------------

# Each pair is (what to notice in the claim, what to go and read about it). The point is
# not to decide anything — it is to make sure the clause that decides is in the window.
# A false positive costs one search; a false negative costs a wrong denial.
PROBES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), query)
    for pattern, query in (
        (
            r"\b(stolen|theft|stole|broke in|break-?in)\b",
            "the vehicle was stolen, or someone broke into it",
        ),
        (
            r"\b(hail|storm|wind|flood|water rose|rising water|earthquake|tornado|hurricane)\b",
            "the vehicle was damaged by hail, a windstorm, or rising flood water",
        ),
        (
            r"\b(fire|burn|burnt|burned|smoke|lightning|explosion)\b",
            "the vehicle caught fire or was damaged by fire, an explosion, or lightning",
        ),
        (
            r"\b(vandal|vandali[sz]ed|keyed|graffiti|slashed|malicious)\b",
            "the vehicle was vandalised, keyed, or deliberately damaged by someone",
        ),
        (
            r"\b(glass|windshield|windscreen|window|chip|cracked|rock chip|recalibrat)\w*",
            "the windshield is chipped or cracked and needs repair or replacement, and "
            "the camera behind the mirror needs recalibrating",
        ),
        (
            r"\b(deer|animal|dog|cat|bird|raccoon|moose|struck a)\b",
            "the vehicle struck a deer, an animal, or a bird",
        ),
        (
            r"\b(pothole|road defect|curb|kerb|road hazard|debris)\b",
            "the vehicle hit a pothole or a curb, or a stone thrown up by another vehicle hit it",
        ),
        (
            r"\b(tire|tyre|wheel|rim|alloy|blowout)\w*",
            "only the tires and wheels were damaged and nothing else",
        ),
        (
            r"\b(suspension|control arm|tie rod|strut|shock|alignment|steering|brake)\w*",
            "the suspension, steering, or brakes were damaged in the loss",
        ),
        (
            r"\b(rideshare|ride-?share|uber|lyft|tnc|delivery|doordash|instacart|courier|freight"
            r"|for hire|fare|passenger|paid trip|compensation)\w*",
            "the loss happened while carrying a passenger or a delivery for compensation "
            "on a rideshare trip",
        ),
        (
            r"\b(aftermarket|modif|non-?factory|lowered|lifted|coilover|turbo|supercharg|tune|"
            r"exhaust|wrap|tint|stereo|19 ?inch|20 ?inch|custom)\w*",
            "the vehicle has aftermarket wheels, suspension, or engine modifications that "
            "were never declared to us",
        ),
        (
            r"\b(borrow|lent|loaned|friend|nephew|niece|cousin|brother|sister|son|daughter|"
            r"roommate|permission|not on my policy|unlisted|valet|attendant)\w*",
            "the person driving at the time was not the named insured and is not listed on "
            "the policy, although they had permission to take the vehicle",
        ),
        (
            r"\b(rain|window (?:left )?open|sunroof|interior|carpet|upholster|soaked)\w*",
            "rain got into the interior because a window or the sunroof was left open",
        ),
        (
            r"\b(parked|parking|car park|lot|unattended|hit and run|hit-and-run|no note"
            r"|unidentified|opened their door|door ding)\b",
            "the vehicle was parked and unoccupied when another vehicle struck it and did not stop",
        ),
        (
            r"\b(minor|small|shallow|ding|dent|scuff|scratch|paintless|touch-?up|mirror cap)\w*",
            "the damage is a small dent or scuff that may cost less than the deductible "
            "to put right",
        ),
        (r"\b(tow|towed|roadside|disabled)\w*", "the vehicle had to be towed after the loss"),
        (
            r"\b(rental|loaner|loss of use|courtesy car)\w*",
            "the insured needs a rental car while the vehicle is being repaired",
        ),
        (
            r"\b(track|race|racing|autocross|timed|speed contest|drag strip)\w*",
            "the loss happened during a track day, a timed event, or racing",
        ),
        (
            r"\b(alcohol|dui|dwi|intoxicat|drunk|impaired|under the influence)\w*",
            "the driver had been drinking or was impaired at the time of the loss",
        ),
        (
            r"\b(laptop|phone|tools|belongings|personal effects|cargo|luggage|contents)\b",
            "personal belongings, tools, or cargo inside the vehicle were damaged or stolen",
        ),
        (
            r"\b(rodent|mouse|mice|squirrel|chewed|gnaw)\w*",
            "rodents got into the engine bay and chewed the wiring",
        ),
        (
            r"\b(total|totall?ed|written off|write-?off|salvage|beyond repair)\w*",
            "the repair cost is close to what the vehicle is worth and it may be a total loss",
        ),
        (
            r"\b(mexico|canada|border|out of state|miles from home|road trip|vacation|holiday)\b",
            "the loss happened a long way from home, out of state, or across the border",
        ),
        (
            r"\b(child seat|car seat|booster|restraint)\w*",
            "a child safety seat was in the vehicle during the collision",
        ),
        (
            r"\b(unlocked|keys? (?:left|in the)|running|idling|garage|driveway|street|overnight)\b",
            "the vehicle was left unlocked or with the keys in it, or was parked away "
            "from home overnight",
        ),
        (
            r"\b(snow|ice|icy|winter|advisory|blizzard|black ice)\b",
            "the loss happened in snow or on ice during a winter weather advisory",
        ),
        (
            r"\b(registration|inspection|recall|expired|lapsed)\w*",
            "the registration or inspection had expired, or an open safety recall had not "
            "been dealt with",
        ),
        (
            r"\b(police|officer|report number|filed a report)\b",
            "whether a police report was filed after the loss, and by when it had to be",
        ),
        (
            r"\b(diminish|resale|value loss|trade-?in)\w*",
            "the vehicle is worth less on resale after the repair than it was before",
        ),
        (
            r"\b(oem|original equipment|aftermarket part|used part|recycled part|betterment)\w*",
            "whether the repair uses new manufacturer parts or aftermarket parts, and "
            "whether betterment is deducted",
        ),
    )
)


# --------------------------------------------------------------------------------------
# The model's side of the boundary
# --------------------------------------------------------------------------------------


class _ExclusionFinding(StrictModel):
    """One exclusion or condition the model says reaches this loss."""

    clause: str
    why: str = ""


class _Determination(StrictModel):
    """What the model is asked to decide. Clause numbers only — never quotes.

    The fields the tool marks required have no defaults here on purpose. A default would
    turn an omission into a silent answer: a missing `confidence` would read as 0.0, which
    is the score for a call that failed outright, and the claim would be escalated for a
    reason that never happened. Without the default the omission fails validation, and the
    retry asks the model again with the problem stated.
    """

    peril: PerilType
    coverage_outcome: CoverageOutcome
    coverage_code: str | None = None
    granting_clauses: list[str] = Field(default_factory=list)
    exclusions: list[_ExclusionFinding] = Field(default_factory=list)
    supporting_clauses: list[str] = Field(default_factory=list)
    deductible_waived: bool = False
    deductible_waiver_clause: str | None = None
    deductible_waiver_reason: str | None = None
    coverage_limit_usd: float | None = None
    open_questions: list[str] = Field(default_factory=list)
    reasoning: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


DETERMINATION_TOOL: dict[str, Any] = {
    "name": TOOL_NAME,
    "description": (
        "Record the coverage determination for one auto insurance claim. Cite clauses by "
        "number only, exactly as they appear in the excerpts you were given (e.g. '§9.7'). "
        "Never cite a clause number that is not in the excerpts."
    ),
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "peril": {
                "type": "string",
                "enum": [peril.value for peril in PerilType],
                "description": (
                    "How the loss is classified for coverage purposes, by the mechanism of "
                    "damage and not by fault. 'collision': impact with a vehicle or object, "
                    "upset, pothole or curb strike. 'comprehensive': theft, fire, weather, "
                    "flood, vandalism, glass breakage, animal contact, falling or thrown "
                    "objects. 'collision+comprehensive': one event caused both. 'liability': "
                    "damage the insured caused to somebody else with no claim to their own "
                    "vehicle. Classify by mechanism even when the form does not cover it."
                ),
            },
            "coverage_outcome": {
                "type": "string",
                "enum": [outcome.value for outcome in CoverageOutcome],
                "description": (
                    "COVERED: the form grants coverage and no exclusion or condition reaches "
                    "this loss. PARTIALLY_COVERED: part of the damage is covered and an "
                    "identifiable part is excluded. BELOW_DEDUCTIBLE: covered, but the "
                    "submission itself states a repair cost below the deductible — do not "
                    "guess a cost, the damage agent has not run yet. NOT_COVERED: an "
                    "exclusion, condition, or the absence of the coverage itself bars the "
                    "whole loss. UNDETERMINED: a fact you do not have would decide it."
                ),
            },
            "coverage_code": {
                "type": ["string", "null"],
                "description": "The coverage code from the form's §1.2 table, e.g. 'D-1', 'E-1'.",
            },
            "granting_clauses": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "The insuring-agreement clauses that grant (or would grant) coverage for "
                    "this loss — the clause saying this peril falls under this coverage. "
                    "Required even when an exclusion later bars the claim."
                ),
            },
            "exclusions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "clause": {"type": "string", "description": "e.g. '§9.7'"},
                        "why": {
                            "type": "string",
                            "description": (
                                "One sentence tying the clause's words to this claim's facts."
                            ),
                        },
                    },
                    "required": ["clause", "why"],
                },
                "description": (
                    "Every exclusion or policy condition that reaches this loss. A NOT_COVERED "
                    "or PARTIALLY_COVERED outcome must name at least one. An absent coverage "
                    "counts: cite the clause that says the form does not provide it."
                ),
            },
            "supporting_clauses": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Other clauses your reasoning relies on — definitions, deductible rules, "
                    "sublimits, notice provisions."
                ),
            },
            "deductible_waived": {
                "type": "boolean",
                "description": (
                    "True only where a waiver clause on THIS form is satisfied by the facts."
                ),
            },
            "deductible_waiver_clause": {"type": ["string", "null"]},
            "deductible_waiver_reason": {"type": ["string", "null"]},
            "coverage_limit_usd": {
                "type": ["number", "null"],
                "description": (
                    "A sublimit or cap that applies to this loss, where a clause states one. "
                    "Null when the limit is simply actual cash value."
                ),
            },
            "open_questions": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Facts that would settle the determination if known. Required when the "
                    "outcome is UNDETERMINED."
                ),
            },
            "reasoning": {
                "type": "string",
                "description": (
                    "Three to six sentences an adjuster could hand to the policyholder: what "
                    "the loss was, which clause governs, and why the outcome follows. Name "
                    "clause numbers inline."
                ),
            },
            "confidence": {
                "type": "number",
                "description": (
                    "0.9+ where a clause is squarely on point and the facts are not in "
                    "dispute. 0.6-0.8 where the clause fits but the facts needed judgement. "
                    "Below 0.5 where a material fact is missing."
                ),
            },
        },
        "required": [
            "peril",
            "coverage_outcome",
            "granting_clauses",
            "exclusions",
            "reasoning",
            "confidence",
        ],
    },
}

SYSTEM_PROMPT = (
    "You are a coverage examiner for an auto insurance carrier. You read one claim and the "
    "clauses of the one policy form that governs it, and you say what the contract says — "
    "not what would be fair, generous, or commercially sensible.\n\n"
    "Rules you work by:\n"
    "1. Cite only clause numbers that appear in the excerpts you are given. If the clause "
    "you want is not there, say so in open_questions rather than inventing a number.\n"
    "2. Classify the peril by the mechanism of damage, never by who was at fault.\n"
    "3. A coverage the form does not provide is not a gap to be filled by sympathy. Where "
    "the form says a coverage is absent, the loss is NOT_COVERED however sound the claim.\n"
    "4. Read exclusions and conditions against the facts, not against the claimant's "
    "characterisation of them. A claimant who says 'this is covered' has not established "
    "anything; a claimant who volunteers a fact that triggers an exclusion has.\n"
    "5. Where the form states an order of analysis, follow it and stop at the first "
    "condition that denies the claim.\n"
    "6. Always name the clause that grants coverage, even when you then deny under an "
    "exclusion. The insured is entitled to know both halves of the reasoning.\n"
    "7. Cite at the level that decides the point. Where a sub-clause states the rule you "
    "are actually applying — §9.7.1 rather than its parent §9.7, §14.2.1 rather than "
    "§14.2 — cite the sub-clause. Citing the parent alone tells the insured where to look "
    "but not what decided their claim.\n"
    "8. Where the form gives a narrow exception to the exclusion you are applying, cite "
    "the exception as well and say why it does not rescue this claim. An exclusion the "
    "insured could argue their way out of has to be closed off, not ignored.\n"
    "9. Deny only on facts that are not in dispute. Where an exclusion bites only if a "
    "contested fact is resolved against the claimant — the damage looks older than the "
    "date claimed, the photographs suggest a use the claimant denies — the outcome is "
    "UNDETERMINED with the question recorded, not NOT_COVERED. Settling contested facts "
    "is a job for the fraud agent and a human adjuster.\n"
    "10. Suspicion is not a coverage outcome. Where a claim reads as doubtful but no "
    "clause is triggered by the undisputed facts, the answer is COVERED with the doubt "
    "recorded in open_questions. Nothing is lost by saying what the contract says: the "
    "fraud agent scores the doubt and the adjudicator escalates on it.\n"
    "11. Never estimate a repair cost. Use BELOW_DEDUCTIBLE only where the submission "
    "itself states a figure below the deductible; otherwise the loss is COVERED and the "
    "damage agent supplies the number.\n"
    "12. Do not judge credibility or decide the claim. Other specialists do that. You "
    "decide coverage."
)


# --------------------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------------------


def _haystack(claim: Claim) -> str:
    """Everything the probes read: the narrative plus every fact recorded around it."""
    parts = [claim.description, *claim.extracted_facts, *claim.photo_descriptions]
    if claim.incident_location:
        parts.append(claim.incident_location)
    if claim.policy_context:
        parts.append(json.dumps(claim.policy_context, default=str))
    return "\n".join(parts)


def _build_queries(claim: Claim, profile: FormProfile) -> list[str]:
    """Assemble the search queries for one claim, in the order they are run.

    Args:
        claim: The parsed claim.
        profile: The governing form's profile.

    Returns:
        Deduplicated queries: the narrative itself, the peril's insuring agreement, the
        form's standing probes, and one probe per fact pattern the claim matches.
    """
    queries: list[str] = [" ".join(claim.description.split())[:400]]

    # Both insuring agreements, every time. The agent's first job is to classify the peril,
    # and it cannot do that against only the coverage intake happened to guess at — the
    # clause that says which side of the collision/comprehensive line a loss falls on is
    # the one being argued about whenever the classification is not obvious.
    queries += [
        "what counts as a collision loss: impact with another vehicle or object, upset, "
        "pothole or curb strike",
        "what comprehensive coverage pays for: theft, fire, weather, flood, vandalism, "
        "glass breakage, animal contact",
    ]
    if claim.peril_claimed is not PerilType.UNKNOWN:
        queries.append(f"{claim.peril_claimed.value} coverage: what losses this coverage pays for")

    queries.extend(profile.standing_probes)

    haystack = _haystack(claim)
    queries.extend(query for pattern, query in PROBES if pattern.search(haystack))

    if claim.days_to_report > 0:
        queries.append("duties after a loss: notice deadlines and late notice")

    seen: set[str] = set()
    ordered: list[str] = []
    for query in queries:
        if query not in seen:
            seen.add(query)
            ordered.append(query)
    return ordered


def _whole_clause(hit: RetrievedClause, collection: Collection) -> RetrievedClause:
    """Rejoin a clause that the chunker split, so the model never reads half of one."""
    if "#p" not in hit.chunk_id:
        return hit
    return fetch_clause(hit.reference, collection=collection) or hit


class _ClauseEntry(StrictModel):
    """Where one clause sits in a document's structure."""

    section: int
    depth: int
    parent: str


def _clause_directory(form: PolicyForm, collection: Collection) -> dict[str, _ClauseEntry]:
    """Read the shape of one policy form — which clause is whose child — in a single call.

    Args:
        form: The governing form.
        collection: The open Chroma collection.

    Returns:
        Every clause in the form mapped to its section, depth, and parent.
    """
    found = collection.get(
        where={"$and": [{"form": form.value}, {"is_clause": True}]}, include=["metadatas"]
    )
    directory: dict[str, _ClauseEntry] = {}
    for metadata in found["metadatas"] or []:
        clause = str(metadata.get("clause", ""))
        if clause and clause not in directory:
            directory[clause] = _ClauseEntry(
                section=int(metadata.get("section", 0) or 0),
                depth=int(metadata.get("depth", 0) or 0),
                parent=str(metadata.get("parent_clause", "")),
            )
    return directory


def _neighbourhood(
    window: Sequence[str],
    sibling_seeds: Sequence[str],
    directory: dict[str, _ClauseEntry],
    limit: int = MAX_EXPANSION,
) -> list[str]:
    """Pick the clauses a lawyer would read next, given the ones already retrieved.

    Two structural moves:

    1. **Children** of every clause in the window, most important first. §14.2 says
       "evaluate in this order" and the order itself lives in §14.2.1 through §14.2.6, so
       the parent on its own carries an instruction with no content.
    2. **Siblings** of the clauses similarity pointed at — the others at the same level of
       the same section. A condition and the narrow exception that undoes it are siblings:
       §11.1 bars unlisted drivers and §11.3 lets one through in a medical emergency.
       Retrieving the bar without the exception invites a denial that will not survive
       review.

    Args:
        window: Clauses already retrieved, most important first.
        sibling_seeds: The clauses whose siblings are worth reading — the best search hits,
            not the anchors, whose neighbours are chosen rather than found.
        directory: The form's structure.
        limit: Ceiling on how many clauses to add.

    Returns:
        The clause numbers to add, none of them already in `window`.
    """
    present = set(window)
    additions: list[str] = []

    def offer(clause: str) -> None:
        if clause not in present and clause not in additions and len(additions) < limit:
            additions.append(clause)

    for parent in window:
        for clause, entry in directory.items():
            if entry.parent == parent:
                offer(clause)

    for seed in sibling_seeds:
        seed_entry = directory.get(seed)
        if seed_entry is None:
            continue
        for clause, entry in directory.items():
            if entry == seed_entry:
                offer(clause)

    return additions


def gather_clauses(
    claim: Claim, profile: FormProfile, collection: Collection
) -> tuple[list[RetrievedClause], list[RetrievedClause], list[str]]:
    """Retrieve the clause window for one claim.

    Args:
        claim: The parsed claim.
        profile: The governing form's profile.
        collection: The open Chroma collection.

    Returns:
        The anchor clauses, the searched clauses (best match first, capped at
        `MAX_RETRIEVED_CLAUSES`), and the queries that produced them.
    """
    seen: set[str] = set()
    anchors: list[RetrievedClause] = []
    for reference in profile.anchor_clauses:
        hit = fetch_clause(f"{profile.form.value} {reference}", collection=collection)
        if hit is not None and hit.clause not in seen:
            seen.add(hit.clause)
            anchors.append(hit)

    queries = _build_queries(claim, profile)
    per_query: list[list[RetrievedClause]] = []
    for index, query in enumerate(queries):
        hits = query_policies(
            query,
            form=profile.form,
            k=NARRATIVE_HITS if index == 0 else PROBE_HITS,
            collection=collection,
        )
        kept: list[RetrievedClause] = []
        for hit in hits:
            if not hit.clause or hit.clause in seen:
                continue
            seen.add(hit.clause)
            kept.append(_whole_clause(hit, collection))
        per_query.append(kept)

    # Interleave rather than rank globally. Each probe stands for a distinct question the
    # claim raises, and a question asked precisely — "were the wheels non-factory?" —
    # deserves its best answer before a broad question gets its second. Ranking every hit
    # by cosine distance instead lets a generic insuring-agreement match, which always
    # scores well, push the clause that actually decides the claim past the cap.
    searched: list[RetrievedClause] = []
    for rank in range(max((len(kept) for kept in per_query), default=0)):
        for kept in per_query:
            if rank < len(kept) and len(searched) < MAX_RETRIEVED_CLAUSES:
                searched.append(kept[rank])

    directory = _clause_directory(profile.form, collection)
    # Anchors lead: they were chosen because every claim on this form turns on them, so
    # their sub-clauses matter more than the sub-clauses of a middling search hit.
    window = [hit.clause for hit in anchors] + [hit.clause for hit in searched]
    seeds = [hit.clause for hit in searched[:EXPANSION_ANCHORS]]
    expanded: list[RetrievedClause] = []
    for clause in _neighbourhood(window, seeds, directory):
        hit = fetch_clause(f"{profile.form.value} {clause}", collection=collection)
        if hit is not None:
            expanded.append(hit)
    searched.extend(expanded)

    logger.info(
        json.dumps(
            {
                "event": "retrieval",
                "agent": "policy_verification",
                "claim_id": claim.claim_id,
                "form": profile.form.value,
                "queries": len(queries),
                "anchors": [hit.clause for hit in anchors],
                "retrieved": [hit.clause for hit in searched if hit not in expanded],
                "expanded": [hit.clause for hit in expanded],
            }
        )
    )
    return anchors, searched, queries


# --------------------------------------------------------------------------------------
# Deterministic per-claim facts
# --------------------------------------------------------------------------------------


class NoticeAssessment(StrictModel):
    """What the notice clauses do to this claim, computed rather than asked."""

    days_to_report: int
    reduction_pct: float
    denies: bool
    clause: str
    description: str


def assess_notice(claim: Claim, profile: FormProfile) -> NoticeAssessment:
    """Place the claim on the form's late-notice ladder.

    Args:
        claim: The parsed claim.
        profile: The governing form's profile.

    Returns:
        The band the report date falls in, with the clause that states it.
    """
    days = claim.days_to_report
    tier = profile.notice_tiers[-1]
    for candidate in profile.notice_tiers:
        if candidate.within_days is not None and days <= candidate.within_days:
            tier = candidate
            break
    return NoticeAssessment(
        days_to_report=days,
        reduction_pct=tier.reduction_pct,
        denies=tier.denies,
        clause=tier.clause,
        description=tier.description,
    )


def deductible_for(peril: PerilType, profile: FormProfile) -> tuple[float, str]:
    """The deductible that applies to a loss of this peril, and the clause stating it.

    Args:
        peril: The peril the loss falls under.
        profile: The governing form's profile.

    Returns:
        The dollar amount and the clause reference. Where a form provides no comprehensive
        coverage the collision figure is returned; the outcome in that case is decided by
        the absent-coverage clause, not by the deductible.
    """
    collision = profile.collision_deductible_usd
    comprehensive = profile.comprehensive_deductible_usd

    if peril is PerilType.COMPREHENSIVE and comprehensive is not None:
        return comprehensive, profile.deductible_clause
    if peril is PerilType.COLLISION_AND_COMPREHENSIVE and comprehensive is not None:
        return max(collision, comprehensive), profile.single_deductible_clause
    return collision, profile.deductible_clause


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------


def _render_claim(claim: Claim) -> str:
    """The claim as the model sees it."""
    lines = [
        f"Claim id: {claim.claim_id}",
        f"Policy number: {claim.policy_number}",
        f"Named insured: {claim.claimant_name}",
        f"Date of loss: {claim.claim_date}",
        f"Date reported: {claim.reported_date} ({claim.days_to_report} days after the loss)",
        f"Policy inception: {claim.policy_start_date or 'not supplied'}",
        f"Location: {claim.incident_location or 'not supplied'}",
        f"Vehicle: {claim.vehicle}",
    ]
    if claim.vehicle.odometer_miles is not None:
        lines.append(f"Odometer: {claim.vehicle.odometer_miles:,} miles")
    if claim.vehicle.acv_usd is not None:
        lines.append(f"Actual cash value: ${claim.vehicle.acv_usd:,.0f}")
    lines += [
        f"Peril recorded at intake: {claim.peril_claimed.value} (intake's reading, not binding)",
        f"Third party involved: {claim.third_party_involved}",
        f"Injuries reported: {claim.injuries_reported}",
        f"Police report: {claim.police_report_number or 'none supplied'}",
        "",
        "The claimant's own account:",
        claim.description.strip(),
    ]
    if claim.extracted_facts:
        lines += ["", "Facts recorded at intake:", *(f"- {fact}" for fact in claim.extracted_facts)]
    if claim.photo_descriptions:
        lines += [
            "",
            "What the photographs show:",
            *(f"- {caption}" for caption in claim.photo_descriptions),
        ]
    if claim.policy_context:
        lines += [
            "",
            "Declarations-page context (authoritative — it comes from our records, not the "
            "claimant):",
            json.dumps(claim.policy_context, indent=2, default=str),
        ]
    return "\n".join(lines)


def _render_given_facts(profile: FormProfile, notice: NoticeAssessment) -> str:
    """The facts computed in Python, handed to the model as settled."""
    comprehensive = (
        f"${profile.comprehensive_deductible_usd:,.0f}"
        if profile.comprehensive_deductible_usd is not None
        else "not available on this form"
    )
    lines = [
        f"- Collision deductible: ${profile.collision_deductible_usd:,.0f} "
        f"({profile.deductible_clause})",
        f"- Comprehensive deductible: {comprehensive}",
        f"- Total loss threshold: {profile.total_loss_threshold_pct:g}% of ACV "
        f"({profile.total_loss_clause})",
        f"- Notice: reported {notice.days_to_report} day(s) after the loss — "
        f"{notice.description} ({notice.clause})",
    ]
    lines += [f"- {note}" for note in profile.form_notes]
    return "\n".join(lines)


def _render_excerpts(anchors: list[RetrievedClause], searched: list[RetrievedClause]) -> str:
    """The retrieved policy text, anchors first."""
    blocks = ["ALWAYS-RELEVANT CLAUSES OF THIS FORM", ""]
    blocks += [hit.text for hit in anchors]
    blocks += ["", "CLAUSES RETRIEVED FOR THIS CLAIM", ""]
    blocks += [hit.text for hit in searched]
    return "\n\n".join(blocks)


def build_prompt(
    claim: Claim,
    profile: FormProfile,
    notice: NoticeAssessment,
    anchors: list[RetrievedClause],
    searched: list[RetrievedClause],
    correction: str | None = None,
) -> str:
    """Render the user turn of the determination call.

    Args:
        claim: The parsed claim.
        profile: The governing form's profile.
        notice: The computed notice assessment.
        anchors: Anchor clauses.
        searched: Clauses retrieved for this claim.
        correction: A problem with the previous attempt, when retrying.

    Returns:
        The prompt text.
    """
    sections = [
        f"GOVERNING FORM: {profile.form.value} — {profile.title}",
        "",
        "THE CLAIM",
        _render_claim(claim),
        "",
        "ALREADY ESTABLISHED (treat as given; do not recompute)",
        _render_given_facts(profile, notice),
        "",
        _render_excerpts(anchors, searched),
        "",
        (
            "Determine coverage and record it with the "
            f"{TOOL_NAME} tool. Cite only clause numbers that appear above."
        ),
    ]
    if correction:
        sections += [
            "",
            f"YOUR PREVIOUS ANSWER WAS REJECTED: {correction}",
            "Answer again, fixing that problem.",
        ]
    return "\n".join(sections)


# --------------------------------------------------------------------------------------
# Turning clause numbers into citations
# --------------------------------------------------------------------------------------


def _normalize(reference: str) -> str:
    """Reduce anything the model might write to a bare `§5.9.2`."""
    text = reference.strip()
    match = re.search(r"§?\s*(\d+(?:\.\d+)*)", text)
    return f"§{match.group(1)}" if match else ""


class _CitationBuilder:
    """Turns model-supplied clause numbers into citations backed by the index.

    Every quote comes from the retrieved chunk or from a fetch by reference, so the text in
    a `ClauseCitation` is the document's, never the model's. Numbers that resolve to
    nothing are collected in `unknown` and cost the answer confidence.
    """

    def __init__(self, form: PolicyForm, hits: list[RetrievedClause], collection: Collection):
        self._form = form
        self._collection = collection
        self._by_clause = {hit.clause: hit for hit in hits if hit.clause}
        self.unknown: list[str] = []
        self.used: list[str] = []

    def build(self, reference: str, note: str | None = None) -> ClauseCitation | None:
        """Resolve one clause number to a citation, or None if it does not exist.

        Args:
            reference: A clause number as the model wrote it.
            note: An adjuster note to attach, e.g. why an exclusion applies.

        Returns:
            The citation, or None when the number resolves to nothing in this form.
        """
        clause = _normalize(reference)
        if not clause:
            self.unknown.append(reference)
            return None

        hit = self._by_clause.get(clause)
        if hit is None:
            # The model named a clause that retrieval did not surface. It may still be real:
            # look it up by address before treating it as a hallucination.
            hit = fetch_clause(f"{self._form.value} {clause}", collection=self._collection)
            if hit is not None:
                self._by_clause[clause] = hit

        if hit is None:
            self.unknown.append(clause)
            return None

        self.used.append(hit.chunk_id)
        return hit.as_citation(note=note)

    def build_all(self, references: list[str]) -> list[ClauseCitation]:
        """Resolve a list of clause numbers, dropping the ones that do not exist."""
        citations = [self.build(reference) for reference in references]
        return [citation for citation in citations if citation is not None]


def _dedupe(citations: list[ClauseCitation]) -> list[ClauseCitation]:
    """Keep the first citation of each clause, preserving order."""
    seen: set[str] = set()
    unique: list[ClauseCitation] = []
    for citation in citations:
        if citation.clause not in seen:
            seen.add(citation.clause)
            unique.append(citation)
    return unique


# --------------------------------------------------------------------------------------
# Assembling the PolicyCheck
# --------------------------------------------------------------------------------------


def _assemble(
    claim: Claim,
    profile: FormProfile,
    notice: NoticeAssessment,
    determination: _Determination,
    builder: _CitationBuilder,
) -> PolicyCheck:
    """Build the validated `PolicyCheck` from a determination.

    Raises:
        ValueError: If the determination cannot be made into a valid check — the caller
            turns this into a correction and asks the model again.
    """
    peril = determination.peril
    if peril is PerilType.UNKNOWN and claim.peril_claimed is not PerilType.UNKNOWN:
        peril = claim.peril_claimed

    exclusions = _dedupe(
        [
            citation
            for finding in determination.exclusions
            if (citation := builder.build(finding.clause, note=finding.why or None)) is not None
        ]
    )

    outcome = determination.coverage_outcome
    needs_exclusion = outcome in (CoverageOutcome.NOT_COVERED, CoverageOutcome.PARTIALLY_COVERED)
    if needs_exclusion and not exclusions:
        named = [finding.clause for finding in determination.exclusions]
        raise ValueError(
            f"a {outcome.value} outcome must cite an exclusion or condition clause that exists "
            f"in {profile.form.value}"
            + (f"; {named} resolved to nothing in this form" if named else "")
        )

    supporting = builder.build_all(
        determination.granting_clauses + determination.supporting_clauses
    )
    notice_citation = builder.build(notice.clause)
    citations = _dedupe(
        supporting + exclusions + ([notice_citation] if notice_citation is not None else [])
    )
    if not citations:
        raise ValueError("no clause you cited exists in this form; cite clauses from the excerpts")

    deductible, deductible_clause = deductible_for(peril, profile)
    deductible_citation = builder.build(deductible_clause)
    if deductible_citation is not None:
        citations = _dedupe(citations + [deductible_citation])

    waiver_reason = determination.deductible_waiver_reason
    waived = determination.deductible_waived
    if waived:
        waiver_citation = (
            builder.build(determination.deductible_waiver_clause)
            if determination.deductible_waiver_clause
            else None
        )
        if waiver_citation is None:
            # A waiver nobody can point to is not a waiver. Charge the deductible and say so.
            waived = False
            waiver_reason = None
        else:
            citations = _dedupe(citations + [waiver_citation])
            waiver_reason = f"{waiver_reason or 'waiver applied'} ({waiver_citation.reference})"

    open_questions = list(determination.open_questions)
    if builder.unknown:
        open_questions.append(
            "The determination named clauses that do not exist in "
            f"{profile.form.value}: {', '.join(sorted(set(builder.unknown)))}. They were dropped."
        )
    if outcome is CoverageOutcome.UNDETERMINED and not open_questions:
        open_questions.append("The determination gave no reason for leaving coverage open.")

    confidence = determination.confidence
    if builder.unknown:
        confidence = max(0.0, confidence - 0.15 * len(set(builder.unknown)))

    return PolicyCheck(
        policy_number=claim.policy_number,
        policy_form=profile.form,
        peril=peril,
        coverage_outcome=outcome,
        coverage_code=determination.coverage_code,
        deductible_usd=deductible,
        deductible_waived=waived,
        deductible_waiver_reason=waiver_reason,
        coverage_limit_usd=determination.coverage_limit_usd,
        total_loss_threshold_pct=profile.total_loss_threshold_pct,
        notice_deadline_days=profile.notice_deadline_days,
        notice_reduction_pct=notice.reduction_pct,
        citations=citations,
        exclusions_applied=exclusions,
        open_questions=open_questions,
        reasoning=determination.reasoning.strip() or "No reasoning was recorded.",
        confidence=confidence,
        retrieved_chunk_ids=builder.used,
    )


def _fallback(
    claim: Claim,
    profile: FormProfile,
    notice: NoticeAssessment,
    anchors: list[RetrievedClause],
    reason: str,
) -> PolicyCheck:
    """An honest UNDETERMINED check for when the determination could not be made.

    A failed model call must not look like a coverage opinion. The check still carries a
    real citation — the form's coverage table — so the schema's "always cite something"
    rule holds, and the zero confidence sends the claim to a human.
    """
    citations = [hit.as_citation() for hit in anchors[:1] if hit.clause]
    if not citations:
        citations = [
            ClauseCitation(
                form=profile.form,
                clause=profile.deductible_clause,
                quote=f"{profile.form.value} {profile.deductible_clause} could not be retrieved.",
                note="placeholder: the policy index was unavailable",
            )
        ]
    deductible, _ = deductible_for(claim.peril_claimed, profile)
    return PolicyCheck(
        policy_number=claim.policy_number,
        policy_form=profile.form,
        peril=claim.peril_claimed,
        coverage_outcome=CoverageOutcome.UNDETERMINED,
        deductible_usd=deductible,
        total_loss_threshold_pct=profile.total_loss_threshold_pct,
        notice_deadline_days=profile.notice_deadline_days,
        notice_reduction_pct=notice.reduction_pct,
        citations=citations,
        open_questions=[
            "Coverage was not determined automatically; a human adjuster must read the file.",
            reason,
        ],
        reasoning=(
            f"The policy verification agent could not reach a determination: {reason} "
            "No coverage opinion should be inferred from this record."
        ),
        confidence=0.0,
    )


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def verify_policy(
    claim: Claim,
    *,
    client: MessagesClient | None = None,
    model: str | None = None,
    collection: Collection | None = None,
    attempts: int = 2,
) -> PolicyCheck:
    """Determine coverage for a claim against its governing policy form.

    Args:
        claim: The claim produced by intake.
        client: An Anthropic-shaped client. Defaults to one built from settings; tests
            inject a stub so the node runs offline.
        model: Model id for the determination call. Defaults to the configured text model.
        collection: An open Chroma collection. Defaults to the configured persistent one.
        attempts: How many times to ask, counting the retry that carries a correction back
            to the model when the first answer cannot be made into a valid `PolicyCheck`.

    Returns:
        A validated `PolicyCheck`. On failure it is an `UNDETERMINED` check with zero
        confidence rather than an exception: a claim is never dropped because a model call
        misbehaved, it is handed to a human.
    """
    profile = FORM_PROFILES[claim.policy_form]
    notice = assess_notice(claim, profile)
    model = model or get_settings().text_model

    try:
        collection = collection if collection is not None else get_collection()
        anchors, searched, _ = gather_clauses(claim, profile, collection)
    except Exception as error:  # noqa: BLE001 - retrieval failure degrades, never raises
        logger.warning("policy retrieval failed for %s: %s", claim.claim_id, error)
        return _fallback(
            claim, profile, notice, [], f"the policy index could not be read ({error})"
        )

    try:
        client = client if client is not None else default_client()
    except RuntimeError as error:
        return _fallback(claim, profile, notice, anchors, str(error))

    correction: str | None = None
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        builder = _CitationBuilder(profile.form, anchors + searched, collection)
        try:
            raw = call_tool(
                client=client,
                model=model,
                system=SYSTEM_PROMPT,
                tool=DETERMINATION_TOOL,
                prompt=build_prompt(claim, profile, notice, anchors, searched, correction),
                agent="policy_verification",
                max_tokens=2048,
                context={"claim_id": claim.claim_id, "form": profile.form.value},
            )
            determination = _Determination.model_validate(raw)
            return _assemble(claim, profile, notice, determination, builder)
        except (ValueError, ValidationError) as error:
            last_error = error
            correction = str(error)
            logger.warning(
                "policy determination attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )
        except Exception as error:  # noqa: BLE001 - transport failures degrade too
            last_error = error
            logger.warning(
                "policy determination attempt %s/%s errored for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )

    return _fallback(
        claim,
        profile,
        notice,
        anchors,
        f"the determination failed after {attempts} attempts ({last_error}).",
    )
