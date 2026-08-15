"""Damage assessment agent — a vision pass over the claim photographs.

Outputs damage categories, a severity band, and an estimated repair range priced from
`data/repair_costs.json`. The division of labour is the same one the policy agent uses,
pointed at a different kind of evidence:

* **Claude looks.** It says which of the table's damage types it can see, how bad each one
  is, and where the photographs disagree with the claimant's account. It is never asked
  for a dollar figure — a number it invented would be untraceable, and pricing is
  arithmetic, not perception.
* **Python prices.** Every line comes from `repair_costs.py`, so an estimate can be walked
  back to a row of a table a human wrote. A damage type the model invents resolves to
  nothing, is dropped, and costs the report confidence.

Evidence degrades in three steps, and the report says which one it is standing on:

1. **Photographs.** Image files that were read and sent to the model.
2. **Captions.** `photo_descriptions` stands in for a photograph whose file is missing —
   that is how the eval set carries damage evidence without shipping binaries, and it is
   what makes a Kaggle-less checkout runnable. A caption is evidence about the vehicle;
   it is not the claimant's own narrative.
3. **Nothing.** No readable image and no caption. Then the severity is `UNVERIFIED` and
   the report asks for a human outright, because the only remaining source for "how bad is
   it" is the claimant, and a claimant is not an assessor. This is the CP-EVAL-029 case:
   the loss is real and probably covered, but nobody has looked at the car.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import Field, ValidationError

from agents.llm import MessagesClient, call_tool, default_client
from config import ROOT_DIR, get_settings
from repair_costs import (
    BASELINE_PRICING,
    DamageType,
    PricingContext,
    RepairCostTable,
    approaches_total_loss,
    combine,
    load_repair_costs,
    render_catalogue,
    roll_up_severity,
    total_loss_by_cost,
)
from schemas import (
    SEVERITY_ORDER,
    AssessmentBasis,
    Claim,
    CostRange,
    DamageItem,
    DamageReport,
    Severity,
    StrictModel,
    severity_rank,
)

logger = logging.getLogger("claimpilot.damage")

TOOL_NAME = "record_damage_assessment"

# How many images go to the model. Claims arrive with a handful of photographs of the same
# corner of the same car; past half a dozen the marginal picture adds cost, not evidence.
MAX_PHOTOS_SENT = 6

# The API rejects an image whose base64 payload exceeds 5 MB. 3.5 MB of file is about
# 4.7 MB encoded, which leaves room for the rest of the turn.
MAX_IMAGE_BYTES = 3_500_000

# What the vision API accepts, keyed by the bytes every such file starts with.
MAGIC_NUMBERS: tuple[tuple[bytes, str], ...] = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)

# Phone cameras produce these by default and the vision API does not accept them, so the
# failure is worth naming precisely rather than reporting as "unreadable file".
HEIF_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"})

# Confidence ceilings. The floor that sends a claim to a human lives in `config.py`; these
# are the two states the damage agent will not let a report claim to be more sure than.
UNVERIFIED_CONFIDENCE = 0.3
NO_ITEMS_CONFIDENCE = 0.5

# What each avoidable gap costs the report's confidence.
PENALTY_PER_UNKNOWN_TYPE = 0.1
PENALTY_PER_LOST_PHOTO = 0.1


# --------------------------------------------------------------------------------------
# Photographs
# --------------------------------------------------------------------------------------


class PhotoEvidence(StrictModel):
    """One submitted photograph and whatever we managed to get out of it."""

    index: int = Field(ge=1, description="1-based, as the model is asked to refer to it.")
    path: str
    caption: str | None = None
    media_type: str | None = None
    data_b64: str | None = Field(default=None, repr=False)
    problem: str | None = Field(
        default=None, description="Why the image file itself could not be sent."
    )

    @property
    def has_image(self) -> bool:
        """Whether an image was successfully loaded and will be sent to the model."""
        return self.data_b64 is not None

    @property
    def has_evidence(self) -> bool:
        """Whether this photograph tells us anything at all, as an image or as a caption."""
        return self.has_image or bool(self.caption)


def detect_media_type(data: bytes) -> str | None:
    """Identify an image from its leading bytes.

    The file name is not consulted on purpose: a claimant's `photo.jpg` is a HEIC often
    enough that trusting the extension means sending the API something it will reject.

    Args:
        data: The first bytes of the file (the whole file is fine).

    Returns:
        An Anthropic-supported media type, or None when the bytes are not one.
    """
    for magic, media_type in MAGIC_NUMBERS:
        if data.startswith(magic):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _describe_unsupported(data: bytes) -> str:
    """Say what an unsupported file appears to be, for the report's unreadable list."""
    if data[4:8] == b"ftyp" and data[8:12] in HEIF_BRANDS:
        return "the file is HEIC/HEIF, which the vision API cannot read — a JPEG is needed"
    return "the file is not a JPEG, PNG, GIF, or WebP image"


def load_photo(path: str, index: int, caption: str | None, *, send_image: bool) -> PhotoEvidence:
    """Read one photograph, recording rather than raising whatever went wrong.

    Args:
        path: The submitted path, absolute or relative to the repo root.
        index: 1-based position in the submission.
        caption: The caption supplied for this photograph, if any.
        send_image: False for photographs past the per-claim ceiling, which keep their
            caption but are not encoded.

    Returns:
        The evidence this photograph provides, with `problem` set when the image itself
        could not be used.
    """
    evidence = PhotoEvidence(index=index, path=path, caption=caption or None)

    if not send_image:
        evidence.problem = f"only the first {MAX_PHOTOS_SENT} photographs were analysed"
        return evidence

    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = ROOT_DIR / resolved

    try:
        raw = resolved.read_bytes()
    except OSError as error:
        evidence.problem = f"the file could not be opened ({error.strerror or error})"
        return evidence

    if not raw:
        evidence.problem = "the file is empty"
        return evidence
    if len(raw) > MAX_IMAGE_BYTES:
        evidence.problem = f"the file is {len(raw) / 1_000_000:.1f} MB, over the API's image limit"
        return evidence

    media_type = detect_media_type(raw)
    if media_type is None:
        evidence.problem = _describe_unsupported(raw)
        return evidence

    evidence.media_type = media_type
    evidence.data_b64 = base64.standard_b64encode(raw).decode("ascii")
    return evidence


def load_photos(claim: Claim) -> list[PhotoEvidence]:
    """Read every photograph on a claim.

    Args:
        claim: The parsed claim.

    Returns:
        One `PhotoEvidence` per submitted path, in submission order.
    """
    captions = claim.photo_descriptions
    return [
        load_photo(
            path,
            index + 1,
            captions[index] if index < len(captions) else None,
            send_image=index < MAX_PHOTOS_SENT,
        )
        for index, path in enumerate(claim.photo_paths)
    ]


# --------------------------------------------------------------------------------------
# The model's side of the boundary
# --------------------------------------------------------------------------------------


class _Observation(StrictModel):
    """One thing the vision pass says it can see."""

    damage_type_id: str
    severity: Severity
    photo_indexes: list[int] = Field(default_factory=list)
    evidence: str = ""
    confidence: float = Field(default=0.6, ge=0, le=1)


class _Assessment(StrictModel):
    """What the model is asked to decide. No dollar figures anywhere.

    `overall_severity` and `confidence` have no defaults for the same reason the policy
    agent's fields have none: an omission must fail validation and be asked about again,
    not become a silent answer.
    """

    observations: list[_Observation] = Field(default_factory=list)
    observed_damage_areas: list[str] = Field(default_factory=list)
    overall_severity: Severity
    total_loss_indicators: list[str] = Field(default_factory=list)
    inconsistencies_with_description: list[str] = Field(default_factory=list)
    unusable_photo_indexes: list[int] = Field(default_factory=list)
    summary: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


BAND_VALUES = [band.value for band in SEVERITY_ORDER]


def build_tool(table: RepairCostTable) -> dict[str, Any]:
    """Build the assessment tool, with the cost table's ids as the only legal categories.

    Args:
        table: The loaded repair cost table.

    Returns:
        The tool definition.
    """
    return {
        "name": TOOL_NAME,
        "description": (
            "Record what the photographs of a damaged vehicle show. Categorise every "
            "damaged item using the damage type ids you were given, and never state a "
            "cost — the estimate is priced from a rate table after you answer."
        ),
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "observations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "damage_type_id": {
                                "type": "string",
                                "enum": [entry.id for entry in table.catalogue],
                                "description": (
                                    "The damage type from the catalogue that this damaged "
                                    "item belongs to. Choose the closest one; if nothing "
                                    "fits, leave the item out and mention it in summary."
                                ),
                            },
                            "severity": {
                                "type": "string",
                                "enum": BAND_VALUES,
                                "description": (
                                    "How bad THIS item is. 'minor': cosmetic, the part "
                                    "still does its job. 'moderate': the part is damaged "
                                    "enough to need replacing but nothing behind it is. "
                                    "'severe': structural or mechanical involvement, or "
                                    "damage running into the parts behind. 'total-loss': "
                                    "this item alone would normally finish the vehicle — "
                                    "airbags deployed on an older car, water above the "
                                    "floor pan, a kinked rail with the cabin distorted."
                                ),
                            },
                            "photo_indexes": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Which photographs show this, 1-based.",
                            },
                            "evidence": {
                                "type": "string",
                                "description": (
                                    "What in the photograph makes you say this, in one "
                                    "sentence. An adjuster should be able to look at the "
                                    "same picture and see what you saw."
                                ),
                            },
                            "confidence": {
                                "type": "number",
                                "description": (
                                    "How sure you are of this line: 0.9+ when the damage "
                                    "is unmistakable — fully in frame, or named plainly by "
                                    "a caption written from the photograph; around 0.7 "
                                    "when you can see it but not how far it runs; below "
                                    "0.5 when you are inferring it from an angle, a "
                                    "shadow, or the mechanism rather than observing it."
                                ),
                            },
                        },
                        "required": ["damage_type_id", "severity", "evidence", "confidence"],
                    },
                    "description": (
                        "One entry per damaged item. Include the work a photograph implies "
                        "but does not show directly — a bumper cover replacement after a "
                        "real impact usually takes the reinforcement bar with it, and "
                        "windshield or bumper work on a camera-equipped car forces a "
                        "recalibration. Do not include undamaged parts."
                    ),
                },
                "observed_damage_areas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "The areas of the vehicle showing damage, e.g. 'front', 'side'.",
                },
                "overall_severity": {
                    "type": "string",
                    "enum": BAND_VALUES,
                    "description": (
                        "The severity of the loss as a whole, which is normally the worst "
                        "single item."
                    ),
                },
                "total_loss_indicators": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Things visible in the photographs that point at a total loss "
                        "regardless of the repair estimate: deployed airbags, a water line "
                        "above the floor pan, cabin intrusion, a kinked frame rail."
                    ),
                },
                "inconsistencies_with_description": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Only the places where the photographs and the claimant's account "
                        "CONTRADICT each other: damage described but absent, a mechanism "
                        "the marks do not support, rust or dirt in a break said to be "
                        "days old, damage of clearly different ages. State the conflict; "
                        "do not accuse anyone.\n"
                        "LEAVE THIS LIST EMPTY unless the account and the pictures "
                        "genuinely disagree. An empty list is the normal, correct answer "
                        "on an honest claim, and it is what most claims should get.\n"
                        "Never put any of these here, all of which are ordinary:\n"
                        "- A detail you checked and found CONSISTENT. This field is not a "
                        "record of what you verified. If your sentence would end 'which "
                        "matches', 'this is consistent', or 'no conflict there', the entry "
                        "does not belong in this list at all.\n"
                        "- The claimant describing LESS damage than you found. A "
                        "policyholder names what they noticed; finding a bent "
                        "reinforcement bar behind a bumper they called cracked is you "
                        "doing your job, not them misleading anyone. It is a conflict only "
                        "if the extra damage cannot have come from the event described.\n"
                        "- A claimant using loose, non-trade words for what is plainly the "
                        "same damage you can see.\n"
                        "- A photograph being missing, dark, or thinly captioned. Evidence "
                        "you did not get is recorded elsewhere and is not a conflict in "
                        "anyone's account.\n"
                        "Test each entry before you write it: would an adjuster reading "
                        "only that sentence have a question to put to the claimant? If "
                        "not, leave it out."
                    ),
                },
                "unusable_photo_indexes": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "Photographs you could not assess at all — too dark, too blurred, "
                        "or not showing a vehicle. 1-based."
                    ),
                },
                "summary": {
                    "type": "string",
                    "description": (
                        "Two to four sentences an adjuster could read instead of the "
                        "photographs: what is damaged, how badly, and what you are unsure of."
                    ),
                },
                "confidence": {
                    "type": "number",
                    "description": (
                        "How sure you are of the assessment as a whole. Judge the evidence "
                        "by how well it pins the damage, not by the form it arrived in: a "
                        "caption written by someone who had the photograph in front of "
                        "them is evidence of what it names. 0.9+ when the damage is "
                        "covered from angles, or described in terms, that leave nothing to "
                        "guess. Around 0.7 when the extent is open to argument. Below 0.5 "
                        "only when nobody has actually looked at the vehicle and you are "
                        "working from the claimant's narrative alone."
                    ),
                },
            },
            "required": [
                "observations",
                "overall_severity",
                "inconsistencies_with_description",
                "summary",
                "confidence",
            ],
        },
    }


SYSTEM_PROMPT = (
    "You are a vehicle damage appraiser for an auto insurance carrier. You are shown "
    "photographs of a damaged vehicle and the claimant's own account of what happened, and "
    "you record what the photographs support.\n\n"
    "Rules you work by:\n"
    "1. Report what you can see. The claimant's account tells you where to look; it does "
    "not tell you what is there. Where the pictures show less damage than the account "
    "claims, record the lesser damage and note the conflict.\n"
    "2. Categorise every item using the damage type ids you are given. They are the only "
    "categories the estimating system understands.\n"
    "3. Never state a cost, a labour time, or a parts price. You are not asked for one and "
    "the system does not use one.\n"
    "4. Include the work a competent estimator would add. Impact hard enough to replace a "
    "bumper cover usually bends the reinforcement bar behind it; glass, grille, mirror, or "
    "bumper work on a car with driver-assist cameras forces a recalibration. Add those "
    "lines when the photographs support the impact that implies them, and say in the "
    "evidence field that you are inferring rather than seeing them.\n"
    "5. Severity describes damage, not fault, cost, or sympathy.\n"
    "6. Note real inconsistencies neutrally, and note nothing else as one. Old rust in a "
    "fresh break, dirt patterns that do not match the weather described, damage of "
    "different ages, a mechanism the marks do not support — record those as observations, "
    "neutrally, without deciding whether anyone is lying; a separate agent weighs that. "
    "But the conflicts list is an exception list, not a checklist of everything you "
    "compared: an account that turns out to match the pictures produces an empty list, "
    "which is the ordinary outcome and a useful answer. Padding it with details that "
    "checked out, or with the gap between a driver's words and an appraiser's, spends the "
    "credibility of the entries that are real — the agent downstream cannot tell your "
    "genuine conflicts from your bookkeeping.\n"
    "7. Say when you cannot see. A photograph too dark or too blurred to read is one you "
    "list as unusable, not one you guess at. An honest low confidence is worth more than a "
    "confident invention: the claim goes to a human, which is the correct outcome.\n"
    "8. One repair, one line. Where the catalogue marks a row ALREADY INCLUDES, that row "
    "prices the panels named after it, and adding those panels as their own lines bills "
    "the same metal twice. A hail claim that dimpled the hood and the roof is one "
    "hail_damage_multi_panel line at the severity the whole car warrants — not that line "
    "plus hood_dent_pdr plus roof_panel_damage. Name the panels you saw in the evidence "
    "field instead; the estimate is the aggregate, the evidence is the detail.\n"
    "9. A caption is not a claimant's assertion. Where a caption stands in for a "
    "photograph you were not given, it was written by an appraiser who had the picture in "
    "front of them: what it describes, treat as observed. Lower your confidence for what "
    "the caption cannot cover — the angles nobody checked, the damage nobody photographed "
    "— not for the fact that you are reading a caption rather than looking at a picture."
)


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------


def _render_claim(claim: Claim) -> str:
    """The claim as the vision pass sees it.

    The vehicle's actual cash value is deliberately left out. It is the number the
    total-loss test turns on, and Python runs that test; showing it to an appraiser only
    invites the estimate to drift towards whatever the car happens to be worth. Age and
    mileage stay, because "would this finish an older car" is a judgement about the car.
    """
    lines = [
        f"Claim id: {claim.claim_id}",
        f"Vehicle: {claim.vehicle}",
    ]
    if claim.vehicle.odometer_miles is not None:
        lines.append(f"Odometer: {claim.vehicle.odometer_miles:,} miles")
    lines += [
        f"Date of loss: {claim.claim_date}",
        f"Peril recorded at intake: {claim.peril_claimed.value}",
        "",
        "The claimant's own account of the loss:",
        claim.description.strip(),
    ]
    if claim.extracted_facts:
        lines += ["", "Facts recorded at intake:", *(f"- {fact}" for fact in claim.extracted_facts)]
    return "\n".join(lines)


def build_content(
    claim: Claim,
    photos: list[PhotoEvidence],
    table: RepairCostTable,
    correction: str | None = None,
) -> list[dict[str, Any]]:
    """Assemble the multimodal user turn: instructions, then the photographs, then the ask.

    Each photograph is introduced by a text block naming its number before the image
    itself, so the model can refer to "photograph 2" and mean the same picture the report
    does.

    Args:
        claim: The parsed claim.
        photos: The loaded photographs.
        table: The repair cost table, whose ids become the catalogue.
        correction: A problem with the previous attempt, when retrying.

    Returns:
        The content blocks of the user turn.
    """
    header = [
        "THE CLAIM",
        _render_claim(claim),
        "",
        "DAMAGE TYPE CATALOGUE — the only categories you may use",
        render_catalogue(table),
        "",
    ]
    if any(photo.has_image for photo in photos):
        header.append(f"The photographs follow, {len(photos)} in all.")
    elif any(photo.caption for photo in photos):
        header.append(
            "No image file could be opened for this claim. What follows instead are "
            "captions of the photographs, written by someone who saw them. Assess from "
            "those, treating what they describe as observed."
        )
    else:
        header.append(
            "NO PHOTOGRAPH AND NO CAPTION was supplied with this claim. Assess what the "
            "claimant's account alone supports, keep your confidence low, and expect the "
            "claim to go to a human — nobody has looked at this vehicle."
        )
    blocks: list[dict[str, Any]] = [{"type": "text", "text": "\n".join(header)}]

    for photo in photos:
        if photo.has_image:
            blocks.append({"type": "text", "text": f"Photograph {photo.index} ({photo.path}):"})
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": photo.media_type,
                        "data": photo.data_b64,
                    },
                }
            )
        elif photo.caption:
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"Photograph {photo.index} ({photo.path}) was not available as an "
                        f"image — {photo.problem}. Its caption, written by someone who saw "
                        f"it, reads: {photo.caption}"
                    ),
                }
            )
        else:
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"Photograph {photo.index} ({photo.path}) could not be used — "
                        f"{photo.problem}. There is no caption for it."
                    ),
                }
            )

    closing = f"Record your assessment with the {TOOL_NAME} tool."
    if correction:
        closing += (
            f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: {correction}\nAnswer again, fixing that "
            "problem."
        )
    blocks.append({"type": "text", "text": closing})
    return blocks


# --------------------------------------------------------------------------------------
# Assembling the DamageReport
# --------------------------------------------------------------------------------------


def _price_observations(
    assessment: _Assessment, table: RepairCostTable, pricing: PricingContext
) -> tuple[list[DamageItem], list[str], list[DamageType]]:
    """Turn the model's observations into priced, validated lines.

    Args:
        assessment: The model's answer.
        table: The repair cost table.
        pricing: The pricing context.

    Returns:
        The priced items, the damage type ids that do not exist in the table, and the
        damage types behind the items (for the escalation checks).
    """
    items: list[DamageItem] = []
    unknown: list[str] = []
    types: list[DamageType] = []

    for observation in assessment.observations:
        damage_type = table.get(observation.damage_type_id)
        if damage_type is None:
            unknown.append(observation.damage_type_id)
            continue

        band = damage_type.band_for(observation.severity)
        note = observation.evidence.strip() or None
        if band is not observation.severity:
            clamped = (
                f"Recorded as {band.value}: the cost table prices "
                f"{damage_type.id} at "
                f"{'/'.join(entry.value for entry in damage_type.bands)} only."
            )
            note = f"{note} {clamped}" if note else clamped

        items.append(
            DamageItem(
                damage_type_id=damage_type.id,
                label=damage_type.label,
                area=damage_type.area,
                severity=band,
                repair_action=damage_type.repair_or_replace,
                estimated_cost=table.price_line(damage_type, band, pricing),
                confidence=observation.confidence,
                notes=note,
            )
        )
        types.append(damage_type)

    items, types = _merge_duplicate_lines(items, types)
    items, types = _drop_superseded(items, types)
    return items, unknown, types


def _merge_duplicate_lines(
    items: list[DamageItem], types: list[DamageType]
) -> tuple[list[DamageItem], list[DamageType]]:
    """Collapse repeated damage types onto one line each.

    The appraisal pass sometimes lists the same catalogue id twice — once per photograph
    that shows it, or once per panel when the row already covers the pair. CP-EVAL-019
    billed `door_dent_pdr` twice for one dented door and paid it twice. The catalogue row
    is the unit of pricing, so a second line for the same id is a duplicate rather than a
    second repair.

    The surviving line keeps the worst severity claimed for that id, and the lowest
    confidence, on the principle that a disagreement between two readings of the same
    damage is itself a reason to be less sure of it.

    Args:
        items: The priced lines, in the order the model gave them.
        types: The damage types behind them, positionally aligned with `items`.

    Returns:
        The lines and types with duplicates merged, in first-seen order.
    """
    first: dict[str, int] = {}
    kept_items: list[DamageItem] = []
    kept_types: list[DamageType] = []

    for item, damage_type in zip(items, types, strict=True):
        seen = first.get(item.damage_type_id)
        if seen is None:
            first[item.damage_type_id] = len(kept_items)
            kept_items.append(item)
            kept_types.append(damage_type)
            continue

        previous = kept_items[seen]
        worst = max(previous.severity, item.severity, key=severity_rank)
        note = (
            f"{previous.notes} The appraisal listed this line twice; it is priced once."
            if previous.notes
            else "The appraisal listed this line twice; it is priced once."
        )
        kept_items[seen] = previous.model_copy(
            update={
                "severity": worst,
                "estimated_cost": (
                    previous.estimated_cost
                    if worst is previous.severity
                    else item.estimated_cost
                ),
                "confidence": min(previous.confidence, item.confidence),
                "notes": note,
            }
        )

    return kept_items, kept_types


def _drop_superseded(
    items: list[DamageItem], types: list[DamageType]
) -> tuple[list[DamageItem], list[DamageType]]:
    """Remove lines an aggregate line on the same estimate already pays for.

    Hail is the case that exposed this. Asked to price a hail claim, the appraisal pass
    returns `hail_damage_multi_panel` — a multi-panel dent repair, $900 to $9,500 — and
    then, having correctly noticed which panels were dimpled, adds `hood_dent_pdr` and
    `roof_panel_damage` on top. Every panel is then billed twice, and the roof line is a
    *replacement* priced for rollover crush, so a $1,500 hail claim came out at $7,292 and
    escalated on the payout ceiling it had no business reaching.

    Prompting alone will not hold this: the model is not wrong about what it sees, only
    about how the catalogue bills it. So the catalogue says what each aggregate row already
    includes, and this drops the duplicates before they reach the estimate.

    Args:
        items: The priced lines, in the order the model gave them.
        types: The damage types behind them, positionally aligned with `items`.

    Returns:
        The lines and types with the superseded ones removed. The superseding line keeps a
        note naming what it absorbed, so the estimate still shows the panels were seen.
    """
    present = {damage_type.id for damage_type in types}
    absorbed: dict[str, list[str]] = {}
    for damage_type in types:
        for subsumed in damage_type.supersedes:
            if subsumed in present:
                absorbed.setdefault(subsumed, []).append(damage_type.id)

    if not absorbed:
        return items, types

    kept_items: list[DamageItem] = []
    kept_types: list[DamageType] = []
    for item, damage_type in zip(items, types, strict=True):
        if item.damage_type_id in absorbed:
            continue
        swallowed = [
            subsumed for subsumed, by in absorbed.items() if damage_type.id in by
        ]
        if swallowed:
            absorbed_note = (
                "This line already covers "
                + ", ".join(sorted(swallowed))
                + ", which the appraisal listed separately; billing them again would "
                "double-count the same panels."
            )
            item = item.model_copy(
                update={"notes": f"{item.notes} {absorbed_note}" if item.notes else absorbed_note}
            )
        kept_items.append(item)
        kept_types.append(damage_type)

    return kept_items, kept_types


def _weighted_confidence(items: list[DamageItem], reported: float) -> float:
    """How sure the estimate is, weighted by what each line is worth.

    The appraisal pass is asked for a single overall confidence alongside a confidence per
    line, and the overall number turns out not to be anchored to anything: across the eval
    set it sat between 0.45 and 0.65 on every claim, and on some it came in below every
    per-line number it was supposedly summarising. Used raw it put the whole book under the
    0.75 automation floor, so every claim escalated and the floor stopped discriminating
    between a clean rear-end bump and a genuinely murky file.

    The per-line numbers are better evidence, because each one is a judgement about a
    specific thing the appraiser either saw or did not. Weighting them by each line's share
    of the estimate makes the confidence answer the question the decision actually turns
    on: how sure are we about the money? Being unsure about a $300 taillight on a $1,600
    claim should cost a fifth of the confidence, not all of it.

    Args:
        items: The priced damage lines.
        reported: The overall confidence the model gave, used when there is nothing to
            weight — no lines priced means there is no estimate to be confident about.

    Returns:
        The cost-weighted mean line confidence, or `reported` when there are no lines.
    """
    if not items:
        return reported
    weights = [
        (item.estimated_cost.low_usd + item.estimated_cost.high_usd) / 2 for item in items
    ]
    total = sum(weights)
    if total <= 0:  # every line priced at zero; fall back to an unweighted mean
        return sum(item.confidence for item in items) / len(items)
    pairs = zip(weights, items, strict=True)
    return sum(weight * item.confidence for weight, item in pairs) / total


def _account_for_photos(
    photos: list[PhotoEvidence], unusable_indexes: list[int]
) -> tuple[int, list[str], AssessmentBasis, int]:
    """Work out what the photographs actually contributed.

    Args:
        photos: The loaded photographs.
        unusable_indexes: 1-based indexes the model said it could not assess.

    Returns:
        The number of photographs analysed, the paths of those that were not, the
        resulting assessment basis, and how many photographs yielded evidence of any kind
        (an analysed image or a caption).
    """
    unusable = set(unusable_indexes)
    analysed = [photo for photo in photos if photo.has_image and photo.index not in unusable]
    analysed_indexes = {photo.index for photo in analysed}
    unreadable = [photo.path for photo in photos if photo.index not in analysed_indexes]
    evidence = sum(
        1 for photo in photos if photo.index in analysed_indexes or photo.caption
    )

    if analysed and not unreadable:
        basis = AssessmentBasis.PHOTOS
    elif analysed:
        basis = AssessmentBasis.PHOTOS_PARTIAL
    else:
        basis = AssessmentBasis.DESCRIPTION_ONLY

    return len(analysed), unreadable, basis, evidence


def _assemble(
    claim: Claim,
    assessment: _Assessment,
    photos: list[PhotoEvidence],
    table: RepairCostTable,
    pricing: PricingContext,
    threshold_pct: float,
) -> DamageReport:
    """Build the validated `DamageReport` from one assessment.

    Raises:
        ValueError: If the assessment cannot be made into a valid report — the caller turns
            this into a correction and asks the model again.
    """
    items, unknown, types = _price_observations(assessment, table, pricing)
    if unknown and not items:
        raise ValueError(
            f"none of the damage type ids you used exist in the catalogue: {sorted(set(unknown))}"
        )

    analysed, unreadable, basis, evidence_count = _account_for_photos(
        photos, assessment.unusable_photo_indexes
    )
    estimate = combine([item.estimated_cost for item in items])
    acv = claim.vehicle.acv_usd

    # Severity: the worst priced line, or the model's overall reading where that is worse —
    # a claimant's car can be a wreck in ways the estimate lines do not each capture.
    rolled_up = roll_up_severity([item.severity for item in items])
    overall = assessment.overall_severity
    if overall is Severity.UNVERIFIED:
        overall = rolled_up or Severity.MINOR
    severity = (
        max([overall, rolled_up], key=severity_rank) if rolled_up is not None else overall
    )

    total_loss = severity is Severity.TOTAL_LOSS or total_loss_by_cost(estimate, acv, threshold_pct)
    if total_loss:
        severity = Severity.TOTAL_LOSS

    escalations: list[str] = []
    notes: list[str] = [assessment.summary.strip()]

    if evidence_count == 0:
        # Nobody has looked at this vehicle. Whatever the model made of the narrative, the
        # severity is not established, and the estimate below it is provisional. A claim
        # that sent nothing and a claim whose photographs turned out to be unusable end in
        # the same place, but they are different conversations to have with the claimant,
        # so the report says which one happened.
        severity = Severity.UNVERIFIED
        gap = (
            "No photograph and no caption was supplied"
            if not photos
            else (
                f"None of the {len(photos)} photograph(s) supplied could be used, and no "
                "caption was supplied for them"
            )
        )
        escalations.append(
            f"{gap}, so the damage could not be verified; any estimate below is provisional "
            "and rests on the claimant's account alone."
        )
        notes.append(
            "Severity is recorded as unverified: this assessment had no usable image and no "
            "caption to work from."
        )

    if total_loss:
        escalations.append(
            "The vehicle looks like a total loss"
            + (
                f": the estimate starts at ${estimate.low_usd:,.0f} against an actual cash "
                f"value of ${acv:,.0f}, past the {threshold_pct:g}% threshold."
                if acv and total_loss_by_cost(estimate, acv, threshold_pct)
                else ", on the damage visible in the photographs."
            )
        )
    elif approaches_total_loss(estimate, acv, threshold_pct):
        escalations.append(
            f"The estimate (${estimate.low_usd:,.0f}-${estimate.high_usd:,.0f}) straddles the "
            f"{threshold_pct:g}% total-loss threshold on an actual cash value of ${acv:,.0f}; "
            "whether the vehicle is repairable depends on the teardown."
        )

    for damage_type in {entry.id: entry for entry in types if entry.can_total_the_vehicle}.values():
        escalations.append(
            f"{damage_type.label} — the cost table marks this as a finding an adjuster "
            "should review whatever the estimate comes to."
        )

    for indicator in assessment.total_loss_indicators:
        escalations.append(f"Total-loss indicator in the photographs: {indicator}")

    confidence = _weighted_confidence(items, assessment.confidence)
    if confidence != assessment.confidence and items:
        notes.append(
            f"Confidence is the cost-weighted mean of the individual line confidences; the "
            f"appraisal pass reported {assessment.confidence:.2f} overall."
        )
    if unknown:
        confidence -= PENALTY_PER_UNKNOWN_TYPE * len(set(unknown))
        notes.append(
            "Damage categories that do not exist in the cost table were dropped from the "
            f"estimate: {', '.join(sorted(set(unknown)))}."
        )
    lost_photos = sum(1 for photo in photos if not photo.has_evidence)
    if lost_photos:
        confidence -= PENALTY_PER_LOST_PHOTO * lost_photos
        notes.append(
            f"{lost_photos} submitted photograph(s) could not be read and had no caption: "
            + "; ".join(
                f"{photo.path} ({photo.problem})" for photo in photos if not photo.has_evidence
            )
            + "."
        )
    if not items:
        confidence = min(confidence, NO_ITEMS_CONFIDENCE)
        escalations.append(
            "No damage line could be priced from the evidence supplied, so there is no "
            "estimate to approve."
        )
    if severity is Severity.UNVERIFIED:
        confidence = min(confidence, UNVERIFIED_CONFIDENCE)

    confidence = max(0.0, min(1.0, confidence))
    floor = get_settings().min_confidence
    if confidence < floor and not escalations:
        escalations.append(
            f"The assessment's confidence ({confidence:.2f}) is below the {floor:.2f} floor "
            "for an automated decision."
        )

    return DamageReport(
        severity=severity,
        items=items,
        estimated_repair_cost=estimate,
        total_loss_likely=total_loss,
        observed_damage_areas=list(dict.fromkeys(assessment.observed_damage_areas)),
        inconsistencies_with_description=list(assessment.inconsistencies_with_description),
        assessment_basis=basis,
        photos_provided=len(photos),
        photos_analyzed=analysed,
        photos_unreadable=unreadable,
        requires_human_review=bool(escalations),
        escalation_reasons=escalations,
        confidence=confidence,
        notes=" ".join(note for note in notes if note) or None,
    )


def _unassessed(claim: Claim, photos: list[PhotoEvidence], reason: str) -> DamageReport:
    """An honest empty report for when the assessment could not be made.

    A failed vision call must not look like a finding of no damage. The report carries no
    estimate, an unverified severity, and zero confidence, and it asks for a human — which
    is the same outcome the graph reaches when there was no photograph at all, because in
    both cases nobody has assessed the vehicle.
    """
    return DamageReport(
        severity=Severity.UNVERIFIED,
        items=[],
        estimated_repair_cost=CostRange(low_usd=0, high_usd=0),
        assessment_basis=AssessmentBasis.DESCRIPTION_ONLY,
        photos_provided=len(photos),
        photos_analyzed=0,
        photos_unreadable=[photo.path for photo in photos],
        requires_human_review=True,
        escalation_reasons=[
            "The damage assessment did not complete, so the vehicle has not been assessed "
            f"at all: {reason}"
        ],
        confidence=0.0,
        notes=(
            f"No damage assessment was produced for {claim.claim_id}: {reason} "
            "No conclusion about the damage should be drawn from this record."
        ),
    )


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def assess_damage(
    claim: Claim,
    *,
    client: MessagesClient | None = None,
    model: str | None = None,
    table: RepairCostTable | None = None,
    pricing: PricingContext = BASELINE_PRICING,
    total_loss_threshold_pct: float | None = None,
    attempts: int = 2,
) -> DamageReport:
    """Assess the damage on a claim and price it from the repair cost table.

    Args:
        claim: The claim produced by intake.
        client: An Anthropic-shaped client. Defaults to one built from settings; tests
            inject a stub so the node runs offline.
        model: Model id for the vision call. Defaults to the configured vision model.
        table: The repair cost table. Defaults to the one in `data/`.
        pricing: Vehicle class, parts grade, and region to price on. Defaults to the
            table's own baseline.
        total_loss_threshold_pct: The threshold to test the estimate against, as a
            percentage of actual cash value. Defaults to the table's rule; the graph passes
            the governing policy form's figure, which differs by form.
        attempts: How many times to ask, counting the retry that carries a correction back
            to the model.

    Returns:
        A validated `DamageReport`. On failure it is an unverified report with zero
        confidence rather than an exception: a claim is never dropped because a model call
        misbehaved, it is handed to a human.
    """
    table = table if table is not None else load_repair_costs()
    threshold_pct = (
        total_loss_threshold_pct
        if total_loss_threshold_pct is not None
        else table.total_loss_rule.threshold_pct_of_acv
    )
    model = model or get_settings().vision_model
    photos = load_photos(claim)

    logger.info(
        json.dumps(
            {
                "event": "photo_intake",
                "agent": "damage_assessment",
                "claim_id": claim.claim_id,
                "provided": len(photos),
                "images_sent": sum(1 for photo in photos if photo.has_image),
                "captions": sum(1 for photo in photos if photo.caption),
                "problems": [photo.problem for photo in photos if photo.problem],
            }
        )
    )

    try:
        client = client if client is not None else default_client()
    except RuntimeError as error:
        return _unassessed(claim, photos, str(error))

    tool = build_tool(table)
    correction: str | None = None
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            raw = call_tool(
                client=client,
                model=model,
                system=SYSTEM_PROMPT,
                tool=tool,
                prompt=build_content(claim, photos, table, correction),
                agent="damage_assessment",
                max_tokens=2048,
                context={
                    "claim_id": claim.claim_id,
                    "images": sum(1 for photo in photos if photo.has_image),
                },
            )
            assessment = _Assessment.model_validate(raw)
            return _assemble(claim, assessment, photos, table, pricing, threshold_pct)
        except (ValueError, ValidationError) as error:
            last_error = error
            correction = str(error)
            logger.warning(
                "damage assessment attempt %s/%s failed for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )
        except Exception as error:  # noqa: BLE001 - transport failures degrade too
            last_error = error
            logger.warning(
                "damage assessment attempt %s/%s errored for %s: %s",
                attempt,
                attempts,
                claim.claim_id,
                error,
            )

    return _unassessed(claim, photos, f"it failed after {attempts} attempts ({last_error}).")
