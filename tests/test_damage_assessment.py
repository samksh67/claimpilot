"""Tests for the damage assessment agent.

The agent splits the same way the policy agent does, and so do these tests.

* **What Python decides** — which file is an image and which is a HEIC the API will
  reject, how many photographs go into the request, what each damage line costs, when an
  estimate has crossed the total-loss threshold, and what happens when there is no
  photograph at all. None of that needs a model, and all of it is where a silent wrong
  number would come from.
* **What the model decides** — which damage types are visible and how bad they are. Those
  tests inject `StubAnthropic` and assert on the *handling* of an answer rather than its
  quality: an invented damage type must be dropped, a severity the table does not price
  must be clamped to one it does, and a broken call must produce an unverified report
  rather than a finding of no damage.

The three sample photographs come from `tests/sample_images.py` and are generated, not
committed — real PNG files, drawn in code, so the encode-and-send path runs against actual
bytes. Whether the agent reads real photographs correctly is a question for
`evals/run_damage_check.py`, which calls the live vision model. This file runs offline.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest

from agents.damage_assessment import (
    MAX_IMAGE_BYTES,
    MAX_PHOTOS_SENT,
    TOOL_NAME,
    UNVERIFIED_CONFIDENCE,
    assess_damage,
    build_tool,
    detect_media_type,
    load_photos,
)
from repair_costs import load_repair_costs
from schemas import AssessmentBasis, Claim, EvalDataset, RepairAction, Severity
from tests.conftest import StubAnthropic
from tests.sample_images import SAMPLE_PHOTOS, sample_bytes, write_sample_photos

TABLE = load_repair_costs()


# --------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------


@pytest.fixture
def sample_photos(tmp_path: Path) -> list[Path]:
    """The three generated sample photographs, written to a temporary directory."""
    return write_sample_photos(tmp_path / "photos")


def claim_with_photos(dataset: EvalDataset, paths: list[Path], **overrides: Any) -> Claim:
    """CP-EVAL-001's claim, pointed at real image files instead of placeholder paths."""
    claim = dataset.by_id("CP-EVAL-001").to_claim()
    return claim.model_copy(
        update={
            "photo_paths": [str(path) for path in paths],
            "photo_descriptions": [sample.caption for sample in SAMPLE_PHOTOS][: len(paths)],
            **overrides,
        }
    )


def observation(
    damage_type_id: str, severity: str = "moderate", **overrides: Any
) -> dict[str, Any]:
    """One well-formed observation."""
    return {
        "damage_type_id": damage_type_id,
        "severity": severity,
        "photo_indexes": [1],
        "evidence": "The cover is cracked across its left half and displaced inward.",
        "confidence": 0.9,
        **overrides,
    }


def assessment(**overrides: Any) -> dict[str, Any]:
    """A well-formed tool input, overridable field by field."""
    base: dict[str, Any] = {
        "observations": [
            observation("rear_bumper_cover_replace"),
            observation("bumper_reinforcement_bar", photo_indexes=[2]),
        ],
        "observed_damage_areas": ["rear"],
        "overall_severity": "moderate",
        "total_loss_indicators": [],
        "inconsistencies_with_description": [],
        "unusable_photo_indexes": [],
        "summary": "Rear bumper cover cracked and displaced with the bar bent behind it.",
        "confidence": 0.88,
    }
    return {**base, **overrides}


def stub(tool_input: dict[str, Any] | None, **kwargs: Any) -> StubAnthropic:
    """A stub client answering under this agent's tool name."""
    return StubAnthropic(tool_input, tool_name=kwargs.pop("tool_name", TOOL_NAME), **kwargs)


def image_blocks(client: StubAnthropic) -> list[dict[str, Any]]:
    """The image blocks of the most recent request."""
    content = client.calls[-1]["messages"][0]["content"]
    return [block for block in content if block["type"] == "image"]


def text_of(client: StubAnthropic) -> str:
    """All the text blocks of the most recent request, joined."""
    content = client.calls[-1]["messages"][0]["content"]
    return "\n".join(block["text"] for block in content if block["type"] == "text")


# --------------------------------------------------------------------------------------
# The three sample photographs
# --------------------------------------------------------------------------------------


def test_three_sample_photographs_reach_the_model_as_images(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """The headline path: three real image files in, three image blocks out.

    Every part of the plumbing is asserted rather than assumed — the count, the media type
    read from the file's own bytes, and the base64 payload decoding back to the exact file
    on disk. An encoding bug here would show up as a vision model politely assessing
    nothing.
    """
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(assessment())

    report = assess_damage(claim, client=client, table=TABLE)

    blocks = image_blocks(client)
    assert len(blocks) == 3
    for block, path in zip(blocks, sample_photos, strict=True):
        assert block["source"]["media_type"] == "image/png"
        assert base64.standard_b64decode(block["source"]["data"]) == path.read_bytes()

    assert report.photos_provided == 3
    assert report.photos_analyzed == 3
    assert report.photos_unreadable == []
    assert report.assessment_basis is AssessmentBasis.PHOTOS
    assert report.severity is Severity.MODERATE
    assert report.requires_human_review is False


def test_each_photograph_is_numbered_for_the_model(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """The model is asked to cite photo numbers, so the numbering has to be in the turn."""
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(assessment())

    assess_damage(claim, client=client, table=TABLE)

    prompt = text_of(client)
    for index in (1, 2, 3):
        assert f"Photograph {index}" in prompt
    assert "rear_bumper_cover_replace" in prompt, "the catalogue must be in the prompt"
    assert "$" not in prompt, "the model must never be shown a price"


def test_the_estimate_is_priced_from_the_table(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Two lines, both priced from `repair_costs.json` and summed."""
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(claim, client=stub(assessment()), table=TABLE)

    cover = TABLE.price_line(TABLE.by_id["rear_bumper_cover_replace"], Severity.MODERATE)
    bar = TABLE.price_line(TABLE.by_id["bumper_reinforcement_bar"], Severity.MODERATE)

    assert [item.damage_type_id for item in report.items] == [
        "rear_bumper_cover_replace",
        "bumper_reinforcement_bar",
    ]
    assert report.items[0].estimated_cost == cover
    assert report.items[0].repair_action is RepairAction.REPLACE
    assert report.estimated_repair_cost.low_usd == cover.low_usd + bar.low_usd
    assert report.estimated_repair_cost.high_usd == cover.high_usd + bar.high_usd


# --------------------------------------------------------------------------------------
# Reading files
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (b"\xff\xd8\xff\xe0\x00\x10JFIF", "image/jpeg"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"GIF89a\x01\x00", "image/gif"),
        (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"\x00\x00\x00\x20ftypheic\x00\x00\x00\x00", None),
        (b"%PDF-1.7\n", None),
        (b"", None),
    ],
)
def test_media_type_comes_from_the_bytes(data: bytes, expected: str | None) -> None:
    """A claimant's `photo.jpg` is a HEIC often enough that the extension cannot be trusted."""
    assert detect_media_type(data) == expected


def test_a_heic_photograph_is_named_as_the_problem_it_is(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    heic = tmp_path / "IMG_4021.jpg"  # the extension lies, as phones make it lie
    heic.write_bytes(b"\x00\x00\x00\x20ftypheic\x00\x00\x00\x00" + b"\x00" * 64)
    claim = claim_with_photos(dataset, [heic])

    photos = load_photos(claim)

    assert photos[0].data_b64 is None
    assert "HEIC" in (photos[0].problem or "")


def test_a_missing_file_falls_back_to_its_caption(dataset: EvalDataset) -> None:
    """A caption stands in for a photograph whose file is not on disk.

    This is the shape most of the eval set is still in, and the reason a checkout with no
    Kaggle download is runnable at all. A caption describes the photograph, so the claim
    stays assessable — it is the absence of *any* evidence, not the absence of a file, that
    makes a claim unverified.

    The path is constructed rather than taken from the dataset on purpose: ten eval claims
    now have real images wired in by `evals/wire_photos.py`, and which ten is not something
    this test should depend on.
    """
    caption = "Rear bumper cover cracked across the left half with the cover displaced inward."
    claim = claim_with_photos(
        dataset,
        [Path("data/photos/CP-EVAL-000/does_not_exist.jpg")],
        photo_descriptions=[caption],
    )
    client = stub(assessment())

    report = assess_damage(claim, client=client, table=TABLE)

    assert image_blocks(client) == []
    assert caption in text_of(client)
    assert report.assessment_basis is AssessmentBasis.DESCRIPTION_ONLY
    assert report.severity is Severity.MODERATE, "captions are evidence; this is not unverified"
    # Both scripted lines are held at 0.9, so the cost-weighted confidence is 0.9 whatever
    # the weights come to — a missing file costs nothing when its caption stands in.
    assert report.confidence == pytest.approx(0.9)
    assert report.requires_human_review is False


def test_an_unreadable_photograph_with_no_caption_costs_confidence(
    dataset: EvalDataset, sample_photos: list[Path], tmp_path: Path
) -> None:
    missing = tmp_path / "never_uploaded.jpg"
    claim = claim_with_photos(dataset, [sample_photos[0], missing]).model_copy(
        update={"photo_descriptions": []}
    )

    report = assess_damage(claim, client=stub(assessment()), table=TABLE)

    assert report.photos_provided == 2
    assert report.photos_analyzed == 1
    assert report.photos_unreadable == [str(missing)]
    assert report.assessment_basis is AssessmentBasis.PHOTOS_PARTIAL
    assert report.confidence < 0.88
    assert "could not be read" in (report.notes or "")


def test_an_oversized_file_is_recorded_rather_than_sent(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    """The API rejects images past its own ceiling; better to say so than to be refused."""
    huge = tmp_path / "raw_photo.png"
    huge.write_bytes(sample_bytes(SAMPLE_PHOTOS[0]) + b"\x00" * MAX_IMAGE_BYTES)
    claim = claim_with_photos(dataset, [huge])

    photos = load_photos(claim)

    assert photos[0].data_b64 is None
    assert "over the API's image limit" in (photos[0].problem or "")


def test_only_the_first_photographs_are_sent(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Past the ceiling a photograph keeps its caption but is not encoded."""
    many = (sample_photos * 3)[: MAX_PHOTOS_SENT + 2]
    claim = claim_with_photos(dataset, many).model_copy(update={"photo_descriptions": []})
    client = stub(assessment())

    report = assess_damage(claim, client=client, table=TABLE)

    assert len(image_blocks(client)) == MAX_PHOTOS_SENT
    assert report.photos_provided == len(many)
    assert report.photos_analyzed == MAX_PHOTOS_SENT
    assert report.assessment_basis is AssessmentBasis.PHOTOS_PARTIAL


# --------------------------------------------------------------------------------------
# Turning an assessment into a report
# --------------------------------------------------------------------------------------


def test_an_invented_damage_type_is_dropped_and_declared(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """The estimate may only contain lines the cost table can price."""
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[
                    observation("rear_bumper_cover_replace"),
                    observation("spoiler_replacement"),
                ]
            )
        ),
        table=TABLE,
    )

    assert [item.damage_type_id for item in report.items] == ["rear_bumper_cover_replace"]
    assert "spoiler_replacement" in (report.notes or "")
    assert report.confidence < 0.88


def test_a_severity_the_table_does_not_price_is_clamped(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """`rear_bumper_cover_replace` is a moderate line whatever the photograph suggests."""
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[observation("rear_bumper_cover_replace", severity="severe")],
                overall_severity="severe",
            )
        ),
        table=TABLE,
    )

    assert report.items[0].severity is Severity.MODERATE
    assert "cost table prices" in (report.items[0].notes or "")
    # The model still read the loss as severe overall, and that reading is not thrown away.
    assert report.severity is Severity.SEVERE


def test_an_assessment_with_no_priced_line_asks_for_a_human(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(
        claim,
        client=stub(assessment(observations=[], overall_severity="minor", confidence=0.8)),
        table=TABLE,
    )

    assert report.items == []
    assert report.estimated_repair_cost.high_usd == 0
    assert report.requires_human_review is True
    assert any("no estimate to approve" in reason for reason in report.escalation_reasons)


def test_inconsistencies_are_carried_through_for_the_fraud_agent(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    conflict = "The break edges are rusted, which does not fit a loss dated four days ago."
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(
        claim,
        client=stub(assessment(inconsistencies_with_description=[conflict])),
        table=TABLE,
    )

    assert report.inconsistencies_with_description == [conflict]


# --------------------------------------------------------------------------------------
# Total loss
# --------------------------------------------------------------------------------------


def test_a_repair_that_outruns_the_vehicle_is_a_total_loss(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """CP-EVAL-006's shape: airbags, a folded hood, and a kinked rail on a $14,200 car."""
    claim = claim_with_photos(dataset, sample_photos).model_copy(
        update={"vehicle": dataset.by_id("CP-EVAL-006").vehicle}
    )
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[
                    observation("front_airbag_deployment", severity="total-loss"),
                    observation("structural_frame_rail_damage", severity="severe"),
                    observation("hood_replace", severity="severe"),
                ],
                overall_severity="severe",
                total_loss_indicators=["Both front airbags deployed."],
            )
        ),
        table=TABLE,
    )

    assert report.total_loss_likely is True
    assert report.severity is Severity.TOTAL_LOSS
    assert report.requires_human_review is True


def test_an_estimate_straddling_the_threshold_escalates_without_totalling(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """CP-EVAL-027: a structural repair on a $14,000 car that may or may not be worth doing.

    The low end of the estimate is well under the threshold and the midpoint is over it.
    Calling that a total loss on the arithmetic alone would write off repairable cars, so
    the agent says what it is: a question for a human.
    """
    claim = claim_with_photos(dataset, sample_photos).model_copy(
        update={"vehicle": dataset.by_id("CP-EVAL-027").vehicle}
    )
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[
                    observation("structural_frame_rail_damage", severity="severe"),
                    observation("suspension_control_arm_or_knuckle", severity="severe"),
                    observation("front_bumper_cover_replace"),
                    observation("fender_replace", severity="severe"),
                    observation("headlight_assembly_replace"),
                ],
                overall_severity="severe",
            )
        ),
        table=TABLE,
    )

    assert report.total_loss_likely is False
    assert report.severity is Severity.SEVERE
    assert report.requires_human_review is True
    assert any("straddles" in reason for reason in report.escalation_reasons)


def test_a_structural_finding_always_asks_for_a_human(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Even on a car worth far more than the repair, a bent rail goes to an adjuster."""
    claim = claim_with_photos(dataset, sample_photos).model_copy(
        update={"vehicle": dataset.by_id("CP-EVAL-024").vehicle}
    )
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[observation("structural_frame_rail_damage", severity="severe")],
                overall_severity="severe",
            )
        ),
        table=TABLE,
    )

    assert report.total_loss_likely is False
    assert report.requires_human_review is True
    assert any("adjuster should review" in reason for reason in report.escalation_reasons)


def test_the_policy_form_can_set_the_total_loss_threshold(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """PRM-2026 and LGP-2019 total at 70% of value, not the table's default 75%."""
    claim = claim_with_photos(dataset, sample_photos).model_copy(
        update={"vehicle": dataset.by_id("CP-EVAL-006").vehicle}
    )
    lines = assessment(
        observations=[observation("flood_or_water_intrusion", severity="severe")],
        overall_severity="severe",
    )

    at_75 = assess_damage(claim, client=stub(lines), table=TABLE, total_loss_threshold_pct=75)
    at_20 = assess_damage(claim, client=stub(lines), table=TABLE, total_loss_threshold_pct=20)

    assert at_75.total_loss_likely is False
    assert at_20.total_loss_likely is True


# --------------------------------------------------------------------------------------
# No photographs at all
# --------------------------------------------------------------------------------------


def test_a_claim_with_no_photographs_is_unverified_and_escalated(dataset: EvalDataset) -> None:
    """CP-EVAL-029: a real loss that nobody has looked at.

    The narrative supports a provisional estimate and the agent still produces one, but the
    severity is not something the claimant can establish by describing it, so the report
    says `unverified`, caps its confidence below the automation floor, and asks for a human.
    """
    claim = dataset.by_id("CP-EVAL-029").to_claim()
    assert claim.photo_paths == [] and claim.photo_descriptions == []

    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[observation("door_skin_replace")],
                observed_damage_areas=["side"],
                summary="The account describes a large dent in a door; no photograph was supplied.",
                confidence=0.4,
            )
        ),
        table=TABLE,
    )

    assert report.severity is Severity.UNVERIFIED
    assert report.assessment_basis is AssessmentBasis.DESCRIPTION_ONLY
    assert report.photos_provided == 0
    assert report.requires_human_review is True
    assert report.confidence <= UNVERIFIED_CONFIDENCE
    assert any(
        reason.startswith("No photograph and no caption was supplied")
        for reason in report.escalation_reasons
    )
    # The provisional estimate survives — it is what the human review starts from.
    assert report.items and report.estimated_repair_cost.high_usd > 0


def test_the_no_photograph_case_is_said_out_loud_in_the_prompt(dataset: EvalDataset) -> None:
    claim = dataset.by_id("CP-EVAL-029").to_claim()
    client = stub(assessment(observations=[], overall_severity="minor", confidence=0.3))

    assess_damage(claim, client=client, table=TABLE)

    assert "NO PHOTOGRAPH AND NO CAPTION" in text_of(client)


def test_every_photograph_unreadable_is_the_same_as_none(
    dataset: EvalDataset, tmp_path: Path
) -> None:
    """Three HEICs and no captions leave the assessor with exactly nothing."""
    paths = []
    for index in range(3):
        path = tmp_path / f"IMG_400{index}.jpg"
        path.write_bytes(b"\x00\x00\x00\x20ftypheic" + b"\x00" * 64)
        paths.append(path)
    claim = claim_with_photos(dataset, paths).model_copy(update={"photo_descriptions": []})

    report = assess_damage(claim, client=stub(assessment()), table=TABLE)

    assert report.severity is Severity.UNVERIFIED
    assert report.photos_provided == 3
    assert report.photos_analyzed == 0
    assert report.requires_human_review is True
    # Different conversation to have with the claimant than "you sent us nothing".
    assert any(
        "None of the 3 photograph(s) supplied could be used" in reason
        for reason in report.escalation_reasons
    )


def test_photographs_the_model_cannot_read_are_not_evidence(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Three images that reached the model but showed it nothing leave the claim unverified.

    This is the case the first live run against real API found: the files were valid, the
    request was accepted, and Claude reported that none of the three pictures showed a
    vehicle. Photographs that were sent are not the same as photographs that were read.
    """
    claim = claim_with_photos(dataset, sample_photos).model_copy(
        update={"photo_descriptions": []}
    )
    report = assess_damage(
        claim,
        client=stub(
            assessment(
                observations=[],
                overall_severity="minor",
                unusable_photo_indexes=[1, 2, 3],
                confidence=0.05,
            )
        ),
        table=TABLE,
    )

    assert report.severity is Severity.UNVERIFIED
    assert report.photos_analyzed == 0
    assert report.assessment_basis is AssessmentBasis.DESCRIPTION_ONLY
    assert report.requires_human_review is True


# --------------------------------------------------------------------------------------
# Degradation
# --------------------------------------------------------------------------------------


def test_a_broken_vision_call_never_looks_like_no_damage(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    claim = claim_with_photos(dataset, sample_photos)
    report = assess_damage(
        claim, client=stub(None, error=RuntimeError("connection reset")), table=TABLE
    )

    assert report.severity is Severity.UNVERIFIED
    assert report.confidence == 0.0
    assert report.items == []
    assert report.requires_human_review is True
    assert "did not complete" in report.escalation_reasons[0]
    assert report.assessment_basis is AssessmentBasis.DESCRIPTION_ONLY


def test_an_unusable_answer_is_retried_with_the_problem_stated(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Every damage type invented means there is no estimate; the model is told so."""
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(assessment(observations=[observation("spoiler_replacement")]))

    report = assess_damage(claim, client=client, table=TABLE)

    assert len(client.calls) == 2
    assert "REJECTED" in text_of(client)
    assert report.severity is Severity.UNVERIFIED
    assert report.confidence == 0.0


def test_a_missing_confidence_is_not_read_as_zero(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """A silent 0.0 would escalate a sound assessment for a reason that never happened."""
    incomplete = assessment()
    del incomplete["confidence"]
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(incomplete)

    report = assess_damage(claim, client=client, table=TABLE)

    assert len(client.calls) == 2
    assert report.severity is Severity.UNVERIFIED


# --------------------------------------------------------------------------------------
# The tool the model answers with
# --------------------------------------------------------------------------------------


def test_the_catalogue_is_the_only_vocabulary_offered() -> None:
    """The model picks from an enum, so an id it cannot spell is an id it cannot use."""
    schema = build_tool(TABLE)["input_schema"]
    ids = schema["properties"]["observations"]["items"]["properties"]["damage_type_id"]["enum"]

    assert set(ids) == {entry.id for entry in TABLE.catalogue}
    assert "total_loss_vehicle" not in ids, "a settlement is not something a photograph shows"
    assert "confidence" in schema["required"]


# --------------------------------------------------------------------------------------
# Double-counted lines and weighted confidence
# --------------------------------------------------------------------------------------


def test_a_panel_line_billed_on_top_of_its_aggregate_is_dropped(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Hail is priced once, not once per panel.

    Asked to price a hail claim the appraisal pass returns the multi-panel line and then,
    having correctly noticed which panels were dimpled, adds those panels as their own
    lines. The catalogue says the aggregate already includes them, so the estimate keeps
    the aggregate and drops the rest — on the eval set this was the difference between a
    $1,500 hail claim and a $7,292 one.
    """
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(
        assessment(
            observations=[
                observation("hail_damage_multi_panel"),
                observation("hood_dent_pdr", severity="minor"),
                observation("roof_panel_damage"),
            ]
        )
    )

    report = assess_damage(claim, client=client, table=TABLE)

    assert [item.damage_type_id for item in report.items] == ["hail_damage_multi_panel"]
    assert "hood_dent_pdr" in (report.items[0].notes or "")
    assert "roof_panel_damage" in (report.items[0].notes or "")


def test_panel_lines_survive_when_no_aggregate_was_billed(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """The rule only fires against an aggregate actually on the estimate."""
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(
        assessment(
            observations=[
                observation("hood_dent_pdr", severity="minor"),
                observation("roof_panel_damage"),
            ]
        )
    )

    report = assess_damage(claim, client=client, table=TABLE)

    assert [item.damage_type_id for item in report.items] == [
        "hood_dent_pdr",
        "roof_panel_damage",
    ]


def test_confidence_is_weighted_by_what_each_line_is_worth(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Doubt about a cheap line costs a little; doubt about the expensive one costs a lot.

    The model's own overall figure is ignored — across the eval set it sat between 0.45
    and 0.65 on every claim regardless of the evidence, which put the whole book under the
    0.75 automation floor and stopped the floor discriminating at all.
    """
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(
        assessment(
            observations=[
                # ~$1,000 line held firmly, ~$400 line barely held at all.
                observation("rear_bumper_cover_replace", confidence=0.9),
                observation("taillight_assembly_replace", severity="minor", confidence=0.2),
            ],
            confidence=0.55,
        )
    )

    report = assess_damage(claim, client=client, table=TABLE)

    assert report.confidence > 0.7, "the cheap uncertain line must not sink the estimate"
    assert report.confidence < 0.9, "but it must cost something"
    assert "0.55" in (report.notes or ""), "the model's own figure stays on the record"


def test_an_estimate_with_no_priced_lines_keeps_the_models_own_confidence(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """With nothing to weight there is nothing to weight it by."""
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(assessment(observations=[], overall_severity="minor", confidence=0.4))

    report = assess_damage(claim, client=client, table=TABLE)

    assert report.items == []
    assert report.confidence == pytest.approx(0.4)


def test_every_tool_schema_forbids_fields_the_parser_would_reject() -> None:
    """The contract the model is given must match the one the parser enforces.

    Every internal model is strict, so an invented field is a validation error and a burnt
    retry. On the eval set the fraud pass kept adding a `strength_note` nobody asked for.
    """
    schema = build_tool(TABLE)["input_schema"]

    assert schema["additionalProperties"] is False
    assert schema["properties"]["observations"]["items"]["additionalProperties"] is False


def test_the_same_damage_type_listed_twice_is_priced_once(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """One dented door is one line, however many photographs show it.

    CP-EVAL-019 came back with `door_dent_pdr` twice and paid for both. The catalogue row
    is the unit of pricing, so a repeated id is a duplicate reading rather than a second
    repair.
    """
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(
        assessment(
            observations=[
                observation("door_dent_pdr", severity="minor", confidence=0.75),
                observation("door_dent_pdr", severity="minor", confidence=0.55),
            ]
        )
    )

    report = assess_damage(claim, client=client, table=TABLE)

    assert [item.damage_type_id for item in report.items] == ["door_dent_pdr"]
    assert report.items[0].confidence == pytest.approx(0.55), "the doubt survives the merge"
    assert "listed this line twice" in (report.items[0].notes or "")
    priced = TABLE.price_line(TABLE.by_id["door_dent_pdr"], Severity.MINOR)
    assert report.estimated_repair_cost.high_usd == priced.high_usd, "not billed twice"


def test_a_merged_duplicate_keeps_the_worse_severity(
    dataset: EvalDataset, sample_photos: list[Path]
) -> None:
    """Two readings of one panel resolve to the more serious of them, priced accordingly."""
    claim = claim_with_photos(dataset, sample_photos)
    client = stub(
        assessment(
            observations=[
                observation("roof_panel_damage", severity="moderate"),
                observation("roof_panel_damage", severity="severe"),
            ]
        )
    )

    report = assess_damage(claim, client=client, table=TABLE)

    (item,) = report.items
    assert item.severity is Severity.SEVERE
    roof = TABLE.by_id["roof_panel_damage"]
    assert item.estimated_cost == TABLE.price_line(roof, Severity.SEVERE)
