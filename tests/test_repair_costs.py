"""Sanity checks on the static repair cost table, and tests for the pricing it drives.

Two layers, in the order a problem would reach you:

* **The file** — cheap structural guards so a bad hand-edit to `data/repair_costs.json`
  fails in CI rather than in the damage assessment agent.
* **The pricing** — `repair_costs.py` turns a row of that file plus an observed severity
  into the dollar range that ends up in a claim decision. It is the only place in
  ClaimPilot where money is calculated, so it is worth pinning down precisely.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from repair_costs import (
    SETTLEMENT_TYPE_ID,
    PricingContext,
    RepairCostTable,
    approaches_total_loss,
    combine,
    load_repair_costs,
    roll_up_severity,
    total_loss_by_cost,
)
from schemas import CostRange, Severity

COSTS_PATH = Path(__file__).resolve().parents[1] / "data" / "repair_costs.json"


@pytest.fixture(scope="module")
def costs() -> dict:
    """Parsed contents of `data/repair_costs.json`."""
    return json.loads(COSTS_PATH.read_text())


@pytest.fixture(scope="module")
def table() -> RepairCostTable:
    """The validated table, as the damage agent loads it."""
    return load_repair_costs()


def test_table_has_expected_size(costs: dict) -> None:
    assert len(costs["damage_types"]) >= 25


def test_ids_are_unique(costs: dict) -> None:
    ids = [item["id"] for item in costs["damage_types"]]
    assert len(ids) == len(set(ids))


def test_ranges_are_ordered_and_positive(costs: dict) -> None:
    for item in costs["damage_types"]:
        parts_low, parts_high = item["parts_usd"]
        assert 0 <= parts_low <= parts_high, item["id"]

        assert item["labor_hours"][0] <= item["labor_hours"][1], item["id"]

        total_low, total_high = item["typical_total_usd"]
        assert 0 < total_low <= total_high, item["id"]


def test_severity_bands_are_known(costs: dict) -> None:
    allowed = {"minor", "moderate", "severe", "total-loss"}
    for item in costs["damage_types"]:
        assert set(item["severity_bands"]) <= allowed, item["id"]


# --------------------------------------------------------------------------------------
# The loader
# --------------------------------------------------------------------------------------


def test_the_whole_file_validates(table: RepairCostTable, costs: dict) -> None:
    """`StrictModel` forbids unknown keys, so this also catches a stray field."""
    assert len(table.damage_types) == len(costs["damage_types"])
    assert table.total_loss_rule.threshold_pct_of_acv == 75


def test_the_catalogue_leaves_out_the_settlement_row(table: RepairCostTable) -> None:
    """Nothing in a photograph says 'total loss'; that is arithmetic, done elsewhere."""
    assert table.get(SETTLEMENT_TYPE_ID) is not None
    assert SETTLEMENT_TYPE_ID not in {entry.id for entry in table.catalogue}


def test_an_unknown_damage_type_resolves_to_nothing(table: RepairCostTable) -> None:
    assert table.get("spoiler_replacement") is None


def test_the_rows_that_escalate_are_the_ones_that_should(table: RepairCostTable) -> None:
    """Structural work, airbags, roof crush, and flood always reach a human."""
    escalating = {entry.id for entry in table.catalogue if entry.can_total_the_vehicle}

    assert escalating == {
        "roof_panel_damage",
        "front_airbag_deployment",
        "side_curtain_airbag_deployment",
        "flood_or_water_intrusion",
        "structural_frame_rail_damage",
    }


# --------------------------------------------------------------------------------------
# Pricing
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("damage_type_id", "proposed", "expected"),
    [
        # A single-band row prices at that band whatever it is told.
        ("rear_bumper_cover_replace", Severity.SEVERE, Severity.MODERATE),
        ("windshield_chip_repair", Severity.TOTAL_LOSS, Severity.MINOR),
        # A multi-band row keeps a band it actually has.
        ("structural_frame_rail_damage", Severity.SEVERE, Severity.SEVERE),
        # And clamps to the nearest one it does not.
        ("structural_frame_rail_damage", Severity.MINOR, Severity.SEVERE),
        ("hood_replace", Severity.TOTAL_LOSS, Severity.SEVERE),
    ],
)
def test_severity_is_clamped_to_a_band_the_row_prices(
    table: RepairCostTable, damage_type_id: str, proposed: Severity, expected: Severity
) -> None:
    assert table.by_id[damage_type_id].band_for(proposed) is expected


def test_severity_selects_a_slice_of_the_row(table: RepairCostTable) -> None:
    """$2,400-$11,000 spans two bands, so `severe` is the bottom half of it."""
    rail = table.by_id["structural_frame_rail_damage"]
    severe = table.price_line(rail, Severity.SEVERE)
    total = table.price_line(rail, Severity.TOTAL_LOSS)

    assert (severe.low_usd, severe.high_usd) == (2400, 6700)
    assert (total.low_usd, total.high_usd) == (6700, 11000)


def test_a_single_band_row_quotes_its_whole_range(table: RepairCostTable) -> None:
    cover = table.by_id["rear_bumper_cover_replace"]

    assert table.price_line(cover, Severity.MODERATE) == cover.typical_total_usd


def test_the_default_context_is_the_tables_own_baseline(table: RepairCostTable) -> None:
    """`typical_total_usd` already assumes a mainstream car and aftermarket parts."""
    assert table.factor(PricingContext()) == pytest.approx(1.0)


def test_a_pricing_context_moves_every_line_together(table: RepairCostTable) -> None:
    """OEM parts on a European car in an expensive city, relative to the baseline."""
    context = PricingContext(
        vehicle_class="european_luxury", parts_grade="oem", region="high_cost_metro"
    )

    assert table.factor(context) == pytest.approx(1.65 * (1.0 / 0.75) * 1.28)


def test_an_unknown_context_column_falls_back_to_the_baseline(table: RepairCostTable) -> None:
    """A mis-typed vehicle class must not stop a claim being priced."""
    assert table.factor(PricingContext(vehicle_class="hovercraft")) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Estimate arithmetic
# --------------------------------------------------------------------------------------


def test_lines_add_up_end_to_end() -> None:
    combined = combine([CostRange(low_usd=100, high_usd=300), CostRange(low_usd=50, high_usd=90)])

    assert (combined.low_usd, combined.high_usd) == (150, 390)


def test_an_empty_estimate_is_zero_rather_than_an_error() -> None:
    assert combine([]).high_usd == 0


def test_total_loss_is_judged_on_the_low_end_of_the_estimate() -> None:
    """Summing the high ends describes a repair where everything goes wrong at once.

    CP-EVAL-027's shape: a $14,000 car with an estimate that could come to $7,500 or to
    $15,000 depending on the teardown. That is a question for a human, not a write-off.
    """
    estimate = CostRange(low_usd=7490, high_usd=15430)

    assert total_loss_by_cost(estimate, 14000, 75) is False
    assert approaches_total_loss(estimate, 14000, 75) is True


def test_an_estimate_over_the_threshold_at_its_cheapest_is_a_total_loss() -> None:
    estimate = CostRange(low_usd=11000, high_usd=21000)

    assert total_loss_by_cost(estimate, 14000, 75) is True
    assert approaches_total_loss(estimate, 14000, 75) is False


def test_an_unknown_vehicle_value_decides_nothing() -> None:
    estimate = CostRange(low_usd=11000, high_usd=21000)

    assert total_loss_by_cost(estimate, None, 75) is False
    assert approaches_total_loss(estimate, None, 75) is False


def test_the_worst_line_sets_the_severity() -> None:
    assert roll_up_severity([Severity.MINOR, Severity.SEVERE, Severity.MODERATE]) is Severity.SEVERE
    assert roll_up_severity([]) is None
