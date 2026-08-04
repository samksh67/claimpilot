"""Sanity checks on the static repair cost table.

Cheap structural guards so a bad hand-edit to `data/repair_costs.json` fails in CI rather
than in the damage assessment agent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

COSTS_PATH = Path(__file__).resolve().parents[1] / "data" / "repair_costs.json"


@pytest.fixture(scope="module")
def costs() -> dict:
    """Parsed contents of `data/repair_costs.json`."""
    return json.loads(COSTS_PATH.read_text())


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
