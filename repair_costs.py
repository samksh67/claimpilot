"""Typed access to `data/repair_costs.json`, and the arithmetic that prices an estimate.

The damage assessment agent is a vision model plus this file, and the split between them
is the point. Claude looks at photographs and says *what is damaged and how badly*; every
dollar figure is computed here, in Python, from a table a human wrote and can audit. A
model asked to price a bumper would produce a number nobody can trace; a model asked to
name `rear_bumper_cover_replace` produces a claim about the picture, which is the thing it
is actually good at.

Two ideas do most of the work:

* **The table is the vocabulary.** `damage_types` is the closed set of lines an estimate
  may contain. An id the model invents resolves to nothing and is dropped, exactly as an
  invented clause number is dropped by the policy agent.
* **Severity picks a sub-band.** Each damage type states a range that spans every severity
  it can appear at — `structural_frame_rail_damage` costs $2,400 at the low end and
  $11,000 at the high end depending on whether the rail needs pulling or the car is
  finished. Splitting that range across the type's own `severity_bands` turns the observed
  severity into a narrower, more honest estimate than quoting the whole span every time.

`RepairCostTable.multipliers` (vehicle class, parts grade, region) is honoured by
`price_line` but the agent runs at the table's stated baseline — a mainstream car,
aftermarket parts, a mid-cost metro — because that is the basis `typical_total_usd` and the
eval ground truth are written on. Supplying a different `PricingContext` is a one-line
change when real vehicle-class data exists to justify it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

from pydantic import Field, model_validator

from config import ROOT_DIR
from schemas import (
    CostRange,
    RepairAction,
    Severity,
    StrictModel,
    severity_rank,
)

DEFAULT_COSTS_PATH = ROOT_DIR / "data" / "repair_costs.json"

# The settlement line is not an observation. Nothing in a photograph says "total loss" —
# that is a comparison between a repair estimate and the vehicle's value, which
# `total_loss_likely` makes downstream. Leaving the id out of the catalogue keeps the model
# from answering the question it was not asked, with a $4,000–$45,000 range attached.
SETTLEMENT_TYPE_ID = "total_loss_vehicle"


# --------------------------------------------------------------------------------------
# Pricing context
# --------------------------------------------------------------------------------------


class PricingContext(StrictModel):
    """Which column of each multiplier table an estimate is priced on.

    The defaults restate `assumptions` in the JSON file: the `typical_total_usd` figures
    already describe a mainstream vehicle repaired with aftermarket parts in a mid-cost
    metro, so the default context multiplies by exactly 1.0.
    """

    vehicle_class: str = "mainstream"
    parts_grade: str = "aftermarket"
    region: str = "mid_cost_metro"


BASELINE_PRICING = PricingContext()


# --------------------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------------------


class DamageType(StrictModel):
    """One row of `damage_types` — a repairable thing, its severities, and its cost."""

    id: str
    label: str
    area: str
    severity_bands: list[Severity] = Field(min_length=1)
    repair_or_replace: RepairAction
    parts_usd: CostRange
    labor_hours: tuple[float, float]
    refinish_hours: tuple[float, float]
    panels_refinished: int = Field(ge=0)
    typical_total_usd: CostRange
    supersedes: list[str] = Field(
        default_factory=list,
        description=(
            "Ids this row already includes. A multi-panel row prices the panels it covers, "
            "so billing those panels again on the same estimate double-counts them."
        ),
    )
    notes: str | None = None

    @model_validator(mode="after")
    def _check_row(self) -> Self:
        if Severity.UNVERIFIED in self.severity_bands:
            raise ValueError(f"{self.id}: UNVERIFIED is not a band a repair can be priced at")
        hour_ranges = (("labor_hours", self.labor_hours), ("refinish_hours", self.refinish_hours))
        for name, hours in hour_ranges:
            if hours[0] > hours[1]:
                raise ValueError(f"{self.id}: {name} runs backwards")
        return self

    @property
    def bands(self) -> list[Severity]:
        """This type's severity bands, ascending."""
        return sorted(self.severity_bands, key=severity_rank)

    @property
    def can_total_the_vehicle(self) -> bool:
        """Whether this damage type can appear at total-loss severity.

        The five rows this is true of — structural, both airbag deployments, roof crush,
        and flood — are the ones whose `notes` say a human should look at the file whatever
        the estimate comes to, so the flag doubles as the agent's escalation trigger.
        """
        return Severity.TOTAL_LOSS in self.severity_bands

    def band_for(self, severity: Severity) -> Severity:
        """Clamp a proposed severity to a band this damage type actually has.

        A cracked bumper cover is a `moderate` line whatever adjective the photograph
        suggests: the table says so, and the estimate has to come from the table.

        Args:
            severity: The severity the vision pass proposed.

        Returns:
            The nearest band in `severity_bands`, preferring the more severe one when the
            proposal sits exactly between two.

        Raises:
            ValueError: If given `UNVERIFIED`, which is not a band.
        """
        proposed = severity_rank(severity)

        def distance(band: Severity) -> tuple[int, int]:
            rank = severity_rank(band)
            return abs(rank - proposed), -rank

        return min(self.bands, key=distance)

    def cost_for(self, severity: Severity, context: PricingContext = BASELINE_PRICING) -> CostRange:
        """Price one line of the estimate at a given severity.

        The type's whole range is divided evenly across the bands it lists, and the band
        the severity falls in selects its slice. A type with a single band therefore quotes
        its full range, and `structural_frame_rail_damage` at `severe` quotes the bottom
        half of $2,400–$11,000 rather than the whole span.

        Args:
            severity: The observed severity; clamped to this type's bands first.
            context: Vehicle class, parts grade, and region to price on.

        Returns:
            The cost range for this line.
        """
        band = self.band_for(severity)
        bands = self.bands
        index = bands.index(band)
        span = self.typical_total_usd.high_usd - self.typical_total_usd.low_usd
        slice_width = span / len(bands)
        low = self.typical_total_usd.low_usd + slice_width * index
        return CostRange(low_usd=low, high_usd=low + slice_width)


class TotalLossRule(StrictModel):
    """The carrier's default total-loss threshold, as stated in the table."""

    description: str
    threshold_pct_of_acv: float = Field(gt=0, le=100)


class Multipliers(StrictModel):
    """The three multiplier tables, each keyed by the column names used in the JSON."""

    by_vehicle_class: dict[str, float]
    by_parts_grade: dict[str, float]
    by_region: dict[str, float]


class RepairCostTable(StrictModel):
    """The whole of `data/repair_costs.json`, validated on load."""

    schema_version: str
    currency: str
    description: str
    assumptions: dict[str, Any]
    labor_rates_usd_per_hour: dict[str, float]
    multipliers: Multipliers
    paint_materials_usd_per_panel: CostRange
    total_loss_rule: TotalLossRule
    damage_types: list[DamageType] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_ids_are_unique(self) -> Self:
        ids = [damage_type.id for damage_type in self.damage_types]
        if len(ids) != len(set(ids)):
            raise ValueError("damage type ids must be unique")
        return self

    @property
    def by_id(self) -> dict[str, DamageType]:
        """Every damage type, keyed by id."""
        return {damage_type.id: damage_type for damage_type in self.damage_types}

    @property
    def catalogue(self) -> list[DamageType]:
        """The damage types a vision pass may choose from — everything but the settlement row."""
        return [
            damage_type
            for damage_type in self.damage_types
            if damage_type.id != SETTLEMENT_TYPE_ID
        ]

    def get(self, damage_type_id: str) -> DamageType | None:
        """Look up a damage type, or None when the id is not in the table."""
        return self.by_id.get(damage_type_id.strip())

    def factor(self, context: PricingContext) -> float:
        """The multiplier to apply to a baseline figure for this pricing context.

        Each of the three multipliers is taken relative to the baseline the table's
        `typical_total_usd` column already assumes, so the default context yields 1.0 and
        the numbers in the JSON come through untouched. An unknown column name is treated
        as the baseline rather than raising: a mis-typed vehicle class should not stop a
        claim being priced.

        Args:
            context: The pricing context.

        Returns:
            The combined multiplier.
        """
        multipliers = self.multipliers
        baseline = BASELINE_PRICING

        def ratio(table: dict[str, float], chosen: str, base: str) -> float:
            base_value = table.get(base, 1.0) or 1.0
            return table.get(chosen, base_value) / base_value

        return (
            ratio(multipliers.by_vehicle_class, context.vehicle_class, baseline.vehicle_class)
            * ratio(multipliers.by_parts_grade, context.parts_grade, baseline.parts_grade)
            * ratio(multipliers.by_region, context.region, baseline.region)
        )

    def price_line(
        self,
        damage_type: DamageType,
        severity: Severity,
        context: PricingContext = BASELINE_PRICING,
    ) -> CostRange:
        """Price one damage type at one severity, in a given pricing context.

        Args:
            damage_type: The row being priced.
            severity: The observed severity.
            context: Vehicle class, parts grade, and region.

        Returns:
            The cost range for the line.
        """
        base = damage_type.cost_for(severity)
        factor = self.factor(context)
        return CostRange(low_usd=base.low_usd * factor, high_usd=base.high_usd * factor)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def load_repair_costs(path: Path | None = None) -> RepairCostTable:
    """Read and validate the repair cost table.

    Cached, because the table is static and every claim reads all of it.

    Args:
        path: Location of the table. Defaults to `data/repair_costs.json`.

    Returns:
        The validated table.
    """
    return RepairCostTable.model_validate_json(
        (path or DEFAULT_COSTS_PATH).read_text(encoding="utf-8")
    )


# --------------------------------------------------------------------------------------
# Estimate arithmetic
# --------------------------------------------------------------------------------------


def combine(ranges: list[CostRange]) -> CostRange:
    """Add up the lines of an estimate.

    Args:
        ranges: The priced lines.

    Returns:
        A range whose ends are the sums of the lows and of the highs. An empty estimate
        comes back as $0–$0 rather than raising: a report with no priced line is a real
        outcome, and the caller says so in its own words.
    """
    return CostRange(
        low_usd=sum(entry.low_usd for entry in ranges),
        high_usd=sum(entry.high_usd for entry in ranges),
    )


def total_loss_by_cost(
    estimate: CostRange, acv_usd: float | None, threshold_pct: float
) -> bool:
    """Whether the repair cost alone puts the vehicle past the total-loss threshold.

    The comparison uses the *low* end of the estimate. Summing the high ends of half a
    dozen lines describes a repair in which everything goes wrong at once, and totalling a
    car on that basis would be wrong far more often than it was right. When even the
    cheapest plausible repair clears the threshold, the vehicle is gone.

    Args:
        estimate: The combined estimate.
        acv_usd: The vehicle's actual cash value, or None when it is not known.
        threshold_pct: The threshold as a percentage of ACV.

    Returns:
        True when the low end of the estimate reaches the threshold share of ACV.
    """
    if acv_usd is None or acv_usd <= 0:
        return False
    return estimate.low_usd >= acv_usd * threshold_pct / 100


def approaches_total_loss(
    estimate: CostRange, acv_usd: float | None, threshold_pct: float
) -> bool:
    """Whether the *midpoint* of the estimate reaches the threshold while the low end does not.

    This is the band where the arithmetic cannot decide the question — a repair that may or
    may not be worth doing depending on what the teardown finds. The agent does not call it
    a total loss; it asks for a human.

    Args:
        estimate: The combined estimate.
        acv_usd: The vehicle's actual cash value, or None when it is not known.
        threshold_pct: The threshold as a percentage of ACV.

    Returns:
        True when the midpoint clears the threshold but the low end does not.
    """
    if acv_usd is None or acv_usd <= 0:
        return False
    if total_loss_by_cost(estimate, acv_usd, threshold_pct):
        return False
    return estimate.midpoint_usd >= acv_usd * threshold_pct / 100


def roll_up_severity(severities: list[Severity]) -> Severity | None:
    """The overall severity of an estimate: the worst line in it.

    Args:
        severities: Each priced line's severity.

    Returns:
        The most severe band present, or None when there are no lines.
    """
    bands = [severity for severity in severities if severity is not Severity.UNVERIFIED]
    if not bands:
        return None
    return max(bands, key=severity_rank)


def render_catalogue(table: RepairCostTable) -> str:
    """Render the damage types as the list the vision model chooses from.

    Args:
        table: The loaded table.

    Returns:
        One line per damage type: id, severities it can appear at, area, label, and — for
        the aggregate rows — what that row already includes, so the appraisal pass can see
        that adding the panel underneath it would bill the same panel twice.
    """
    lines = []
    for damage_type in table.catalogue:
        bands = "/".join(band.value for band in damage_type.bands)
        line = (
            f"- {damage_type.id} [{bands}] ({damage_type.area}, "
            f"{damage_type.repair_or_replace.value}): {damage_type.label}"
        )
        if damage_type.supersedes:
            line += f" — ALREADY INCLUDES: {', '.join(damage_type.supersedes)}"
        lines.append(line)
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - a hand check of the table
    costs = load_repair_costs()
    print(f"{len(costs.damage_types)} damage types, schema {costs.schema_version}")
    for entry in costs.catalogue:
        prices = ", ".join(
            f"{band.value}=${costs.price_line(entry, band).low_usd:,.0f}-"
            f"${costs.price_line(entry, band).high_usd:,.0f}"
            for band in entry.bands
        )
        print(f"{entry.id:<40} {prices}")
    print(json.dumps(costs.total_loss_rule.model_dump(), indent=2))
