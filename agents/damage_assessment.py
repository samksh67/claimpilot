"""Damage assessment agent — vision pass over the claim photos.

Outputs damage categories, a severity band (minor / moderate / severe / total-loss), and an
estimated repair range priced from `data/repair_costs.json`. Missing or unreadable photos
must degrade gracefully rather than raise.
"""

from __future__ import annotations

# TODO(vision chunk): implement assess_damage(claim) -> DamageReport.
