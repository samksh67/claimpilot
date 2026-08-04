"""Pydantic v2 models passed between graph nodes.

Every agent boundary in ClaimPilot is typed: nodes exchange validated models, never
raw strings. The models land here in the schema chunk.

Planned models: Claim, PolicyCheck, DamageReport, FraudReport, Decision, ClaimState.
"""

from __future__ import annotations

# TODO(schemas chunk): define Claim, PolicyCheck, DamageReport, FraudReport, Decision.
