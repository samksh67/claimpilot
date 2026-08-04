"""Fraud signal agent — deterministic rules plus an LLM consistency check.

Rules: claim date close to policy inception, duplicate or near-duplicate claims in the
SQLite history. LLM: does the narrative from intake match what the damage agent actually
saw in the photos. Outputs a 0-100 risk score with the named signals that produced it.
"""

from __future__ import annotations

# TODO(fraud chunk): implement score_fraud(claim, damage_report) -> FraudReport.
