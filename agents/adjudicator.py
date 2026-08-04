"""Adjudicator — terminal node that synthesizes every upstream report.

Produces a decision (APPROVE / DENY / ESCALATE), a payout estimate, a confidence score, and
a written justification that cites policy clauses.

Routing rule (non-negotiable): confidence < 0.75 OR payout > $5,000 OR fraud score > 40
sends the claim to the human review queue. Nothing auto-approves outside those bounds.
"""

from __future__ import annotations

# TODO(adjudication chunk): implement adjudicate(state) -> Decision.
