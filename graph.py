"""LangGraph wiring and routing logic for the claims pipeline.

Node order: intake → policy verification → damage assessment → fraud signals → adjudicator.
Conditional edges handle the two off-ramps: incomplete intake (ask follow-up questions and
stop) and escalation to the human review queue.
"""

from __future__ import annotations

# TODO(graph chunk): build the StateGraph, register nodes, add conditional edges.
