# ClaimPilot — Agentic Auto Insurance Claims Processing

## What this project is
A portfolio-grade multi-agent system that processes auto insurance claims end-to-end: intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication with human-in-the-loop escalation. Built in 10 days for an AI engineer job application. The owner (Yeva) is learning as she builds — after completing each major component, explain what you built and why in plain language.

## Architecture
Five agents orchestrated as a LangGraph state graph with conditional routing:

1. **Intake Agent** — parses claim submission (free-text description, photos, policy number, optional police report PDF). Extracts structured data into a Pydantic `Claim` schema. If required fields are missing, returns a list of follow-up questions instead of proceeding.
2. **Policy Verification Agent** — RAG over synthetic policy documents (ChromaDB). Determines: is this claim type covered, what's the deductible, do any exclusions apply. Must cite the specific policy clause in its output.
3. **Damage Assessment Agent** — sends photos to a vision-capable LLM. Outputs: damage categories, severity (minor/moderate/severe/total-loss), estimated repair cost range using the mock parts/labor table in `data/repair_costs.json`.
4. **Fraud Signal Agent** — rule + LLM hybrid. Checks: claim date vs. policy start date proximity, description/photo inconsistencies (compare intake output vs. damage assessment output), duplicate/similar claims in SQLite history. Outputs a fraud risk score 0–100 with named signals.
5. **Adjudicator (orchestrator terminal node)** — synthesizes all agent outputs into: decision (APPROVE / DENY / ESCALATE), payout estimate, confidence score, and a written justification referencing policy clauses. Routing rule: confidence < 0.75 OR payout > $5,000 OR fraud score > 40 → ESCALATE to human review queue. Never auto-approve outside these bounds.

## Stack (fixed — do not substitute without asking)
- Python 3.11+, LangGraph for orchestration, Pydantic v2 for all schemas
- Anthropic API (Claude) for LLM + vision calls
- ChromaDB for policy RAG, SQLite for claims history and review queue
- FastAPI backend, Streamlit frontend (keep the UI simple; no React)
- Langfuse for tracing (fallback: structured JSON logs per run if Langfuse setup stalls)
- pytest for tests, `evals/` for the eval harness

## Repo layout
```
claimpilot/
  agents/           # one module per agent
  graph.py          # LangGraph wiring + routing logic
  schemas.py        # Pydantic models (Claim, PolicyCheck, DamageReport, FraudReport, Decision)
  api/              # FastAPI app
  ui/               # Streamlit app
  data/             # synthetic policies, repair cost table, seed claims
  evals/            # eval dataset (30 claims w/ ground truth) + run_evals.py
  tests/
  README.md
```

## Data rules
- ALL data is synthetic. Never use or request real personal data. Fake names, fake VINs, fake addresses.
- 4 synthetic policy documents (~8–10 pages each): Basic, Standard, Premium, and one with unusual exclusions. Include realistic coverage tiers, deductibles, and exclusion clauses.
- Eval set: 30 claims in `evals/dataset.json`, each with ground-truth decision, expected coverage outcome, and expected fraud flag. Mix: ~15 clean approvals, ~5 denials (exclusions), ~5 fraud-flagged, ~5 escalations.
- Damage photos: use a Kaggle car-damage dataset (owner will download) or placeholder paths; code must handle missing photos gracefully.

## Quality bar (non-negotiable)
- Every agent output is a validated Pydantic model — no raw string passing between nodes.
- `evals/run_evals.py` runs the full eval set and prints an accuracy table (decision accuracy, coverage accuracy, fraud precision/recall). This must work by Day 8.
- Every LLM call is traced (Langfuse or JSON logs).
- Type hints everywhere, docstrings on public functions.
- Keep API keys in `.env`, never in code. `.env` is gitignored.

## Working style
- Work in the chunks the owner gives you; don't build ahead of the current chunk.
- After each chunk: summarize what you built, list files changed, and give a 3–5 sentence plain-language explanation of the key design decision.
- Prefer boring, readable code over clever code. This repo will be read by interviewers.
- Ask before adding dependencies beyond the fixed stack.

## Commands
- Run API: `uvicorn api.main:app --reload`
- Run UI: `streamlit run ui/app.py`
- Tests: `pytest`
- Evals: `python evals/run_evals.py`
