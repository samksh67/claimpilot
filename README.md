# ClaimPilot

Agentic auto insurance claims processing. Five agents wired as a LangGraph state graph:
intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication,
with human-in-the-loop escalation.

All data in this repo is **synthetic**. No real people, policies, vehicles, or addresses.

## Status

Scaffolding stage. Module stubs are in place; agent logic lands chunk by chunk.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
```

## Commands

| Task    | Command                             |
| ------- | ----------------------------------- |
| API     | `uvicorn api.main:app --reload`     |
| UI      | `streamlit run ui/app.py`           |
| Tests   | `pytest`                            |
| Evals   | `python evals/run_evals.py`         |

## Layout

```
agents/     one module per agent
graph.py    LangGraph wiring + routing logic
schemas.py  Pydantic models shared across nodes
api/        FastAPI app
ui/         Streamlit app
data/       synthetic policies, repair cost table, seed claims
evals/      eval dataset (30 claims w/ ground truth) + run_evals.py
tests/
```

## Synthetic policy documents

`data/policies/` holds four fictional policy contracts, each with numbered clauses so the
policy agent can cite them verbatim (e.g. `STD-2026 §4.2.3`).

| File                    | Product        | Character                                                        |
| ----------------------- | -------------- | ---------------------------------------------------------------- |
| `basic_auto.md`         | Basic Auto     | Liability-focused, high deductible, no comprehensive              |
| `standard_auto.md`      | Standard Auto  | Full coverage, mid deductible, conventional exclusions            |
| `premium_auto.md`       | Premium Auto   | Low deductible, OEM parts, diminished value, generous limits      |
| `legacy_plus_auto.md`   | Legacy Plus    | Grandfathered product with unusual exclusions (rideshare, mods)   |

## Repair cost table

`data/repair_costs.json` — parts and labor ranges for ~25 common damage types, used by the
damage assessment agent to turn a severity judgment into a dollar range.
