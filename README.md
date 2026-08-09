# ClaimPilot

Agentic auto insurance claims processing. Five agents wired as a LangGraph state graph:
intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication,
with human-in-the-loop escalation.

All data in this repo is **synthetic**. No real people, policies, vehicles, or addresses.

## Status

Agent logic lands chunk by chunk. Built so far: the policy clause index (`policy_store.py`)
and the intake agent (`agents/intake.py`). Policy verification, damage assessment, fraud
signals, and adjudication are still stubs.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
```

## Commands

| Task              | Command                             |
| ----------------- | ----------------------------------- |
| API               | `uvicorn api.main:app --reload`     |
| UI                | `streamlit run ui/app.py`           |
| Tests             | `pytest`                            |
| Evals             | `python evals/run_evals.py`         |
| Build policy index| `python policy_store.py`            |

## Layout

```
agents/         one module per agent
graph.py        LangGraph wiring + routing logic
schemas.py      Pydantic models shared across nodes
policy_store.py clause-level chunking + the ChromaDB policy index
config.py       settings from .env, plus the adjudication thresholds
api/            FastAPI app
ui/             Streamlit app
data/           synthetic policies, repair cost table, seed claims
evals/          eval dataset (30 claims w/ ground truth) + run_evals.py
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

## Policy clause index

`policy_store.py` chunks those documents **one clause per chunk** and writes them to
ChromaDB, so a retrieved chunk carries its own address (`STD-2026 §5.9.2`) and converts
directly into the `ClauseCitation` the adjudicator has to quote. Sub-clauses inherit their
parent's lead-in sentence, and oversized quick-reference tables are split by row with the
header repeated.

```bash
python policy_store.py --dry-run                      # chunk only, print a summary
python policy_store.py --reset                        # rebuild data/chroma from scratch
python policy_store.py --query "hail" --form STD-2026 # inspect what retrieval returns
```

The first real run downloads Chroma's default embedding model (~80 MB). The test suite
never does — it injects a deterministic stand-in, so `pytest` stays offline.

## Repair cost table

`data/repair_costs.json` — parts and labor ranges for ~25 common damage types, used by the
damage assessment agent to turn a severity judgment into a dollar range.
