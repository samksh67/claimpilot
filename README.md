# ClaimPilot

Agentic auto insurance claims processing. Five agents wired as a LangGraph state graph:
intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication,
with human-in-the-loop escalation.

All data in this repo is **synthetic**. No real people, policies, vehicles, or addresses.

## Status

Agent logic lands chunk by chunk. Built so far: the policy clause index
(`policy_store.py`), the intake agent (`agents/intake.py`), and the policy verification
agent (`agents/policy_verification.py`). Damage assessment, fraud signals, and
adjudication are still stubs, and `graph.py` does not wire anything up yet.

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
| Policy agent evals| `python evals/run_policy_check.py`  |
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

## Policy verification agent

`agents/policy_verification.py` answers one question per claim: does this contract cover
this loss, and under which clause. It retrieves in three layers — anchors fetched by
clause number (the coverage table, the total-loss threshold, the notice deadline, the
quick-reference table), standing probes for the conditions each form hides, and probes
fired by what the claim actually says — then asks Claude for a determination.

The model returns **clause numbers, never quotes**. Every citation is rebuilt from the
index, so a number that does not exist in the governing form is dropped, recorded as an
open question, and costs the answer confidence. Deductibles, thresholds, and the
late-notice ladder are computed in Python from `FORM_PROFILES` rather than read off a
chunk by an LLM. An answer that cannot be made into a valid `PolicyCheck` — a denial with
no exclusion behind it, say — is sent back to the model once with the problem stated, and
failing that becomes an honest `UNDETERMINED` for a human.

```bash
python evals/run_policy_check.py            # the six claims whose ground truth turns on an exclusion
python evals/run_policy_check.py --all      # all thirty
```

Latest run: 6/6 on the exclusion claims, each denied under a clause the ground truth
names, 94% clause recall. Across all thirty, coverage-outcome accuracy is 25/30; the
misses sit in the fraud and escalation buckets, where the labelled outcome depends on
signals this agent deliberately does not weigh.

## Repair cost table

`data/repair_costs.json` — parts and labor ranges for ~25 common damage types, used by the
damage assessment agent to turn a severity judgment into a dollar range.
