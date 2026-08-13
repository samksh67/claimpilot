# ClaimPilot

Agentic auto insurance claims processing. Five agents wired as a LangGraph state graph:
intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication,
with human-in-the-loop escalation.

All data in this repo is **synthetic**. No real people, policies, vehicles, or addresses.

## Status

Agent logic lands chunk by chunk. Built so far: the policy clause index
(`policy_store.py`), the intake agent (`agents/intake.py`), the policy verification agent
(`agents/policy_verification.py`), and the damage assessment agent
(`agents/damage_assessment.py`) with its pricing layer (`repair_costs.py`). Fraud signals
and adjudication are still stubs, and `graph.py` does not wire anything up yet.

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
| Damage agent evals| `python evals/run_damage_check.py`  |
| Build policy index| `python policy_store.py`            |
| Inspect cost table| `python repair_costs.py`            |

## Layout

```
agents/         one module per agent
graph.py        LangGraph wiring + routing logic
schemas.py      Pydantic models shared across nodes
policy_store.py clause-level chunking + the ChromaDB policy index
repair_costs.py typed access to the repair cost table + the estimate arithmetic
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

## Damage assessment agent

`agents/damage_assessment.py` sends the claim photographs to Claude and asks one thing:
which of the cost table's damage types can you see, and how bad is each one. It is never
asked for a price. Every dollar figure is computed in `repair_costs.py`, so an estimate
walks back to a row of a table a human wrote — and a damage type the model invents
resolves to nothing, is dropped, and costs the report confidence, exactly as an invented
clause number does in the policy agent.

Evidence degrades in three steps and the report says which one it stood on:

| Evidence                        | Basis              | Severity        |
| ------------------------------- | ------------------ | --------------- |
| Image files read and sent       | `photos`           | a real band     |
| Captions standing in for photos | `description_only` | a real band     |
| No readable image, no caption   | `description_only` | **`unverified`** |

`unverified` is the no-photo case, and it is not a quiet default: the report caps its own
confidence below the automation floor, sets `requires_human_review`, and says why. The
provisional estimate survives underneath it, because that is what the human review starts
from. Files are identified by their magic bytes rather than their extension, so the HEIC a
phone named `photo.jpg` is reported as the specific problem it is instead of a silent API
rejection.

Total loss is decided in Python, not by the model — the model never sees the vehicle's
value. The comparison uses the **low** end of the estimate: summing the high ends of six
lines describes a repair in which everything goes wrong at once, and totalling cars on
that basis would be wrong more often than right. An estimate whose midpoint clears the
threshold but whose low end does not is escalated as exactly what it is — a question for
a teardown.

```bash
python evals/run_damage_check.py --photos front.jpg side.jpg wheel.jpg  # real images
python evals/run_damage_check.py --ids CP-EVAL-006                      # one eval claim, in full
python evals/run_damage_check.py                                        # all thirty, scored
```

Latest run on a sample of eval claims: severity 3/3, including CP-EVAL-006 totalled on
cost (a $14,163 estimate against a $14,200 car) and CP-EVAL-027 held at `severe` with the
straddle escalated. Those claims carry captions rather than image files, so the agent
reports 0.45–0.55 confidence on them — honest, and below the automation floor, which is a
question for the adjudicator chunk rather than something to prompt away.

## Repair cost table

`data/repair_costs.json` — parts and labor ranges for 35 common damage types, loaded and
validated by `repair_costs.py`. Each row states the severities it can appear at, and the
observed severity selects a slice of the row's range rather than quoting the whole span:
`structural_frame_rail_damage` runs $2,400–$11,000 across two bands, so a `severe`
finding prices at $2,400–$6,700 and a `total-loss` one at $6,700–$11,000. The five rows
that can reach total-loss severity — structural, both airbag deployments, roof crush, and
flood — always send the claim to a human whatever the estimate comes to.

The table's vehicle-class, parts-grade, and region multipliers are implemented and tested,
but the agent prices at the table's stated baseline (a mainstream car, aftermarket parts, a
mid-cost metro), which is the basis its `typical_total_usd` figures and the eval ground
truth are written on.
