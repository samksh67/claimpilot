# ClaimPilot

Agentic auto insurance claims processing. Five agents wired as a LangGraph state graph:
intake → policy verification (RAG) → damage assessment (vision) → fraud signals → adjudication,
with human-in-the-loop escalation.

All data in this repo is **synthetic**. No real people, policies, vehicles, or addresses.

## Status

Agent logic lands chunk by chunk. All five agents are built and wired: the policy clause
index (`policy_store.py`), intake (`agents/intake.py`), policy verification
(`agents/policy_verification.py`), damage assessment (`agents/damage_assessment.py`) with
its pricing layer (`repair_costs.py`), fraud signals (`agents/fraud_signal.py`), and
adjudication (`agents/adjudicator.py`), running as a LangGraph state graph in `graph.py`
over a SQLite claims history and review queue (`claims_history.py`), served by the FastAPI
app in `api/`. Still to come: the Streamlit UI and the full eval harness in
`evals/run_evals.py`.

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
| Watch a run node-by-node | `python evals/run_graph_demo.py` |
| Wire Kaggle photos| `python evals/wire_photos.py`       |
| Build policy index| `python policy_store.py`            |
| Inspect cost table| `python repair_costs.py`            |

## Layout

```
agents/         one module per agent
graph.py        LangGraph wiring + routing logic
schemas.py      Pydantic models shared across nodes
policy_store.py clause-level chunking + the ChromaDB policy index
repair_costs.py typed access to the repair cost table + the estimate arithmetic
claims_history.py SQLite claims history + the human review queue
config.py       settings from .env, plus the adjudication thresholds
api/            FastAPI app (main.py routes, models.py wire schemas)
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

`inconsistencies_with_description` is an **exception list, not a checklist**, and saying so
took two tries. Asked to record conflicts "completely", the agent filed entries ending "this
is consistent, not a conflict" and flagged a claimant for describing *less* damage than the
appraiser found — a policyholder names what they noticed, and finding the bent reinforcement
bar behind the bumper they called cracked is the appraiser doing their job. The field now
names those two non-conflicts explicitly, says an empty list is the ordinary answer, and
gives a test to apply before writing an entry: would an adjuster reading only this sentence
have a question for the claimant? Across three repeats each, CP-EVAL-001 now returns an
empty list and CP-EVAL-004 still catches its rear-end-versus-front-damage conflict.

Total loss is decided in Python, not by the model — the model never sees the vehicle's
value. The comparison uses the **low** end of the estimate: summing the high ends of six
lines describes a repair in which everything goes wrong at once, and totalling cars on
that basis would be wrong more often than right. An estimate whose midpoint clears the
threshold but whose low end does not is escalated as exactly what it is — a question for
a teardown.

```bash
python evals/wire_photos.py                                             # Kaggle images -> data/photos/
python evals/run_damage_check.py --photos front.jpg side.jpg wheel.jpg  # real images
python evals/run_damage_check.py --ids CP-EVAL-006                      # one eval claim, in full
python evals/run_damage_check.py                                        # all thirty, scored
```

### Real photographs vs captions

`evals/wire_photos.py` maps nine images from the Coco Car Damage Detection set onto the
nine eval claims whose narratives they actually fit, matched by area, mechanism, and rough
severity. It covers only nine because that set annotates five body parts and has no hail,
glass, flood, bent wheels, or catalytic converters — which is most of the eval set — and
because claims whose severity rests on evidence one photograph cannot carry (CP-EVAL-006's
airbags, CP-EVAL-018's water line) are better left on captions than given an image that
would understate them.

**Severity did not move: 9/9 both ways.** The captions were written to describe each loss
precisely, so they are a strong baseline with no headroom above them. What moved was
confidence — a mean of **0.49 → 0.58 on the nine**, against **0.51 → 0.50** on the claims
that were left alone. That differential is the honest measure of what the photographs
bought, and it is not enough: 0.58 is still below the 0.75 automation floor, so none of
these claims would settle without a human. Eight of the nine assess on `photos_partial`,
one real image alongside caption slots, and the agent discounts what it could not look at.
Clearing the floor would need whole photo sets per claim, which this dataset cannot supply
— its images are one per incident, and two photographs of one claim have to show one car.

Two things not to read off the totals. The eval's run-to-run variance is **±3 claims** on
severity — the seventeen untouched claims moved 71% → 82% between the two runs without
anything changing about them — so any comparison smaller than that is noise. And the run
with photographs is **27/30**: CP-EVAL-027, -028 and -030 failed on an API billing error,
not a model error, and want re-running.

Where photographs did clearly earn their place is the fraud cases. CP-EVAL-020's
pre-existing-damage signal used to rest on a caption asserting rust; it now rests on a
photograph of a rusted wheel arch, and the agent finds it there. CP-EVAL-004's rear-end
narrative is now contradicted by a real front-end photograph rather than by a caption
saying so.

Latest run on a sample of eval claims: severity 3/3, including CP-EVAL-006 totalled on
cost (a $14,163 estimate against a $14,200 car) and CP-EVAL-027 held at `severe` with the
straddle escalated. Those claims carry captions rather than image files, so the agent
reports 0.45–0.55 confidence on them — honest, and below the automation floor, which is a
question for the adjudicator chunk rather than something to prompt away.

## Fraud signal agent

`agents/fraud_signal.py` is a rule-plus-LLM hybrid producing a 0–100 score with the named
signals behind it. Python owns anything that is arithmetic on dates, money, or claim
history — inception proximity, mid-term coverage additions, duplicate claims, late notice,
a missing police report the form requires. Claude owns anything that needs someone to read
a narrative next to a set of photographs — rust in a fresh break, delivery bags in the
boot on a trip described as personal.

**Scoring is Python's alone.** Each signal code carries a weight and each signal a
strength, and points are weight × strength. A model convinced everything is fraud can only
raise the score as far as the table allows, and a reader can reconstruct any score from the
signal list by hand. The heaviest single indicator at full strength sits at the escalation
threshold and not past it — every policy form says these indicators "do not establish fraud
on their own", so it takes two to send a file to a human. A test asserts that property
directly.

Each signal cites the enhanced-review clause of the governing form (`§10.3.1` on Standard,
`§15.3.8` on Legacy Plus), fetched from the policy index so the quote is the document's.
The agent has no verdict field at all: it scores, it never denies.

The line between the two halves is drawn at *reading*, not at importance. The damage
agent's conflict list is free text, so the rule that reads it stops at a floor — "the
appraiser wrote something here" — and the model decides whether any of it is material. That
is not a theoretical concern: on a live CP-EVAL-001 run the appraiser filed two entries,
one of which ended "no conflict there", and an earlier version of the rule counted the
entries and scored a clean claim at full weight. Both ends were fixed — the damage agent's
prompt no longer treats the conflict list as a checklist of everything it compared (see
below) — and the two together take that claim to zero.

## Adjudicator and the graph

`agents/adjudicator.py` computes the decision, the payout, the confidence, and every
escalation reason in Python, then asks Claude to write the justification the policyholder
reads. The routing rule is an `if` and not a prompt — confidence < 0.75, payout > $5,000,
or fraud score > 40 sends the claim to a human — because a threshold a model can talk
itself past is not a threshold.

Two asymmetries are deliberate. **The escalation triggers guard payment, not paperwork**: a
denial pays nothing, so a large estimate or a fraud score does not turn a clean denial into
an escalation, though low confidence still does, because a wrong denial is the expensive
mistake. **Confidence rests only on the evidence the decision used**: a denial is scored on
the coverage determination alone, a payment on the weakest of coverage, damage, and fraud.

`graph.py` wires the five agents with two off-ramps — an incomplete intake stops and asks
the claimant a question, and an escalated decision lands in the SQLite review queue. The
pipeline is sequential rather than parallel for a contractual reason: the damage agent
tests its estimate against the *governing form's* total-loss threshold, 70% on Premium and
Legacy Plus and 75% on the others, and it learns that from the policy check.

```bash
python evals/run_graph_demo.py               # CP-EVAL-001 and CP-EVAL-004, state at every node
python evals/run_graph_demo.py --ids CP-EVAL-013
```

Latest run: CP-EVAL-004 escalated with a fraud score of 70, firing both indicators its
ground truth names (`§10.3.2` mechanism-versus-damage, `§10.3.1` inception proximity) plus
the missing police report. CP-EVAL-001 also escalated where the label says approve — the
Kaggle photographs are not in the repo, so the damage agent worked from captions, capped
its confidence at 0.55, and the confidence floor did exactly what it is there for.

## Claims store and the API

`claims_history.py` is two SQLite tables and no opinions. **`claims`** holds every claim
that reached a decision, which is what the fraud agent's duplicate check reads — "two or
more claims within twelve months sharing substantially similar facts, damage patterns, or
repair facilities" is an indicator on all four policy forms and cannot be evaluated from
the submission in front of you. **`review_queue`** holds the escalated ones, with the whole
`Decision` stored as JSON so the reviewer opens the file the graph actually decided on.

A human's verdict moves both rows at once. The graph's decision is never overwritten — it
is the evidence the reviewer was shown — so the approve/deny, the note, and the amount the
claim closed on are recorded beside it, and the claim's own history row is restated to
match. Skipping that second half would leave the next claim's duplicate check reading a
payout the adjuster overruled. Resolving twice is a 409 rather than a silent overwrite: the
first reviewer's reasoning is part of the file. The transition itself lives in
`ReviewQueueItem.resolve`, so "a resolution carries a verdict, a payout, and a timestamp"
is enforced by the schema rather than by whichever caller remembered to set all three.

`api/main.py` puts five routes over that:

| Route                                | What it does                                            |
| ------------------------------------ | ------------------------------------------------------- |
| `POST /claims`                       | Runs the whole graph; returns every agent's output       |
| `GET /review-queue`                  | Claims awaiting a human, oldest first (`?status=` filters) |
| `GET /review-queue/{claim_id}`       | One queue entry, with the decision the graph made        |
| `POST /review-queue/{claim_id}/resolve` | A human's approve/deny plus a note; finalizes the claim |
| `GET /health`                        | Liveness and queue depth                                 |

An escalated claim is in the queue by the time `POST /claims` responds — the graph puts it
there, not the caller. An incomplete intake comes back as a **200 with follow-up questions**
rather than a 4xx: the claimant left something out and is being asked for it, which is not a
client error. The reviewer's note is required, because an escalation is the system saying it
could not decide safely and the record of why a person decided otherwise is the most
valuable thing in the file.

Everything external — the database, the Anthropic client, the Chroma collection — arrives
through a FastAPI dependency and is built on first use, not at import. That is why
`tests/test_api.py` can drive the real routes and the real graph against an in-memory store
and a scripted model, and why `GET /health` works on a machine that has never been given an
API key.

```bash
uvicorn api.main:app --reload   # docs at http://127.0.0.1:8000/docs
```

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
