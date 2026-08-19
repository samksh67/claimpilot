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
app in `api/`, traced by `agents/tracing.py`, and scored end to end by
`evals/run_evals.py`. The Streamlit app in `ui/` puts a submission form, a live view of the
pipeline, and a reviewer's queue over all of it, and `Dockerfile` packages the whole thing
for Render or Hugging Face Spaces.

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
| Cache the embedding model | `python scripts/prefetch_model.py` |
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
ui/             Streamlit app (app.py screens, services.py pipeline, render.py reports)
data/           synthetic policies, repair cost table, seed claims
evals/          eval dataset (30 claims w/ ground truth) + run_evals.py
tests/
scripts/        build-time plumbing (prefetch_model.py)
Dockerfile      one image, two entry points (APP_MODE=ui | api)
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
the missing police report. CP-EVAL-001 approves, which is what its label says — it used to
escalate, and the reason it did is written up under [Confidence
calibration](#confidence-calibration) below.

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

## Streamlit app

```bash
streamlit run ui/app.py   # http://localhost:8501
```

Two tabs. **Submit a claim** is the claimant's side: description, policy number, dates,
vehicle, and photograph upload, with the eval set's thirty claims available as one-click
pre-fills so a demonstration runs a case whose right answer is already written down. Submit
it and the five agents fill in one at a time — each step opens as its agent finishes, with
that agent's actual output inside it: the coverage determination with its clause quotes, the
priced damage line items, the fraud signals with their point contributions, and finally the
decision with its justification and citations. **Review queue** is the adjuster's side: the
escalated claims, each showing the file the graph decided on, with approve/deny controls
that require a note.

Three decisions in it are worth stating.

**The UI runs the graph in-process instead of calling `POST /claims`.** The API answers once,
when the whole pipeline is finished, which is right for a programmatic caller and wrong for a
screen meant to show the agents working. `graph.stream()` hands back each node's writes as
they happen. Both front doors sit on the same graph, the same tracing, and the same SQLite
store, so a claim escalated from the form appears in the API's review queue and the other way
round — `ui/services.py` is the whole of the coupling, and it is about eighty lines.

**A claim can be run with no photographs at all.** Captions are a first-class input: type one
line per photograph and each caption gets a placeholder path, which is exactly how the eval
set works and how the damage agent already degrades when an image is missing or unreadable.
Uploads are written to `data/uploads/` because the damage agent reads photographs from the
filesystem in every other entry point too, and growing a second in-memory path just for the
browser would have meant two code paths to keep honest.

**The pipeline strip is redrawn, not patched.** Five redraws a run is nothing, and one
drawing function means a run reloaded from session state looks exactly like the run that was
watched live. `services.node_ran` reconstructs which nodes ran from the final state, so
nothing has to be kept between reruns beyond the state itself.

The sidebar reports whether the deployment can actually run a claim — key present, clauses
indexed — and states the three escalation thresholds it is enforcing, read from `config.py`
rather than restated on screen.

## Deployment

`Dockerfile` builds one image with two entry points, chosen by `APP_MODE`: `ui` (the
default) runs Streamlit, `api` runs uvicorn. The policy index is built **into the image** by
`python policy_store.py --reset` at build time, which also bakes in Chroma's embedding model
— so a cold container starts with the RAG index warm and never downloads a model at runtime.
The image runs as uid 1000 and owns `/app`, which Hugging Face Spaces requires and which
SQLite and the upload directory need in any case.

The step before it, `python scripts/prefetch_model.py`, exists because of how the first build
of this image failed. Chroma downloads all-MiniLM-L6-v2 lazily, the first time anything is
embedded, using an `httpx.stream` with no retry budget: one slow chunk of an 80 MB archive
raised `ReadTimeout` and took the whole ingestion — and the build — down with it. The script
fetches the same archive to the same cache path with retries and a checksum check, so
ingestion finds it already there. It reads the URL and digest off the installed Chroma rather
than restating them, so a Chroma upgrade that moves the model fails loudly at build time
instead of silently fetching the wrong thing. It is worth running locally too, for the same
reason, before the first `python policy_store.py`.

```bash
docker build -t claimpilot .
docker run -p 7860:7860 -e ANTHROPIC_API_KEY=sk-ant-… claimpilot            # UI
docker run -p 8000:8000 -e PORT=8000 -e APP_MODE=api -e ANTHROPIC_API_KEY=… claimpilot
```

**Nothing secret is in the image.** `.env` is in `.dockerignore`; keys arrive as environment
variables set by the platform.

**State is ephemeral unless you attach a disk.** `data/claimpilot.db` holds the claims
history and the review queue, and a container filesystem does not survive a redeploy or a
free-tier sleep. For a demo that is fine — the queue refills the moment you submit a claim
that escalates. To keep it, mount a disk and point `CLAIMPILOT_DB_PATH` at it.

### Render

1. Push the repo to GitHub.
2. **New → Web Service**, connect the repo, choose **Docker** as the runtime. Render reads
   the `Dockerfile` at the repo root; leave the build and start commands empty.
3. Instance type: **Starter** ($7/mo) or above. The free tier's 512 MB is tight for
   ChromaDB plus Streamlit and sleeps after fifteen minutes of inactivity.
4. **Environment → Add Environment Variable**:
   - `ANTHROPIC_API_KEY` — your key (mark it secret).
   - `CLAIMPILOT_TRACING` — `json`, or `langfuse` with `LANGFUSE_PUBLIC_KEY`,
     `LANGFUSE_SECRET_KEY`, and `LANGFUSE_HOST` alongside it.
   - Leave `PORT` alone. Render sets it, and the container's start command expands it.
5. **Health Check Path**: `/_stcore/health` (Streamlit's own endpoint; use `/health` if you
   are deploying with `APP_MODE=api`).
6. Optional, for a queue that survives redeploys: **Disks → Add Disk**, mount path `/data`
   (**not** `/app/data` — a mount there would shadow the image's baked-in Chroma index),
   1 GB, then set `CLAIMPILOT_DB_PATH=/data/claimpilot.db`.
7. **Create Web Service**. The first build takes 5–10 minutes, most of it installing
   ChromaDB and downloading the embedding model.
8. To deploy the API as well, create a second Web Service from the same repo with
   `APP_MODE=api` and health check path `/health`.

### Hugging Face Spaces

1. **New Space** → SDK **Docker** → blank template. Name it, set visibility, hardware
   **CPU basic** is enough.
2. Put a Space header at the very top of `README.md` before pushing. A Space reads its
   configuration from this front matter, and the push overwrites the README the Space was
   created with:

   ```yaml
   ---
   title: ClaimPilot
   emoji: 🚗
   colorFrom: blue
   colorTo: gray
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

3. Push the repo to the Space's git remote:

   ```bash
   git remote add space https://huggingface.co/spaces/<user>/<space-name>
   git push space main
   ```

4. **Settings → Variables and secrets → New secret**: `ANTHROPIC_API_KEY`. Add
   `CLAIMPILOT_TRACING` (and the Langfuse keys, as secrets) the same way if you want tracing.
   Secrets are environment variables in the running container, which is exactly where
   `config.py` looks for them.
5. Nothing else to configure: Spaces publishes port 7860, which is this image's default, and
   runs the container as uid 1000, which is the user the `Dockerfile` creates.
6. The build log is under the **Logs** tab. First build is 5–10 minutes.

Spaces storage is ephemeral on the free tier and the Space sleeps after 48 hours idle; the
review queue empties with it. Persistent storage is a paid add-on — mount it and set
`CLAIMPILOT_DB_PATH` to a path on it if the queue needs to survive.

**Whichever platform**: the sidebar tells you whether it worked. A missing key or an empty
policy index shows as a red "Not ready to run claims" with the exact thing to fix, instead of
failing when someone submits the first claim.

## Eval harness

`evals/run_evals.py` runs all thirty labelled claims through the whole graph and scores
them.

```bash
python evals/run_evals.py                      # all 30, four at a time
python evals/run_evals.py --failures           # print the reasoning behind each miss
python evals/run_evals.py --json results.json  # every case's row, for diffing runs
python evals/run_evals.py --ids CP-EVAL-003 --workers 1
```

Every case runs in isolation: its own in-memory claims history, seeded with only that
case's priors, and nothing a run decides is written back. The live pipeline does the
opposite — a decided claim joins the history and the next claim's duplicate check can see
it — but carrying that into the eval would make a score depend on the order the cases
happened to run in.

Decision accuracy is the headline, and on its own it hides the failure that matters, so the
table also carries **unsafe approvals**: claims auto-approved that the label says should
have been denied or sent to a human. That is the number to read first, a non-zero value
exits non-zero, and it has stayed at 0 through every run so far.

### Confidence calibration

The first full sweep scored **46.7%**, and every single one of the fifteen clean approvals
escalated. The traces said why, and it was not a coverage problem — coverage was 90%
correct. Three things were wrong, and the eval harness plus the JSON traces are what made
them findable:

1. **Nothing could clear the confidence floor.** `compute_confidence` took a minimum across
   the policy, damage, and fraud agents, and two of those three reported a confidence that
   never cleared 0.75 on any claim in the set — the damage agent sat at 0.45–0.65, the
   fraud agent at 0.35–0.60, on clean and fraudulent claims alike, while the policy agent
   ranged 0.30–0.98 and discriminated properly. A floor that fires on everything is not a
   floor. Three separate causes, three separate fixes: the damage agent's report confidence
   is now the *cost-weighted* mean of its per-line confidences, so doubt about a $300
   taillight costs a fifth of the confidence on a $1,600 claim rather than all of it; its
   tool schema had been telling the model to go "below 0.5 when you are working from
   captions alone" while the system prompt told it the opposite, and now both say the same
   thing; and the fraud agent's self-reported confidence is out of the minimum altogether,
   because it answers "how sure am I nothing is hidden", a negative that nothing settles.
   The fraud dimension still reaches the decision through its risk score and through a new
   `consistency_pass_ran` flag, so a fraud pass that could not run still escalates — as a
   stated fact rather than as a low number indistinguishable from a healthy run's.
2. **Overlapping repair lines were billed twice.** Asked to price hail, the appraisal pass
   returned `hail_damage_multi_panel` and then, having correctly noticed which panels were
   dimpled, added `hood_dent_pdr` and `roof_panel_damage` on top — the roof line being a
   *replacement* priced for rollover crush. A $1,500 hail claim came out at $7,292 and
   escalated on a payout ceiling it had no business reaching. The cost table now records
   what each aggregate row already includes (`supersedes`), the catalogue shows it, and
   pricing drops the duplicates.
3. **The tool schemas and the parsers disagreed.** Every internal model is strict, but no
   tool schema said `additionalProperties: false`, so the fraud pass kept inventing a
   `strength_note` field, failing validation, and burning a retry — twice in a row means a
   degraded report and an escalation nobody asked for.

After the fixes, the same thirty claims:

| metric              | before    | after      |
| ------------------- | --------- | ---------- |
| decision accuracy   | 46.7%     | **80.0%**  |
| coverage accuracy   | 90.0%     | 93.3%      |
| clean approvals     | 0 / 15    | **10 / 15**|
| payout in band      | 11 / 30   | 14 / 30    |
| fraud precision     | 100%      | 100%       |
| fraud recall        | 100%      | 60%        |
| unsafe approvals    | 0         | **0**      |

Denials and escalations are 5/5 and 5/5. The remaining decision misses are five clean
approvals and CP-EVAL-028, and they are no longer confidence failures — the bottleneck has
moved to the **size** of the estimate. Three (CP-EVAL-003, -008, -024) are held at a
healthy 0.75–0.82 confidence and escalate only because the estimate lands past the $5,000
ceiling, at 1.4×–2.4× the labelled band; two sit at 0.70 and 0.73, just under the floor.
Repair-cost estimation is the open problem now, and it is noisy in both directions —
CP-EVAL-019 comes in at a third of its band rather than double it. That work also exposed
a duplicate-line bug, since fixed: the appraisal listed `door_dent_pdr` twice for one
dented door and the estimate paid for both, so a repeated catalogue id is now merged onto
a single line.

**Fraud recall is the one metric that went backwards, and it is worth reading carefully.**
Both misses trace to the same mechanical fault rather than to any change in scoring: the
appraisal model keeps inventing fields the tool schema does not declare — `strength_note`,
`detail_confidence`, `detail2` — or returning `signals` as a JSON string instead of a list.
`additionalProperties: false` reduced that but has not stopped it. Each malformed answer
costs an attempt, and the retry *re-rolls* the assessment rather than repairing it, so a
validation failure quietly costs signal coverage: on CP-EVAL-020 the rejected first attempt
had the better signal set, and both attempts failed, dropping the score from 66 to 28.

Neither miss changed a decision. CP-EVAL-020 still escalated — on the `consistency_pass_ran`
flag from item 1, which is exactly the case it was added for: the fraud pass failed, said
so, and the claim went to a human instead of being settled on a score that answered a
smaller question than the one asked. CP-EVAL-028 reached the same denial it reached before,
on a coverage reading, where the fraud score never enters the decision at all.

## Tracing

Every LLM call and every graph node is traced. `agents/llm.py` funnels all five agents
through one `call_tool`, so tracing has a single insertion point rather than five.

`agents/tracing.py` writes structured JSON to `logs/<run_id>.jsonl` always, and sends the
same spans to Langfuse when `CLAIMPILOT_TRACING=langfuse` and the credentials work. The two
are not alternatives: the JSON log is the fallback the brief asks for *and* the local
record the eval harness reads back to total up what a claim cost and to explain a miss.
Langfuse degrades to JSON alone, with the reason logged, when the package is missing, the
keys are absent or still the `.env.example` placeholders, or the auth check fails —
tracing never takes a run down with it.

Three nested spans make a trace: `trace_run` wraps a claim, `trace_node` wraps a LangGraph
node, `trace_llm_call` wraps one forced tool call. Photographs are never written to a
trace; a base64 image block is replaced by a note of its size.

```
generation  intake                   3742ms in=1905 out=405
  node      intake                   5620ms
generation  policy_verification      8599ms in=11723 out=809
  node      policy_verification     12610ms
...
run         claim_run               43057ms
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
