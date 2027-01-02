# NEAT-AI-Ockham

[![NEAT-AI-Ockham social preview](https://raw.githubusercontent.com/stSoftwareAU/NEAT-AI/Develop/docs/brand/social-previews/neat-ai-ockham.png)](https://github.com/stSoftwareAU/NEAT-AI/blob/Develop/docs/brand/social-previews/neat-ai-ockham.png)

> **Every neuron must earn its keep — prune freely, trust only the scorer.** 🪒🧠

NEAT-AI-Ockham is an isolated experimental Rust optimiser for already-fit
[NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) creatures.

It asks a deliberately simple question:

> **Can an already highly evolved creature become fitter by removing structure
> that no longer earns the cost of keeping it?**

Ockham does not replace ordinary NEAT evolution and it does not redesign a
network from scratch. It starts from a known-good creature, removes or simplifies
small pieces of structure, and lets the existing
[NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer) decide whether the
result is actually better.

The central hypothesis is cumulative: **many individually tiny, scorer-verified
pruning wins may compound into a material improvement**.

## Current state

Ockham is now an implemented experimental optimiser rather than a project plan.
The current Rust implementation includes:

- immutable loading and validation of a forward-only incumbent;
- authoritative full-corpus baseline scoring through `NEAT-AI-scorer`;
- sampled hidden-neuron and input activation statistics;
- mean-activation neuron ablation with downstream bias compensation;
- recursive removal/folding of newly redundant structure;
- exact, cost-aware `IDENTITY` neuron collapse;
- single-synapse ablation with bias compensation, screened, scored and accepted
  as its own candidate kind: a cut that removes **one edge and no hidden
  neuron** — 0.1 growth units — is accepted on the full-corpus scorer alone
  (#138), and the journal, `report`, the bundle plans and the candidate-log
  tally all account for it;
- a **bare synapse deletion** (#309) as a second, uncompensated candidate for
  each eligible pair, with no bias fold, scored and accepted on its own;
- corpus-seeded, hash-keyed sweeps over every visit — hidden neurons and
  synapses alike; the seed is derived from the training corpus unless `--seed`
  is given, and the exploration order of each visit depends only on the seed
  and its own key;
- default batches of 100 candidates screened on a 5% scorer sample;
- full-corpus scoring of every sampled winner plus grouped pruning bundles —
  combination plans built over **every** winner, not one nested prefix chain;
- confirmed-but-unapplied winners remembered and re-bundled: within a run
  through an in-run pool, and across runs through the learnings cache;
- full cohorts sized to the wall clock, with what was dropped reported rather
  than silently trimmed;
- iterative acceptance of even tiny full-scorer local wins;
- a default 45-minute optimisation loop with append-only journalling;
- fresh re-entry comparison against a supplied current global champion;
- `population-candidate.json` only when Ockham wins that frontier comparison;
- a `report` command for cumulative pruning economics;
- GRQ-sampler `score` / `error` / `ockham` tags (🪒 prefix) preserved on write;
- `--max-full` to bound what a full-corpus cohort costs (it caps individual
  scoring only — it never shrinks a bundle);
- fleet learnings cache: combined replay of still-present known wins (full
  corpus), then skip fresh failures; a replay accept ends the search so the
  prune can check in, and the budget it leaves goes to screen coverage (#91);
- fleet screen coverage: every neuron a batch **visits** leaves a record in
  `screens/<host>.jsonl` — the candidates it scored, winners and losers alike,
  and the visits it could propose nothing for (#93) — so "which neurons have
  been checked" survives the run *and* a repacked corpus (#76), while a corpus
  that genuinely changed starts a fresh screening epoch (#100) that inherits
  every previous epoch's learnings as evidence — old winners replayed and
  re-scored, old failures eligible again (#101);
- a single coverage calculation over the **current** incumbent, counting every
  hidden neuron **and** every synapse visit (#137) — `sweep X/Y
  checked (Z% of epoch), N cut` — journalled at the end of each run and
  surfaced by `report`, and carried into the `ockham` check-in tag (the
  GRQ-sampler commit subject) in the compact `sweep X/Y (Z% of epoch <id>)`
  form whenever a learnings dir is configured;
- one snapshot behind every published figure (#171): the subject, the commit
  description, `coverage.txt` and `coverage.json` are all rendered from the
  coverage measured **after** the final accepted creature is selected, and the
  `snapshot:` line names the measurement and the creature it was taken over —
  see [One snapshot, four surfaces](#one-snapshot-four-surfaces);
- epoch-aware reporting throughout (#102): every percentage says what it is a
  percentage *of*, a finished sweep reads `sweep complete for this epoch`
  rather than as Ockham finishing, the short corpus id travels with the figure,
  and cumulative coverage across every epoch is reported on its own `history:`
  line — never folded into the current percentage;
- `coverage.txt` / `coverage.json` beside `best.json`: the multi-line screening
  coverage block GRQ pastes into the sampler commit description, plus the same
  figures machine-readably, extended with what the run screened, confirmed,
  applied and carried forward;
- repeated complete sweeps counted and reported (#140): `100% ever visited` is
  not `finished`, so each exhausted-sweep restart files a marker in
  `passes/<host>.jsonl` and the artefacts carry `passes:` / `visits:` lines and
  a `passes` object saying how many times the razor has been round the creature
  and which pass is in progress — beside the unique epoch percentage, never
  folded into it;
- every hidden neuron is a prune candidate: neuron tags are informational
  metadata that record where a neuron came from, and they confer no exemption
  from the razor (#63, #87);
- blocked visits broken down by **reason code** and attacked rather than
  counted (#103): the reason rides on the screen record, `coverage.txt`,
  `coverage.json`, the journal and `report` all count by it — `report` per
  screening epoch — and the dominant category, aggregate/typed structure the
  bias fold cannot express, is now proposable through
  [constant substitution](docs/blocked-reasons.md);
- named, reproducible candidate orderings with random as the measured control,
  plus the report measures needed to compare their discovery economics;
- normal Rust CI, security and quality gates.

The remaining work is experimental refinement: measure what works on mature
creatures and only then decide whether smarter pruning order or other dirty
tricks improve the rate of discovery. The ordering experiment is now wired for
that measurement — the random sweep is still the default and only benchmark
evidence may change it.

## Application scope

NEAT-AI and its public `NEAT-AI-*` subprojects are intentionally
**application-agnostic**.

They provide general neural-network evolution, inference, scoring and optimisation
techniques. Specific downstream applications belong outside these public
libraries. Keeping that boundary clear makes the public projects useful for many
different problem domains without coupling their design or documentation to one
particular use case.

## How Ockham works

```text
known-good creature
        │
        ├── immutable clone
        ├── full authoritative baseline score
        └── sampled hidden-neuron + input activation statistics
        │
        ▼
corpus-seeded, hash-keyed ordering of visits — hidden neurons and synapses (random control by default)
        │
        ▼
exact full-corpus feasibility scan (`--scan`) — one pass over cached
activations predicts a full-corpus Δscore for every eligible visit
        │
        ▼
every cut predicted at or above `--min-improvement`, best first
        │
        └── full-corpus scoring straight away — the sampled screen only ever
            sees the rest
        │
        ▼
~100 pruning candidates
        │
        ├── mean-activation bias compensation
        ├── single-synapse ablation with bias compensation
        ├── bare synapse deletion (no compensation)
        ├── mean-valued constant substitution where the fold cannot reach
        ├── exact deterministic cleanup where possible
        ├── cascading dead-structure removal
        └── NEAT-AI-core creature.validate()
        │
        ▼
NEAT-AI-scorer on ~5% sample
        │
        ▼
every apparent winner
        │
        ├── full-corpus individual candidates
        └── grouped/prefix combinations
        │
        ▼
full-corpus NEAT-AI-scorer vs current Ockham incumbent
        │
        ├── no local improvement → continue sweep
        └── local improvement    → new Ockham incumbent
                                     │
                                     ├── keep even a tiny verified win
                                     ├── rescan activation statistics
                                     └── restart on the new topology
```

At re-entry time, Ockham's best can optionally be compared with the **latest
external/global champion** in a fresh same-call full-corpus scorer comparison.
Only a genuine frontier win is emitted as population-ready.


## Exact feasibility scan

The screen samples; the scan computes. One pass over the whole corpus produces
a full-corpus predicted Δerror for **every** eligible visit — every
single-synapse cut and every hidden-neuron ablation — and converts it to a
predicted Δscore with the scorer's own formula
(`1 - error - complexityPenalty - versionPenalty`, shared from
`neat_core::score`). The sampled screen and the full-corpus scorer keep their
authority unchanged: the scan only proposes and ranks; the scorer alone
accepts.

How it works:

1. The incumbent is compiled once through `neat_core::compile_creature`, and
   the exact forward-pass layout is read back — per-neuron squash, bias and
   synapse span, per-synapse source, weight and role, in the order the
   compiled forward pass walks them.
2. The incumbent's activations are cached for one block of records (one f32
   per neuron per record; the block is sized by `--scan-block-records`, the
   default of 8192 records is about 350 MB on the production creature).
3. Each cut is modelled the way Ockham applies it: an edge removal folds
   `w·μ` into an ordinary target's bias and drops the term at an aggregate
   target; a constant substitution keeps the edge with the source replaced by
   its mean; an identity collapse changes no activation at all.
4. The perturbation propagates exactly, topologically, through only the
   neurons that changed — ordinary squashes recompute their weighted sum in
   compiled order, an `IF` re-selects its branch on `condition_sum > 0.0`
   exactly as the forward pass does, `MINIMUM`/`MAXIMUM` recompute over their
   inputs — and stops as soon as a change is exactly `0.0`.
5. The per-record error change is `neat_core::loss::mse_record` on the new
   outputs minus `neat_core::loss::mse_record` on the old ones, accumulated in
   f64. The complexity change is `neat_core::score::complexity_penalty` over
   the post-cut score components minus the incumbent's, under the growth cost
   inferred from the run's own authoritative baseline. The predicted Δscore
   combines the two under the shared formula.

Every visit the scan covers is filed as **checked** under a distinct
`estimated` state — never confused with `scored` — and every cut predicted at
or above `--min-improvement` goes to full-corpus scoring, best first. The
screen records and verdicts carry the `--scan-block-records` value the scan ran
with (`scanBlockRecords`), so fleet records stay attributable when GRQ rotates
the knob across runs. The
predictions are cached under `workspace/scan.v*.json`. A cached file is reused
by the next run over the same incumbent only when the creature, corpus, stats
sample, scorer cost and baseline complexity penalty all match.

A cut whose core prune leaves a hidden or constant source with no outward
edge is predicted (unless its build is skipped for time, below): core's cleanup then removes only dead structure, so
the output change is the direct cut's, and the scan takes the post-cut
complexity from the candidate core actually builds for the cut (built in
parallel). A cut that leaves a hidden target with no inward edge is predicted
the same way: core folds that target at the value it computes from no inward
edge (its squashed bias, after the cut's bias fold), which is the value the
propagator already gives it, so only the complexity is taken from core. If core
refuses the cut, proposes a different kind of candidate, folds any neuron other
than a target the cut strands, or rewrites an `IF` (a static flatten or a
restored role), the cut is unmodeled instead (`cascade_unmodeled` in the
cache); a core failure to score the built candidate fails the scan. Each build
is a whole-creature cleanup and they run before the first corpus record is
read, so they share a quarter of the time left to the run deadline: a build not
started by then leaves its cut unmodeled the same way. On a creature of the
production shape that bound is what keeps the scan inside the run
(`cargo run --release --example scan_cascade_bench`).

Cuts the scan does not predict are listed as unmodeled and left to the sampled
sweep: the refused builds above, the builds skipped for time, neurons with a
correlated-merge proposal, and neurons with no outgoing edge.

The scan fails loudly rather than estimating anything it cannot compute
exactly: an unsupported aggregate squash (`MEAN`, `HYPOT`, `HYPOTv2`, or any
future aggregate it does not model), a
recurrent creature, a scorer cost other than `MSE`/`RMSE`, or a scorer that
reports no cost at all ends the run with
a clear error. `--scan=false` runs the screen-only control. There is no
gradient anywhere in this path: `neat_core::derivative::apply_derivative`'s
zero for aggregates is never consulted. A scan that reaches the run deadline
or a cancel ends the run gracefully, as `timeout` or `cancelled`.

`MEAN` is no longer supported by the scan. NEAT-AI-core retired the `MEAN`
aggregate family-wide (NEAT-AI-core issue #975), so the scan implements only
the `IF`, `MINIMUM` and `MAXIMUM` aggregates, and a creature carrying a `MEAN`
neuron fails the scan as an unsupported squash.

Calibration is reported, never tuned away. Every cut the scan proposes and the
cohort full-scores is compared against its prediction in
`scan-calibration.jsonl` (predicted Δ, scored Δ, gap); a gap beyond 1e-7 is
warned about as a bug to fix. Previously full-scored single-synapse cuts in
the learnings cache are replayed against the predictions and reported as a
back-test (rows, mean/max gap, AUC) in the journal's `scan` record and the
run log.

## Two kinds of winning

Ockham deliberately distinguishes two different things.

### Local Ockham win

A candidate beats the current Ockham incumbent using the authoritative
full-corpus scorer.

That is enough to keep it and continue pruning from it. The improvement may be
very small; small verified wins are the stepping stones Ockham is trying to
accumulate.

### Population win

The final Ockham result beats the latest current global champion when re-entry is
attempted.

Normal evolution and other experiments may move the frontier while Ockham is
running, so beating the creature Ockham started from is not automatically enough
to re-enter the population.

Conceptually:

```text
Ockham cumulative gain = OckhamBest - OckhamOpeningParent
frontier movement       = LatestGlobalChampion - OckhamOpeningParent
population headroom     = OckhamBest - LatestGlobalChampion
```

Positive authoritative population headroom is required for re-entry.

## The Ockham rule

Ockham may **approximate when proposing a candidate**. It must never approximate
when judging one.

Removing a neuron by replacing its behaviour with its measured average activation
is deliberately approximate. Cascading dead-code removal, constant folding and
some `IDENTITY` simplifications can be mathematically exact. Neither distinction
makes a candidate trustworthy by itself.

**The scorer is the authority.**

A second rule matters just as much:

> **A tiny genuine local win is a stepping stone, not a failure.**

## Activation statistics

Before the sweep starts — and again after every accepted win — Ockham measures
each hidden neuron's post-activation mean, variance, mean absolute value and
range, and on the same pass each **input**'s. Those numbers feed the
[mean-activation ablation](#mean-activation-ablation) proposal, the
[synapse-source fold values](#synapse-source-fold-values) a single-synapse cut
folds, and the statistics-driven [candidate orderings](#candidate-ordering).

The two populations are kept apart. Ordering, feature vectors and merge
discovery read the **hidden** population alone, so an input is never an
ablation, ordering or merge candidate; input means are looked up separately and
exist only to value a synapse's source.

They only ever **propose**. Nothing here can accept a cut, so the scan does not
need full-corpus precision: on a 2.3M-record corpus an exhaustive scan spent
about six minutes of a 2700-second budget, while the extra precision it bought
sat far below the score movement the loop is chasing. Ockham therefore samples
the corpus (`--stats-sample-records`, default `100000`):

- the records are taken as evenly-spread contiguous blocks, one per stratum of
  the corpus, so a block is one sequential read and the skipped records cost
  neither IO nor inference;
- each block's position inside its stratum is drawn deterministically from the
  corpus identity, so the sample is reproducible for a given
  `(incumbent, corpus, sample spec)` — and periodic corpora do not alias with a
  fixed sampling phase;
- the scan stops early once every neuron's mean has a standard error under 1% of
  that neuron's own activation scale, so near-constant neurons are settled in
  the minimum sample;
- the workspace cache is keyed by the sample spec as well as the incumbent
  checksum and corpus identity, so a sampled scan can never be served a
  full-corpus cache entry, or the reverse.

```mermaid
flowchart LR
    C[("corpus<br/>N records")] --> P["sample plan<br/>blocks placed from corpus identity"]
    P -->|seek past the rest| R["sampled records"]
    R --> A["compiled forward pass<br/>+ f64 accumulators"]
    A --> Q{"every mean's<br/>standard error &lt; 1%<br/>of its scale?"}
    Q -->|no, records left| R
    Q -->|yes, or plan exhausted| S["activation statistics"]
    S --> O["candidate ordering"]
    S --> M["mean-activation ablation"]
```

`--stats-sample-records 0` restores the exhaustive full-corpus scan.

The sample weakens `min` / `max` most — they are extreme-value statistics — so
the `narrow-range` ordering signal is the noisiest of the four. That is
acceptable: an ordering only decides which neuron is tested sooner, and every
candidate still faces the sampled screen and the full authoritative scorer.

## Synapse-source fold values

Cutting a single synapse `i -> j` folds what its source contributed on average
into the target's bias, exactly as a neuron ablation does. One resolver answers
"what scalar does this source contribute", for every kind of source an edge can
have — so a prune candidate is not confined to the hidden-sourced edges the
scan happens to cover:

| Source | Value folded | How |
| --- | --- | --- |
| `hidden` | sampled mean post-activation | measured by the scan |
| `constant` | `squash(bias)` | computed exactly — no corpus is read at all |
| input | sampled mean of the `input-N` wire | measured by the same scan |
| `output`, unknown uuid | nothing — the edge is not proposed | — |

A constant needs no measurement: NEAT-AI-core rule 15 gives it no squash, so it
emits its bias and the fold value is exact rather than sampled.

The resolver fails closed. An aggregate squash, a non-finite value, a neuron
the scan never measured, or a uuid the incumbent does not carry yields no value
at all, so nothing a run did not measure is ever folded into a bias.

Failing closed is not failing to prune (Issue #199). No value means the request
reaches NEAT-AI-core carrying **no statistics**, not that the edge is left
alone: core runs every rewrite it can prove from the structure itself and names
the target that got nothing back on `uncompensated`, with the reason
`no-statistics`. The candidate is labelled `Approximate`, screened and scored
like every other, so an unmeasured edge is judged by the scorer rather than
recorded as blocked.

An `uncompensated` row on the telemetry detail carries `droppedMean` beside its
reason wherever a number proves one — the magnitude `weight x mean` of the term
the target lost, from the statistic Ockham measured or from the value the
creature's own structure fixes. A `no-statistics` row proves neither, so the
field is absent rather than `0`: a zero would read as "nothing was lost".

The resolver is the value side of the single-synapse cut: it is what supplies
the statistical hint `prune_edge` hands the shared engine. The sweep that walks a creature's edges and asks for
one is the [synapse visit pool](#synapse-visits) below.

## Synapse visits

`Sweep::order` is a permutation of **visits**, not of hidden neurons alone: it
holds every hidden-neuron UUID *and* one visit key per distinct synapse pair the
incumbent carries, plus a second [bare-deletion key](#bare-synapse-deletions)
for each eligible pair. The strategies in [candidate ordering](#candidate-ordering)
go on ranking hidden neurons on their feature vectors; the synapse keys are
ordered by `ordering::synapse_order` — [ranked edges](#ranked-edges) first, then
the rest ordered by `explore_key(seed, visit key)` — and interleaved into that
ranking at an even rate, so no ordering strategy needs a per-synapse feature
vector, and the same `(creature, statistics, seed)` reproduces the same mixed
order and the same `permutationIdentity`.

Under the random control (the default) the unbiased visits of both kinds — every
hidden neuron and every unranked synapse — form one stream ordered by
`explore_key` (Issue #316). The ranked edges take the synapse slots the even
interleave gives the head of the synapse list, and every other slot is filled
from that stream. Removing an unrelated neuron or edge therefore never
reorders two surviving unbiased visits, whatever their kinds.

No threshold decides which edges enter the pool. Every ordinary synapse is a
visit, whatever its weight or contribution, because the full-corpus scorer is
the sole acceptance gate — and a **typed** synapse is a visit too. Weight and
source range decide only the *order* of the ranked prefix (Issue #308), never
membership. It is walked
and it fails closed rather than being filtered out silently, because a blocked
visit is still coverage.

A visit key is `synapse`, the source UUID and the destination UUID, joined by
the ASCII UNIT SEPARATOR (`U+001F`). The separator is a control character
precisely so that no neuron UUID — `input-N`, `output-N`, a generated id — can
collide with a visit key or be mistaken for one by a keyed store. An eligible
pair also has a bare-deletion key, `synapse`, source, destination and the
literal `bare`, joined the same way (`sweep::bare_deletion_key`).

```mermaid
flowchart LR
    H["hidden UUIDs<br/>ranked by the ordering"] --> M["interleave<br/>even rate, order-preserving"]
    S["synapse visit keys<br/>ranked prefix, then explore-key order"] --> M
    M --> O["Sweep::order<br/>one permutation of every visit"]
    O -->|neuron visit| N["identity → merge →<br/>ablation → constant"]
    O -->|synapse visit| E["source value → core prune_synapse"]
    O -->|"bare-deletion visit"| B["core prune_synapse<br/>no statistic, no bias fold"]
    N --> C["candidate, or a skip with its blocked reason"]
    E --> C
    B --> C
```

A synapse visit resolves its
[source fold value](#synapse-source-fold-values) and calls `prune::prune_edge`,
which asks NEAT-AI-core to remove that `(from, to, role)` triple (Issue #182). A
source that resolves to nothing is **not** a refusal since Issue #199: the
request goes to core carrying no statistic, the edge is cut, and the target core
could not compensate is named `no-statistics` on an `Approximate` candidate the
scorer judges like any other. A refusal carries the reason core itself reported,
the visit files a skip and the walk advances, exactly as a neuron visit does. A
synapse candidate carries its `fromUuid`, `toUuid` and `weight` as provenance —
no other kind serialises those fields — and its `uuid` is the visit key, headed
as always by `members`.

The pool is walked in full, and the **records** are ready for it: a screen
record and a full-corpus verdict may both be keyed by a visit key, and every
still-present filter in the learnings cache matches a synapse key against the
creature's synapses (#136), and epoch coverage counts one (#137): a synapse
visit is in the denominator (one per pair, plus one bare-deletion visit per
eligible pair, both from `sweep::edge_visits`), so an edge the run has not reached reads as
honestly unchecked.

`Event::Start` still carries `synapse_visits_deferred`, beside the
`unchecked_first` and `old_corpus_first` fields that record the two post-hash
reorderings. Since #138 it is `0` on every run — nothing is dropped from the
walk — and a non-zero figure names a journal written before it.

### Ranked edges

Issue #308. A single-synapse cut costs about one synapse of complexity
(roughly `1e-8` of score), which a 1% sample cannot see, so the cuts most likely
to win are walked first. A **ranked edge** is defined once, by
`ordering::RankedEdges::product` (`ordering::ranked_edge_product` is its one-off
wrapper): a distinct pair that

- carries exactly one synapse, untyped;
- feeds a destination with a smooth squash (it parses, is not an aggregate, and
  is not a jump squash: Step, Bipolar, StdInverse, Exponential, LogSigmoid or
  Tan);
- sits in an incoming fan of at least 3, so at least 2 remain after the cut;
- has `|weight|` outside the closed band `[1e-6, 3e-6]`, which already lost on
  the full corpus; and
- has a source with an observed activation range (`stats::SourceRanges::get`: max −
  min for a measured hidden neuron or input wire, `0` for a constant).

Ranked edges sort by `|weight| × source range`, smallest first, ties broken by
visit key. A pair's [bare-deletion key](#bare-synapse-deletions) shares its
product, so on a ranked pair it sits immediately after its compensated key; on
any other pair it falls in the explore-key tail. Ranked edges take the first synapse slots of the even interleave with hidden
neurons. Under a ranking strategy every other pair follows them in the
remaining synapse slots, in explore-key order. Under the random control (the
default) every slot the ranked edges do not take, neuron or synapse, is filled
from one explore-key stream of hidden neurons and unranked edges (Issue #316),
so an unranked edge can come before a ranked one.

A ranked edge is treated differently at three points:

- **Its own batch.** In the search loop a batch in progress stops before a ranked
  edge (`Sweep::fill_batch_ranked_alone`), so it gets its own screen and its own
  full-corpus cohort. In the coverage tail, where nothing is full-scored,
  nothing is ranked: its batches are filled and screened as before, and each
  visit files its screen record. A replayed ranked edge is scored alone at the
  strictly-higher floor, one per cohort and outside the combined replay plans,
  so an accept below `--min-improvement` is cut again rather than filed as a
  failure, and an edge another one beat stays replayable for the next pass.
- **Screening.** The sample rejects it only when clearly worse: sampled Δ at or
  below `-margin`, where margin is the stage's reject margin, or
  `DEFAULT_SCREEN_REJECT_MARGIN` (`0.01`) on a stage with none (the fixed-rate
  single-stage control has none). Otherwise it is promoted whatever
  `--screen-threshold` says; if `--screen-threshold` is laxer, that applies.
- **Full scoring.** It is accepted only on a strictly higher full-corpus score
  (Δ > 0), not on `--min-improvement`, which every such win would fail. A ranked
  edge never joins a bundle, and a cohort whose winners are all ranked edges
  builds no bundles (the carried pool included), so one losing edge cannot hide
  the rest.

### Bare synapse deletions

Issue #309. Folding the source's mean into the target's bias is not bit-exact,
so a compensated cut whose complexity saving is about `1e-8` can lose on the
sampled screen, and because its visit key is just the pair, that loser verdict
retired the pair without the plain deletion ever being scored. Each **eligible**
pair therefore has a second visit key, `synapse␟from␟to␟bare`.

Its candidate (`prune::prune_edge_uncompensated`) is built by core: the request
to `prune_synapse` carries no statistic, so core takes its `no-statistics`
branch, leaves the target's bias unchanged, and still runs its cleanup fixed
point. It then passes `validate_creature`, and its `PruneDetail` names the
target under `uncompensated` with the reason `no-statistics` and the transform
as approximate. Ockham keeps no rewrite of its own for it. Core has no
dedicated uncompensated request, and a `constant` source is folded by core even
with no statistics, so a constant source is left to the compensated visit, which
is already exact for it; a result in which core did fold is refused. The
constant-source remainder is `blocked: stSoftwareAU/NEAT-AI-core#917`.

A pair is eligible (`ordering::EdgeShape::bare_deletable`) when

- it carries exactly one synapse, untyped (standard role), so `IF`-role and
  other typed edges are not eligible;
- the destination has a smooth squash (the `has_smooth_squash` rule ranked edges
  use: not an aggregate such as MINIMUM, MAXIMUM or IF, and not STEP, BIPOLAR or
  another discontinuous squash);
- the destination has at least three incoming synapses, so its fan stays at two
  or more and the last inward synapse is never deleted; and
- the source is an input neuron (never removed, whatever its fan-out) or a
  hidden neuron with at least two outgoing synapses, so the cut does not strand
  it and have cleanup remove it. A constant source is not eligible.

The compensated visit is unchanged and stays its own candidate. The two are
screened, scored and accepted separately: each key has its own screen record and
cached verdict, and a verdict filed for one never suppresses the other. An older
binary parses a bare key as no edge and filters it out of cache reads, so
mixed-version hosts are unaffected.

A ranked bare deletion is treated like any [ranked edge](#ranked-edges): the
lenient ranked screen, its own cohort, and acceptance on any strictly higher
paired full-corpus score. An unranked one keeps the ordinary screen threshold
and `--min-improvement` floor. Either is accepted only on its own full-corpus
score against the creature it was cut from.
A bare deletion, ranked or not, joins no bundle and no combined replay plan, so
no other cut in the same plan can carry it: it is scored as an individual and
accepted only on its own delta.

### Accepting a pure synapse win

A candidate that removes **one synapse and no hidden neuron** is accepted on the
full-corpus scorer alone (#138). Nothing in the accept path asks for a hidden
removal, a minimum growth-unit saving, or any threshold beyond the
`--min-improvement` the scorer comparison already applies (a [ranked
edge](#ranked-edges) needs only a strictly higher score); the sampled screen
stays a cheap pre-filter and the full-corpus scorer stays the sole acceptance
authority. `growth_units` is `hidden + synapses / 10`, so a lone edge is worth
**0.1 units** — small enough that any incidental minimum-saving gate would
silently discard every pure synapse win, which is exactly what the end-to-end
CLI test is there to catch.

The accept is accounted for everywhere a neuron accept is:

| surface | what an edge cut reports |
| --- | --- |
| cohort kind | `synapse`, beside `individual`, `group` and `bundle` |
| `Event::Cascade` | `kind: "synapse"`, with the estimated and actual hidden, synapse and growth-unit figures the estimate-vs-actual audit reads |
| `report` | `synapseAccepts`, `synapseCutsAccepted`, `synapseSynapsesRemoved`, `synapseHiddenRemoved` and `synapseGrowthUnitsRemoved`, and `growthUnitsSaved` reconciles with the opening and final structure |
| bundle plans | a batch of confirmed edge cuts is bundled as its own per-kind plan, exactly as the identity and ablation batches are |
| candidate log | a per-kind tally of proposals, accepts and logged rows — an edge names no hidden neuron, so it carries no feature vector and no training row, and the tally is where its proposals and accepts are said out loud rather than swallowed |

The cascade dry-run estimates an edge cut too, so the accept is audited against a
prediction rather than against zero: `estimate_cut` reads a synapse visit key,
cuts that edge and drains the same two cleanup rules, and predicts the refusal
for a typed edge or an aggregate fold target.

### Benchmark

```bash
cargo run --release --example synapse_sweep_bench
```

On a forest-heavy creature — 799 hidden neurons, 1606 synapses, a typed `IF`
gate every eighth tree and an aggregate collector every fifth — one full pass
over the pool reports (recorded with `MEAN` collectors; the bench now builds
`MAXIMUM` ones, since core retired `MEAN`):

| Figure | Value |
| --- | --- |
| pool | 2386 visits (799 neuron, 1587 synapse) |
| synapse proposals built and validated | 1587 |
| refused | 0 |
| removed per accepted proposal | 1.46 synapses, 0.32 neurons cascaded |
| cost | ~3.5ms per synapse visit, ~3.5ms per proposal built |

**Every** edge yields a candidate. The aggregate collectors and the typed gates
used to fail closed here — 458 refusals, 188 of them under the retired
`unsafe-topology` code — but since Issue #182 the shared NEAT-AI-core engine
rewrites both, so there is no topology the razor refuses to try (Issue #192);
the full-corpus scorer is the only thing that turns a candidate down. The
average proposal still takes more than the one synapse it asked for, because the
cleanup cascade takes the structure the cut stranded with it.

## Mean-activation ablation

For hidden neuron `i`, let its measured mean post-activation be `mean_i`. For each
supported ordinary downstream connection `i -> j` with weight `w_ij`, Ockham
proposes:

```text
bias_j' = bias_j + mean_i * w_ij
```

and removes neuron `i`.

This preserves the removed neuron's **average downstream contribution**, not its
record-by-record behaviour. It is therefore a proposal mechanism, not a proof of
equivalence.

Unsupported aggregate or typed-synapse semantics are skipped rather than guessed.

## Exact cleanup

After a proposed removal, Ockham repeatedly applies safe deterministic cleanup.

A hidden neuron with no outgoing synapses cannot affect an output and is removed.
This can recursively make upstream structure redundant.

A supported hidden neuron with no incoming synapses is constant. Its constant
output can be folded into downstream biases before removing it.

For a suitable `IDENTITY` neuron:

```text
y = bias_y + Σ(x_k * a_k)
```

with downstream weight `b`, Ockham can exactly replace it with:

```text
bias_z += bias_y * b
x_k -> z weight += a_k * b
```

Parallel synapses are merged. Automatic `IDENTITY` collapse is only attractive
when the resulting NEAT growth cost is lower.

Every completed structural candidate must pass NEAT-AI-core
`creature.validate()` before it reaches the scorer.

### The exact cleanup pre-pass

Exact compaction also runs **before** the first statistical screen, as a
canonicalisation pass over the incumbent (`--no-exact-cleanup` turns it off).
If we can prove the wood is dead, we do not buy an experiment to find out. 🪒

Ockham has no exact rewrite rules of its own. the pinned neat-core release
provides `compact_creature`, whose `compact_creature` in Safe mode is the one canonical compaction
engine (NEAT-AI-core#779). `canonicalise` in `ockham/src/canonical.rs` is an
adapter: it calls `compact_creature` with `feedback_loop = true` (the
conservative setting, which keeps backward synapses) repeatedly until core
reports a no-op — core folds one `IDENTITY` relay per call — and maps core's
recorded steps into the `exact-cleanup.json` report.

```mermaid
flowchart LR
    A[incumbent] --> B[core compact_creature<br/>Safe mode]
    B -->|changed| B
    B -->|no-op| C[compacted creature]
    C --> D{adoption guards}
    D -->|adopted| E[authoritative baseline<br/>second full score]
    D -->|rejected| F[original retained]
    E --> G[sampled screen · full scorer]
    F --> G
```

Rule names in the report and journal are core's camelCase names, for example
`identityChainFold`, `constantFold`, `zeroWeightPrune`, `cleanup`,
`complementBypass`, `constantIfCollapse`, `constantMerge`,
`parallelBridgeMerge` and `simplifyLargeWeights`. A removed synapse whose
removal core cannot attribute carries the rule `unattributed`. `collapseSkips`
is kept for schema stability but is always empty, because core reports no
declined rewrites.

The compacted creature is kept only if all three guards hold:

1. it passes `creature.validate()`;
2. its growth units do not rise;
3. its full-corpus score is scored successfully and is not lower than the
   original's.

Any drop, even one that comes only from floating-point rounding, retains the
original, and so does a failure to score the compacted creature. The report then says `changed: false`, records why in `rejected`, and
nothing is journalled.

"Exact" here means *algebraically* exact: the compacted creature computes the
same function term for term. It does not promise bit-identical `f32`
arithmetic — folding a bias and composing weights re-order floating-point
operations, so outputs agree to rounding rather than to the last bit, which is
why the score guard exists.

**Its scorer cost is one full score more than a run without the pass, and only
when the pass changed something.** (When the creature has an `IF` whose condition it
can check, the pass also streams the corpus once for the corpus-decided `IF`
step below: a forward pass per record, not a scorer call.) The original and the compacted creature are
each scored once; when the compacted creature is adopted, its score is the
authoritative baseline. There is no scorer call per rewrite, and nothing extra
when compaction changed nothing. What it removed is reported in `exact-cleanup.json`, as the first
`exactCleanup` record in `experiments.jsonl`, and in `ockham report` as
`exactCleanupHiddenRemoved` / `exactCleanupGrowthUnitsSaved`.

#### Corpus-decided `IF` branches (Issue #302)

After core's `compact_creature` canonicalisation, when the creature has an `IF`
whose every `condition` source is an input or an earlier neuron (and the corpus
has records), Ockham streams the training corpus once through the creature,
stopping early once no `IF` can still be decided. For each `IF` neuron it checks the sign of its
condition sum (the `f32` sum of weighted `condition` inputs; `> 0` takes the positive branch, anything else the
negative). When the sum keeps one sign on every record, with a margin for `f32`
rounding so a sum that comes within rounding of zero is never decided (nor is a
record whose `f32` product underflows or overflows, or whose terms could
overflow an `f32` partial sum, since the rounding bound does not hold there), Ockham
hands the `IF` and its branch to NEAT-AI-core's `flatten_corpus_decided_ifs`
(core v0.30.1, NEAT-AI-core#898). Core flattens the `IF` to the branch that
fires and removes the untaken branch and whatever only fed it; Ockham only
supplies the proof. Core's own cleanup cannot see the corpus, so it treats an
observation as varying. An `IF` whose condition reads a neuron later in the
creature's order (a back edge, read from the previous tick) is never decided.
An `IF` that core refuses to flatten because it would break frozen topology
(Issue #328) is left in place and named in the rejected list of
`exact-cleanup.json`; the other decided `IF`s are still flattened.

The rule is reported as `corpusDecidedIf` in `exact-cleanup.json` and in the run
log, and the result passes the same adoption guard as the rest of the pre-pass:
it is adopted only if its full score is not lower than the original's. The proof
holds for this corpus only; a different corpus could take the other branch. The
effect is that the prune search never screens or scores a synapse the forward
pass cannot read on this corpus. `--no-exact-cleanup` skips this step along with
the rest of the pre-pass.

Ockham's strategy-specific proposals stay in Ockham: `IDENTITY` collapse
candidates in the sweep, cascade estimates for ordering, correlated merge and
constant substitution.

Measured by `cargo run --release --example exact_cleanup_bench` — the pre-pass
is real and timed (core `compact_creature` through `canonicalise`), the scorer
is modelled at 2,000,000 records and 20,000 records/ms. Each fixture holds live
neurons, `ident` input-fed `IDENTITY` relays with inbound weight 0.5 (which
core keeps, because it folds an input-fed relay only at weight ±1 with a ±0
bias, so they are a control and are not removed) and `zero` branches ending in a weight-`0.0`
synapse (which core removes together with the stranded neuron). The modelled
saving counts one sampled screen plus one full score per neuron removed:

```text
   live   ident    zero |   hidden↓    growth↓  pass ms |  screen+full        saved
     50      25      25 |        25       30.0      4.3 |         2625         609×
    200     100     100 |       100      120.0     20.0 |        10500         526×
   1000     250     250 |       250      300.0    131.4 |        26250         200×
   2000     500     500 |       500      600.0    341.2 |        52500         154×
```

One representative release-build run: the `pass ms` column is host-dependent,
the `screen+full` column is the model, and the ratio is only as good as the
model's assumptions. The table omits the pass's own scorer cost, which is one
full score more than a run without it (the original and the compacted creature
are each scored once), and only when compaction changed something.

Local work in the order of a few hundred milliseconds replaces minutes of
modelled scorer work, and the saving is structure the sweep never has to
propose. The pass repeats core's compaction until it reports a no-op, so it
grows with the creature: budget for a fraction of a second on a large forest,
once per run.

#### Frozen neurons and synapses (Issue #328)

A creature's `frozen: true` marks are read through NEAT-AI-core's
`CreatureExport` and written back with every creature Ockham writes. The load
round-trip check refuses a write that would drop a mark.

NEAT-AI-core refuses every rewrite Ockham asks for that would remove a frozen
neuron, change its type or squash, add, remove or retarget a synapse on it, or
change a frozen synapse's weight (`check_frozen_topology`, NEAT-AI-core#964).
Such a visit is filed as blocked with the code `frozen` (see
`docs/blocked-reasons.md`).

Before a local win is published to `best.json`, and before the exact-cleanup
pre-pass result is adopted, Ockham checks it against the creature it came from
with the same rule, plus its own rule that a frozen neuron's bias is unchanged.
A breach on a local win fails the run loudly. A breach in the exact-cleanup
pre-pass discards the compacted creature instead: core's `simplifyLargeWeights`
can rescale a frozen neuron's bias, which core's own check admits, so Ockham
keeps the original, names the breach in `exact-cleanup.json`'s rejected list,
and carries on to the sweep.

Ockham has no refit lever, so it never changes a frozen weight or bias.

## Correlated-neuron merging

A mature evolved creature accumulates hidden neurons that behave almost
identically. Neither is quiet, so mean-activation ablation never nominates
either of them — yet between the two there is one neuron too many.

**Two busy neurons can still be one neuron too many.** 🪒

Merging is **off by default**. `--merge-correlation <r>` turns it on, and only
then does the activation scan retain the probe records the signatures are built
from. The probe count is part of the activation-statistics cache key, so a
merge-enabled run can never be served a probe-free cached scan and silently
propose nothing.

### Finding the pairs without an N² matrix

A full correlation matrix over several thousand hidden neurons is not
affordable inside a forty-five-minute budget, so discovery runs in four cheap
stages:

```mermaid
flowchart LR
    A["probe records<br/>(activation scan)"] --> B["64-bit sign signature<br/>bit i = above own mean"]
    B --> C["LSH bands<br/>bucket by band value"]
    C --> D["Pearson correlation<br/>inside buckets only"]
    D --> E["proposal<br/>removed ≈ scale × survivor + offset"]
    E --> G["creature.validate()"] --> H[sampled screen] --> I[full scorer]
```

1. The scan retains each hidden neuron's post-activation at `--merge-probes`
   deterministically-placed records. The slots are a function of the sampling
   plan alone, so the same corpus and spec reproduce the same probes, and they
   are spread over the **whole** sampled plan rather than its opening blocks —
   a signature is a claim about the corpus, and probes crowded into the first
   records would call two neurons duplicates on the evidence of the corpus's
   beginning. A merging run pays for that by holding its adaptive stop until
   the last slot is captured; a control run keeps the early stop it always had.
2. Each probe vector reduces to one `u64`: bit `i` is set when the neuron sat at
   or above its own probe mean at probe `i`. Centring on the neuron's own mean
   is what makes the bit comparable across neurons on wildly different scales.
3. Signatures are split into bands of `--merge-band-bits` and bucketed by band
   value, so only neurons that already agree on a whole band are ever compared.
   An anti-correlated pair agrees on the *complement* of every band, so the key
   is canonicalised to the smaller of the band and its complement and the two
   land in one bucket. **The band widens automatically with the creature** — a
   fixed width would give every unrelated pair a `2^-bits` chance of sharing a
   bucket, which grows with the *square* of the neuron count.
4. Pearson correlation, the exact and expensive part, runs on the probe vectors
   of bucket members only, and `--merge-max-bucket` bounds the worst case. A
   bucket the sweep declines to finish is **counted and logged**, never dropped
   quietly.

### Spending the relation

For a pair the correlation clears, a least-squares fit gives

```text
removed(t) ≈ scale * survivor(t) + offset
```

and for every ordinary outgoing synapse `removed → z` carrying weight `w`:

```text
bias_z       += w * offset
survivor → z   weight += w * scale
```

Parallel synapses merge by adding weights, `removed` goes, and whatever is left
feeding nothing cascades away with it. **Both survivor directions are
proposed** — which of two near-duplicates is the cheaper one to lose is a
structural question the signature pass cannot answer.

For an exactly duplicated neuron the fit is `scale = 1`, `offset = 0` and the
merged creature computes the same outputs. It is still recorded as an
**approximate** transform: a relation fitted from sampled probes is evidence,
never proof.

Unsupported topology is skipped, never guessed — a **typed** outgoing synapse
carries a role a plain weighted edge cannot stand in for; an **aggregate**
target (`IF`, `MINIMUM`, `MAXIMUM`, …) does not sum its inputs; and a survivor that
does not already precede the target would make the rewritten edge run backwards
through a forward-only creature.

Unlike an `IDENTITY` collapse a merge cannot cost more than it saves: it deletes
one hidden neuron and every synapse incident to it, and writes back at most one
edge per *outgoing* synapse it deleted, so NEAT growth units always fall.

A merge candidate carries its survivor (`mergedWith`) through screening and into
the candidate log written by `--candidate-log`, so the audit trail records
**which pair** was tried rather than only which neuron went. The shared
learnings cache stores the verdict by uuid and kind, as it does for every other
transform, and the survivor is re-derived from the current signatures at replay
— which is why the run re-discovers the pairs after every accept: a proposal
naming a survivor the accept already removed would be a stale cut wearing a
winner's uuid.

Replay is restricted to the kind the verdict was recorded as. Only a uuid the
cache recorded as a `merge` may re-derive a merge; an accepted `ablation` is
rebuilt as the ablation it was judged as, even where the current signatures
would happily offer it a partner. It can still re-propose a *different* pair
under a uuid that did win as a merge — that is a hypothesis, and it is
re-scored on the full corpus like every other replayed cut.

One consequence a reader should know rather than discover: a merge is tried
**before** the mean-activation ablation for a visited neuron, so a neuron with a
valid merge candidate spends that visit on the merge; the ablation is offered on
a later pass.

The threshold only ever **generates** proposals. Every merge candidate faces
`creature.validate()`, the sampled screen and the authoritative full scorer like
any other proposal, and the scorer alone decides whether the neuron it removes
was earning its keep.

### Benchmark

```bash
cargo run --release --example correlated_merge_bench
```

The harness plants exact twin pairs, near-twin pairs and a crowd of unrelated
neurons in one creature, measures every probe vector with the real NEAT-AI-core
forward pass, then judges each proposal by compiling the candidate and comparing
its outputs — screened on a subset of the probes, confirmed on all of them. On a
560-hidden-neuron creature (40 exact twin pairs, 40 near pairs, 400 unrelated):

| transform | proposals | candidates | screened | confirmed | confirmed/h | neurons | synapses |
|---|---:|---:|---:|---:|---:|---:|---:|
| merge | 860 | 860 | 9% | 9% | 82420 | 40 | 280 |
| ablation | 860 | 860 | 0% | 0% | 0 | 0 | 0 |

Every confirmed cut is a planted duplicate — all forty pairs — and the
mean-activation control confirms none of them: the neurons are all busy, which
is exactly the blind spot this transform exists to cover. On this synthetic
corpus the 16-probe screen and the 64-probe judge agree exactly, so the survival
rate is a floor rather than a measurement of what a screen throws away; a
proposal the transform refuses is printed by reason under the table rather than
left as an unexplained gap between `proposals` and `candidates`. `neurons` and
`synapses` count each pair **once**: both survivor directions confirm, but only
one neuron of the two was ever redundant. Nine per cent of the proposals
surviving is the cost side of the same measurement — a `0.98` threshold on 64
sign bits proposes generously, and the screen is what pays for that.
`confirmed/h` is this harness's proxy judge, not scorer economics; the
run-level figures come from `report` on a real run.

Discovery cost as the creature grows, on synthetic signatures:

| hidden | band bits | buckets | pairs compared | ms |
|---:|---:|---:|---:|---:|
| 1000 | 10 | 2679 | 5739 | 2.1 |
| 2000 | 11 | 4412 | 9733 | 3.9 |
| 4000 | 12 | 8825 | 19657 | 6.9 |
| 8000 | 13 | 14073 | 31678 | 14.1 |

Eight times the creature costs about seven times the discovery, not sixty-four:
the widening band is what holds the comparison count near linear. The
millisecond columns are one run on one host; `buckets`, `pairs compared` and
`proposals` are deterministic and reproduce exactly.

The same measurement on **real compiled creatures**, probe capture included, so
the claim covers the forward pass behind the signatures rather than the
signature pass alone:

| hidden | synapses | probe capture (ms) | pairs compared | discovery (ms) |
|---:|---:|---:|---:|---:|
| 1100 | 7700 | 1.7 | 25157 | 6.3 |
| 2750 | 19250 | 8.4 | 59834 | 17.2 |
| 5500 | 38500 | 12.9 | 87516 | 26.8 |

Five times the creature multiplies the comparison count by three and a half,
not twenty-five, and the whole of discovery — probe capture included — still
finishes in tens of milliseconds at 5,500 hidden neurons: nothing beside a
forty-five-minute scorer budget.

## Sampling and authoritative promotion

The current defaults are deliberately simple:

```text
candidate batch       100
screen sample rate    0.05
promotion policy      every sampled winner
run budget            2700 seconds
minimum full win      1e-6
```

The incumbent and all candidates in a sampled screen use the same scorer sample
context. Sampling may reject or promote candidates; it can never accept one.

Every sampled winner is full-scored. Ockham also tries grouped removals because
individual pruning effects are not assumed additive.

The highest strict full-corpus improvement becomes the next Ockham incumbent,
even if that improvement is tiny.

### Progressive screening

A fixed 5% screen pays the same scorer time for a candidate that is
catastrophically worse as for one that is a hair better. `--screen-stages` turns
the screen into a ladder of ascending sample rates, so the obvious losers are
paid for at the smallest sample and never reach the larger ones:

```bash
neat_ai_ockham creature.json training/ --screen-stages 0.0025:0.01,0.01:0.005,0.05
```

```mermaid
flowchart LR
    C["batch of candidates"] --> S0["0.25% sample"]
    S0 -->|"Δ ≤ -0.01 — clearly worse"| R0["rejected"]
    S0 -->|"anything else"| S1["1% sample"]
    S1 -->|"Δ ≤ -0.005"| R1["rejected"]
    S1 -->|"anything else"| S2["5% sample"]
    S2 -->|"Δ ≤ --screen-threshold"| R2["rejected"]
    S2 -->|"promoted"| F["100% corpus — the only authority"]
    F --> A["accept / reject"]
```

Two rules hold at every rung:

- **Sampling may reject or propose; only the full-corpus scorer accepts.** The
  ladder ends at the promotion stage; the cohort and `--min-improvement` decide
  the rest, exactly as they always have. The exception is a
  [ranked edge](#ranked-edges): the sample rejects it only at Δ ≤ `-margin`, and
  the full corpus accepts it on any strictly higher score.
- **A borderline candidate collects more evidence.** A non-final stage rejects
  only when the sampled Δ is at or below `-margin`; anything uncertain — a tiny
  loss, a tiny gain — is carried to the next, larger sample. A non-final margin
  of `0` is refused for that reason: it would kill a candidate at the smallest
  sample merely for being a hair worse.

Each stage scores the incumbent alongside its candidates in one call, so the
comparison stays apples-to-apples even though the stages sample at different
phases. Stage sample phases are a pure function of the batch index and the stage
position (`batch × stages + stage`), so a seed and corpus replay the same records
exactly. Which records a phase selects is the scorer's stride, so how far two
rungs' slices overlap is its business, not Ockham's. Each rung journals a
`screenStage` record — records scored, mean sampled Δ, elapsed ms, how many
entered, were rejected and were carried — so the claim that a loser stopped
early is checkable rather than asserted, and the run log names how many losers
were *clearly worse* against how many merely missed `--screen-threshold`.

**A ladder run's coverage is only as strong as the rung that ended the
candidate.** A neuron rejected at 0.25% files the same screen record as one
rejected at 5% ([Screen coverage](#screen-coverage) has no notion of sample
rate), so `checked` counts a cheaper look than it does under the control. That
is the trade the ladder makes for its throughput, and it is one more reason the
default stays at the fixed 5%.

**The default is unchanged.** Omit `--screen-stages` and the screen is one stage
at `--screen-sample-rate`, which is the fixed 5% control this was measured
against and remains the default until fleet evidence on real creatures earns a
change:

```bash
cargo run --release --example progressive_screen_bench
```

| Measure (300 batches × 100 candidates, modelled scorer) | Fixed 5% control | `0.25% → 1% → 5%` |
|---|---:|---:|
| candidates/hour | 304,569 | **434,098** |
| scorer-records/candidate | 101,000 | **32,728** |
| full-scores/hour | 20,619 | **28,896** |
| confirmed cuts/hour | 12,173 | **17,248** |
| missed-winner rate | 28.84% | 29.26% |

The ladder confirms **1.42×** the cuts per wall-clock hour on **32%** of the
screen records, and misses 0.4 percentage points more of the true winners. The
benchmark models the scorer — cost linear in records read, a sampled score
carrying `0.15/√n` standard error, an exact full corpus — because the honest
comparison needs a corpus larger than a fixture and a ground truth to grade the
missed-winner rate against. Both arms run the real ladder over the real cohort
machinery on the same candidate population.

### Exploiting every screened winner

A screen that finds 38 winners has already paid for 38 pieces of evidence, and
only one of them can be applied — every candidate in a cohort is scored from the
same incumbent snapshot. The other 37 are the cheapest cuts Ockham will ever
find again, so nothing throws them away:

- **Every winner is full-scored.** `--max-full` caps how many are scored
  *individually*; it never decides which combinations are tried.
- **Combination plans are structurally different, not one nested chain.** The
  generator emits the all-winners plan, two complementary disjoint halves, an
  all-identity and an all-ablation group, then power-of-two prefixes — capped,
  de-duplicated and deterministic. A single ranked chain cannot localise a
  winner that poisons every bundle it joins; two disjoint plans can.
- **A confirmed winner is remembered, not buried.** A cut whose own full-corpus
  delta beat `--min-improvement` but which lost its cohort is recorded with that
  delta, so it is never mistaken for a failure and suppressed fleet-wide. Within
  a run it joins later batches' bundles through an in-run pool; across runs
  replay picks it up from the learnings cache.
- **Replay shrinks before it probes.** When a combined replay plan misses, the
  same cohort carries shrink steps that drop the weakest members first, and only
  then does Ockham fall back to scoring known wins one at a time.
- **The cohort is sized to the wall clock.** A rolling cost estimate from
  observed cohort timings decides how many entries fit in the budget left,
  keeping a reserve to apply and write the win. When entries must be dropped,
  the structurally distinct plans and the strongest individuals are kept, and
  the log and the commit description say what went — a silent cap reads as "we
  tried everything" when we did not. When not even a minimal cohort fits, the
  run stops rather than starting a scorer call that would overrun.

```mermaid
flowchart TD
    S["screen: 38 winners"] --> I["individuals (capped by --max-full)"]
    S --> B["bundle plans over all 38 + carried pool"]
    I --> C["one full-corpus cohort"]
    B --> C
    C --> W{"a winner?"}
    W -->|yes| A["apply, restart the sweep"]
    W -->|no| N["nothing applied"]
    C --> P["confirmed positives → in-run pool + learnings"]
    P --> B
```

### Screen coverage

A neuron counts as **checked** once the sweep has **visited** it under the
corpus in hand (#100). With `--learnings-dir` set, every visit leaves one screen
record in `screens/<host>.jsonl`, stamped with the corpus it was measured
against:

| Visit | Record `kind` | Version | Counted as |
|---|---|---|---|
| Candidate the scorer screened, winner or loser | `identity` / `ablation` / `constant` / `merge` | 2 | checked |
| A [synapse visit](#synapse-visits) the scorer screened | `synapse` | 2 | checked |
| Nothing could be proposed — a candidate that would not validate, a request naming structure the incumbent does not carry | `skipped` (with a `blockedReason`) | 3 | checked **and** blocked |
| A standing full-corpus verdict suppressed the try | `known-failure` | 3 | checked |

A synapse visit files exactly what a neuron visit files (#136): the visit key in
`uuid`, the same four kinds, the same `blockedReason` on a blocked visit — so an
edge the razor can never cut is recorded as looked-at-and-blocked rather than
sitting unchecked forever. The shape is unchanged, so no format version bump is
needed and an older host reads a `synapse` record and ignores it rather than
failing its load. The learnings cache reads those keys the same way: a standing
rejection of an edge cut suppresses it, and a confirmed one replays. Since #138
the run writes them: it walks the whole permutation, edges included, so a batch
spends its slots on whichever visits the ordering reached — and the coverage
counted since #137 is coverage the run actually made rather than a denominator
it never touched.

A record for a visit that scored nothing is written at **version 3**, which a
pre-#93 binary does not accept. The fleet runs mixed versions against one shared
`screens/` directory, and an old reader has no notion of a visit with nothing to
score: it would count these as screens and publish a percentage far above what
it had screened. An unknown version is *skipped*, never a load failure, so an
old host simply keeps reporting the figures it can justify until it is
upgraded.

The same records are filed when `--screen-sample-rate 0` sends candidates
straight to full scoring. A batch whose screen call fails files nothing for its
candidates — they were never checked — but the visits the sweep already made
past them still count. Each batch also journals a `screened` record, so coverage
is reconstructable from `experiments.jsonl` alone.

Filing the unproposable visits is what fixed `checked` going *backwards*
(#93). On a forest-heavy creature roughly four hidden neurons in five feed an
aggregate squash and could not be ablated; while those visits filed nothing the
numerator was pinned to the prunable minority, fell by one on every accepted cut
and reported `1417/6969` one run, `1416/7005` the next. A visit is coverage even
when there was nothing to try — and `blocked` says how much of `checked` was
reached that way, so the percentage never claims a screen that never happened.

Since #103 a blocked visit also records **why**, as a reason code on the record
(`blockedReason`), and each batch logs its skips by the same codes
(`other: 6, known-failure: 3`). One number could not be attacked; a
breakdown can be, and the dominant category — aggregate and typed structure the
bias fold cannot express — is now *proposed* as a
[constant substitution](docs/blocked-reasons.md) rather than blocked. Since
Issue #200 `aggregate-squash` is **retired** outright: NEAT-AI-core converts an
aggregate target a cut leaves holding one inward edge, folds one left holding
none into its bias, and otherwise drops the term as an approximate candidate the
scorer judges, so no binary files the code and a blocked record carrying it is
dropped at load. Each conversion is named on the telemetry detail's
`convertedNeurons` row — the neuron, the aggregate it declared and the
point-wise squash it declares now — so the run's evidence says which aggregate
stopped aggregating rather than leaving a reader to diff two creatures. Since
neat-core 0.22.0 (Issue #221) a hidden `IDENTITY` that conversion, or the `IF`
rewrite, leaves as a bare pass-through is spliced out in the same call — its
sources wired straight into its targets at the product of the two weights — and
each one is named on the detail's `splicedNeurons` row, so the journal accounts
for every neuron a candidate lost, not only the ones the request and the
cascade removed.
`blocked` never meant *not pruneable forever*: it means the
current proposal mechanism does not know how to test this neuron safely, and the
code says which mechanism is missing.

A substituted candidate is a third scored kind, `constant`, in `screens/` and in
the journal. The hidden neuron becomes a `constant` and the structure that fed
it goes, so `cut:` counts it. Core's cleanup (Issue #295) then decides what is
left of that constant: it may stay, normalised to bias 1 with its value moved
into its weights; it may be merged into an existing support constant; or it may
be removed along with an `IF` condition it resolved. A `constant`-kind
candidate therefore does not always keep a node emitting a fixed value. As always, the
full-corpus scorer decides whether that trade was worth making.

Coverage is still a statement about the creature in front of us, not a score
that only ever rises: a cut removes a checked neuron, so the count still steps
down by what a run prunes. What #93 changed is that it now *rises* with every
visit rather than only ever falling.

A screen record is a coverage fact, never a prune verdict: only a full-corpus
learnings verdict may accept or reject a cut, and a screens IO fault warns
rather than failing the run.

```mermaid
flowchart LR
    V[sweep visit] --> Q{"candidate proposed?"}
    Q -->|"no — with a reason code"| K["kind: skipped<br/>(checked, blocked)"]
    Q -->|"no — known failure"| F["kind: known-failure<br/>(checked)"]
    Q -->|yes| S{"--screen-sample-rate"}
    S -->|"rate > 0"| C[sampled screen]
    C -->|Ok| W[winners + losers]
    C -->|Err| N["nothing filed<br/>(not checked)"]
    S -->|"0 — disabled"| D[straight to full scoring]
    K --> R["screens/host.jsonl"]
    F --> R
    W --> R
    D --> R
    R --> J["journal: screened"]
```

#### Coverage outlives the corpus — the record does, the authority does not

The screen path carries **no corpus identity** (#76). GRQ regenerates the
training corpus before every Ockham run, so a corpus-keyed screen directory
partitioned the fleet's coverage: each identity saw only its own slice and
re-screened neurons another identity had already checked. The identity is
recorded on the record instead — `corpusIdentity`, `SCREENS_FORMAT_VERSION` 2 —
so no record is ever stranded behind a path nothing writes to.

Verdicts are the opposite and are untouched: a full-corpus `Accepted` /
`Rejected` genuinely is a claim about one corpus, so those stay in
`corpus-<identity>/`. A verdict from another corpus is still never loaded **as a
verdict** — a wrong `Rejected` suppresses that uuid fleet-wide for seven days —
and it never joins the set that suppresses or accepts. It is read as *evidence*
instead: what to look at first, and what to re-score first. See
[Old-corpus priority](#old-corpus-priority).

Pre-#76 `screens-<identity>/` directories are still **read**, so the first run
after the change starts from the union of what the fleet already knows rather
than from zero. They are never written to, and a record from either location
counts once per uuid. A fault in one of those legacy directories is warned and
skipped rather than failing the whole union: nothing rewrites them, so one
truncated line would otherwise zero the fleet's coverage on every run — the
plateau, reinstated. A fault in the live `screens/` directory is still an error.

#### A sweep can finish; Ockham never finishes

What that recorded identity is *for* is the screening **epoch** (#100).
`sweep X/X checked (100.0% of epoch)` says the sweep is complete for the
training data in hand — not that Ockham is done. Every artefact says so in
those words (#102): the percentage is always `of epoch`, a finished sweep is
reported as `sweep complete for this epoch`, and the epoch is named beside the
figure. The corpus is extended every few days, and a screen
taken against the old one says nothing about how the neuron behaves under the
new data, so coverage is authoritative only for the corpus it was measured
against.

Every run therefore reads the whole screen history and counts the records filed
under the corpus in front of it. When the corpus identity changes:

- coverage opens at `0 / current_visit_count` before the run records a visit —
  hidden neurons and synapses alike (#137);
- every hidden neuron and every synapse visit is eligible to be visited again,
  `blocked`,
  `known-failure`, screened-loser and screened-winner alike — none of them is
  current-epoch coverage;
- the previous epoch's records are **kept, read and still named** by the corpus
  they were measured against. This invalidates coverage *authority*, never
  history;
- `coverage.json` and the journal `coverage` record carry `corpusIdentity`, so a
  reader comparing two runs can tell a fresh epoch from a collapse in coverage.
  `report` surfaces it as `corpusIdentity` beside `sweepComplete` (#102), and
  the human-readable surfaces carry the first eight characters of it — enough
  to see a reset, short enough for a commit subject;
- the records the new epoch does not count are still **reported**, on their own
  `history:` line: `N of M ever checked across K corpus epochs` (#102). What a
  new epoch invalidates is the authority of a screen, never the record of it.
  The same record, split by neuron and synapse and by how many epochs ago each
  key was last visited, is reported in
  [Lifetime coverage](#lifetime-coverage-staleness-and-visit-origins-issue-317)
  (#317).

Selecting the epoch rather than clearing the store is what keeps the **record**
half of #76 intact. The fleet sits on several live corpus identities at once —
hosts pull training data independently — so a host that moves back to an
identity it has screened before finds that epoch's coverage exactly where it
left it, and an identity it has never screened simply opens empty rather than
wiping anything. Nothing is ever cleared, so no coverage is lost, only scoped.

Say plainly what the **authority** half costs, because it is a deliberate
reversal of #76 and not a free win: on a host whose corpus genuinely changes
between runs, every run now opens at `0 / visits` and re-screens the creature.
That is the intended reading of `100%` — the sweep finished *that* corpus — but
it is only affordable because the corpus turns over in days rather than runs.
The evidence in #100 is four corpus identities across six days, one of them
taking verdicts for the whole window; the older claim that GRQ regenerates the
corpus before *every* run does not match it. Should the corpus ever go back to
turning over per run, the epoch is the wrong scope and this is the paragraph to
revisit — the symptom is a `screens: 0 of N record(s) … are current-epoch
coverage` line on every run, and a `progress:` figure that never compounds.

A corpus is identified by its authoritative content: widths, file names, sizes
and each file's head and tail bytes. A **repacked** corpus with identical
content hashes to the same identity and keeps its coverage; an **extended** one
does not, and starts a new epoch. Pre-#76 `screens-<identity>/` records are
stamped with the identity their directory name carries as they are read, so
that history lands in the epoch it was measured against rather than in none.

```mermaid
flowchart LR
    N["new screen record<br/>+ corpusIdentity"] --> S["screens/host.jsonl"]
    L["pre-#76 history"] --> O["screens-identity/host.jsonl<br/>(read only)"]
    S --> U["read: the whole history"]
    O --> U
    U --> E{"corpusIdentity ==<br/>corpus in hand?"}
    E -->|yes| A["current epoch → coverage +<br/>unchecked-first selection"]
    E -->|no| H["history — readable,<br/>never current coverage"]
    V["full-corpus verdict"] --> C["corpus-identity/host.jsonl<br/>(still corpus-keyed)"]
    C --> Y{"this corpus?"}
    Y -->|yes| P["replay / suppression"]
    Y -->|no| G["history — priority and<br/>replay hypotheses only"]
```

#### Every run advances the checked count

The guarantee, stated rather than left to emerge (#77): **every run advances the
checked count by up to the batch size until 100% of the epoch's hidden neurons
have been tried, and at 100% the sweep restarts** and begins re-screening the
stalest neurons. Four rules hold it up.

- **An exhausted sweep is rebuilt, never idled on.** A run that has visited
  every hidden neuron builds a fresh permutation, re-applies unchecked-first
  selection and carries on; the restart is logged and journalled as a
  `sweepRestart` record, because a creature screened end to end is fleet news,
  not noise. Since #140 it also files a pass marker in `passes/<host>.jsonl`, so
  the count of complete sweeps outlives the run that made them — see
  [Unique coverage is not passes](#unique-coverage-is-not-passes). Before this
  an exhausted sweep ended the run then and there with
  the stop reason `exhausted`: whatever budget was left went unused, and a
  creature the fleet had worked all the way through simply stopped being
  screened instead of recycling its stalest neurons.
- **Nothing spins, and nothing stops early.** An empty batch from a sweep that
  still has neurons left is
  normal — every candidate was skipped — and the sweep simply advances. An empty
  batch from an exhausted sweep must restart or stop. A whole pass in which not
  one hidden neuron proposed a candidate would restart into exactly the same
  nothing, so the run stops with `no-candidates`.
- **One screening batch is reserved from the wall clock.** The replay stage and
  its full-corpus scoring can consume the whole budget before the first batch is
  filled, leaving a run that screened nothing and looked identical to one that
  screened a batch of losers. So once the budget left has fallen to the
  estimated cost of one screening batch — and only while this run has screened
  **nothing** — the replay stage stands down and the sweep takes what remains.
  The reserve is claimed inside the budget: the batch starts before the
  deadline and no scorer call is started after it, so the soft-budget contract
  is untouched — the reserved screen may finish past the deadline exactly as any
  other in-flight call does. Its size is deliberately
  the smallest that can exist, exactly one batch, because the cost falls on
  full-corpus scoring, which is where accepts actually come from — reserve too
  much and the fleet screens diligently while pruning nothing, which looks like
  healthy rising coverage and would read as success for weeks. The batch cost
  is a measured screen where one exists, otherwise the full-corpus cost scaled
  by `--screen-sample-rate` (by 1 when screening is disabled, where the batch
  *is* a cohort). A batch that would cost more than half the run budget is not a
  reserve but the whole plan, and none is taken. Separately, after each replay
  pass that does not finish the replay stage, the run fills and screens one
  sweep batch before the next replay pass (see
  [Corpus-seeded exploration](#corpus-seeded-exploration)).
- **A run that advanced nothing says so.** The distinct UUIDs a run moved from
  unscreened to screened are counted, reported in the `stop` journal record
  (`newly_screened`), in the run summary (`newlyScreened`) and on the
  `progress:` line of the commit description, and a run that ends with zero of
  them while unchecked neurons remain logs a warning naming both figures. The
  overnight plateau behind #63 ran for eight runs because every artefact was
  well-formed and the only evidence was a number failing to change across
  commits nobody compares.
- **A replay accept ends the search, not the run.** A replayed known win used
  to end the run the moment it landed — and with it the run's other job. Nine
  consecutive GRQ-sampler check-ins reported `progress: 0 newly screened this
  run` while the razor kept cutting, because every one of those runs accepted
  before it had screened anything (#91). The replay accept still ends the
  **search** — `best.json` is written, and nothing after it replays,
  full-scores or accepts — but what is left of the budget goes to screening,
  batch after batch, over a sweep rebuilt against the creature the accept just
  changed so unchecked-first selection applies to it. A **search** accept ends
  nothing since #96 removed the accept cap: the sweep restarts over the changed
  creature and the run searches on until its budget is spent. The stop reason
  still names the replay accept (`replay-accepts`), because that is what ended
  the search; what ended the **tail** is journalled separately as a
  `coverageTail` record carrying its batches, the candidates it screened and its
  own end reason, so a tail that ran out of wall clock is not confused with one
  that ran out of experiments. A sampled winner the tail turns up is **left
  unchecked**: nothing in this run will score it, and filing it as checked would
  bury it — the record would be the freshest in the store, so unchecked-first
  would defer it behind every never-screened neuron on the creature. Left
  unchecked, the next run screens *and* full-scores it. With
  `--screen-sample-rate 0`, or without `--learnings-dir`, no tail is opened at
  all: the only check available without a sampled screen is a full-corpus cohort
  — the search the accept just ended — and replay reads its wins from the
  learnings cache, so a run without one never reaches a replay accept.

Two stop reasons move with this: `no-candidates` is new, and `exhausted` is
retired — an exhausted sweep can no longer end a run, so the only way the loop
falls out on its own is the creature having no **visit** left at all: no hidden
neuron and no synapse (`no-hidden`). Since #138 the razor cuts edges as well as
neurons, so a creature whose last hidden neuron has gone is still searched while
it carries edges; a run that then reaches a pass proposing nothing stops with
`no-candidates`, which is the reason a real creature almost always ends on.

```mermaid
flowchart TD
    L["loop pass"] --> Y{"budget down to<br/>one batch and<br/>nothing screened?"}
    Y -->|yes| B["fill batch — replay stands down"]
    Y -->|no| RP["replay stage, then fill batch"]
    RP --> B
    B --> E{"sweep exhausted?"}
    E -->|no| S["screen → file screen records"]
    E -->|yes| P{"did this pass<br/>propose anything?"}
    P -->|yes| R["restart sweep<br/>journal: sweepRestart"]
    P -->|no| X["stop: no-candidates"]
    R --> B
    S --> A{"accepted a cut?"}
    A -->|no| L
    A -->|yes| C{"replay accept?"}
    C -->|no| AR["rebuild sweep over<br/>the changed creature;<br/>keep searching"]
    AR --> L
    C -->|yes| T["coverage tail:<br/>keep screening,<br/>no replay / full score"]
    T --> B
    S --> N["newly checked count"]
    N --> W{"0 while unchecked remain?"}
    W -->|yes| G["⚠ warn, naming both figures"]
    W -->|no| K["progress: N newly checked this run"]
```

### How far Ockham has got

`coverage::coverage` turns those records into one answer, computed in exactly
one place so the tag, the commit description and `report` can never disagree:

```text
sweep 1204/5013 checked (24.0% of epoch), 7 cut, 330/2000 edge visits, 42 tagged
```

The denominator is every **visit** on the **current** incumbent — every hidden
neuron and every synapse (#137):

- a screen record for a visit no longer on the creature is ignored — it raises
  neither `checked` nor `hidden`;
- every ordered endpoint pair the incumbent carries is one **edge visit**, and
  so is the bare-deletion key of each pair eligible for one (#309), so an
  eligible pair counts twice: the figure counts visits, not distinct edges. All
  of them sit in the denominator beside the hidden neurons (#137).
  Typed edges are counted too: the razor refuses to cut one, the sweep visits it
  all the same, and the blocked record that visit files is what makes it
  *checked* — so a creature full of typed edges reaches a complete sweep instead
  of standing permanently short of one. `synapses` and `synapsesChecked` (the keys keep their names) report
  that edge-visit half beside the total, and `checkable` stays the whole visit population,
  so `percent` and `sweepComplete` keep their arithmetic;
- duplicate records for one uuid count once;
- tagged neurons stay in the denominator and a screened one
  counts as checked (#74). Selection stopped exempting them in #63, so
  deducting them here overstated progress; `tagged` is still reported beside
  the percentage, never subtracted from it;
- newly evolved neurons start unchecked and therefore *lower* the percentage.
  That is intended: coverage describes the creature in front of us, not a
  score that only ever rises;
- a visit the razor could propose nothing for counts as checked and is reported
  as `blocked` beside the percentage (#93), never deducted from it — the neuron
  is on the creature and the sweep has been to it. `blocked` says no cut *was*
  proposed on the visits so far, not that none ever could be: one real screen
  anywhere in fleet history clears it, and since #103 the reason on the record
  says which mechanism was missing, split by code in `blockedByReason` and on
  the `reasons:` line of the description;
- only records measured against the **corpus in hand** are counted (#100): a
  changed corpus opens a new screening epoch at `0 / visits`, and `100%` means
  100% of that epoch. See
  [A sweep can finish; Ockham never finishes](#a-sweep-can-finish-ockham-never-finishes).

With `--learnings-dir` set, the run journals one `coverage` record at the end,
so `report` shows `hidden`, `tagged`, `checkable`, `checked`, `unchecked`,
`cut`, `coveragePercent` and — since #102 — the `corpusIdentity` those figures
were measured against with `sweepComplete` beside it, and — since #140 — the
`passes` object holding the same pass counters `coverage.json` carries, so the
two surfaces cannot disagree about which pass a run was on, across runs. `checkable` keeps its key so `coverage.json`
stays readable by anything already parsing it; since #74 it means "hidden
neurons Ockham may try", which is all of them. Without a learnings dir there is
no coverage state, and nothing is journalled — absent rather than a misleading
0%.

```mermaid
flowchart LR
    H["hidden on current incumbent"] --> C["checkable = every hidden neuron<br/>+ every edge visit"]
    E["edge visits on current incumbent<br/>(one per ordered pair, plus one bare<br/>deletion per eligible pair)"] --> C
    C --> T{"tagged?"}
    T -->|yes| G["also counted as tagged —<br/>reported beside the percentage"]
    T -->|no| N["counted in the denominator only"]
    C --> S{"has a screen record?"}
    S -->|yes| D["checked"]
    S -->|no| U["unchecked"]
    D --> B{"every record a<br/>skipped visit?"}
    B -->|yes| K["also counted as blocked —<br/>reported beside the percentage,<br/>split by reason code"]
    B -->|no| Q["the scorer screened it"]
    D --> P["percent = checked / checkable"]
```

### Unique coverage is not passes

`100% ever visited` is not `finished`. The two figures answer different
questions and are reported side by side, never merged (#140):

| Figure | Question it answers | Where |
|---|---|---|
| `sweep X/Y checked (Z% of epoch)` | How many **unique** hidden neurons has this epoch visited at least once? | `checked` / `checkable` |
| `progress: N newly checked this run` | How many uuids did this run visit for the **first** time? | `newlyScreened` |
| `passes: N complete this epoch · M this run · pass K in progress` | How many times has the razor been all the way **round** the creature? | `passes` |
| `visits: N hidden neurons visited this run · K revisited` | How many did this run's sweep reach, and how many of those had the fleet already checked? | `passes.visitedRun` / `revisitedRun` |
| `origin: first-ever N · prior-epoch revisits K · current-epoch revisits M` | Of this run's visit attempts, how many were on keys the store had never recorded, how many on keys recorded only in earlier epochs, and how many were current-epoch revisits, repeat visits within this run included? | `passes.origins` (`currentEpochRevisits`) (#317) |

A **pass** is one complete sweep: the run visited every hidden neuron on the
incumbent, the sweep was exhausted, and it was rebuilt to re-screen the stalest
neurons first (#77). That rebuild is the only event that means "round the
creature once", so each one files a marker in `passes/<host>.jsonl` under the
learnings root — a sibling of `screens/`, for the same reason that is a sibling
of the verdict directories: a corrupt pass log must not break screen or verdict
loading. `sweepsCompletedEpoch` counts the markers filed under the corpus in
hand, so it is the **fleet's** count and not one host's, and
`sweepRestartsRun` is what this invocation contributed.

A revisit is **not** repackaged as "newly checked". `checked` keeps exactly the
meaning every existing consumer relies on — unique current hidden UUIDs visited
at least once this epoch — and re-screening shows up in the pass and visit
counters instead.

What resets what, stated rather than left to be discovered:

- **an accepted cut or any other topology change resets no counter.** The
  counters move only when a sweep is exhausted, and the epoch total is read back
  from persisted markers rather than derived from the creature in hand. What an
  accept does do is rebuild the sweep over the changed creature (#96), so the
  *part-finished* pass it interrupts is not carried over — the next marker is
  filed when the rebuilt sweep is itself exhausted. Nothing already counted is
  lost;
- **a corpus change opens a new epoch at pass 1**, exactly as it opens coverage
  at `0 / hidden` (#100). The earlier epochs' markers stay on disk and stay
  readable — history is scoped, never cleared.

**The limitation, stated plainly:** for an epoch that was already running when
the markers shipped, `sweepsCompletedEpoch` is a **floor**. A pass completed
before markers were filed left nothing behind to count, and it is not guessed
at. It cannot be reconstructed from the screen records either: a visit the razor
can propose nothing for files one record per epoch by design (#93), so per-uuid
record counts do not rise once per pass. The marker is persisted going forward
instead, which makes every epoch opened after it exact.

**Current-pass coverage is deliberately not reported**, for the same reason. A
pass usually spans many runs and many hosts, and only a first-ever visit and a
scored candidate leave a record — a revisit of a blocked neuron files nothing —
so a `visited this pass / hidden` numerator could not be reconstructed across
runs without over-reporting. `visits:` says what **this run** reached, which is
measured rather than inferred; the fleet-wide question is answered by the pass
number itself.

```mermaid
flowchart TD
    B["batch: visit hidden neurons"] --> V["visits: every uuid reached<br/>(revisits included)"]
    B --> F{"first-ever record<br/>for this uuid?"}
    F -->|yes| P["progress: newly checked<br/>→ raises the unique percentage"]
    F -->|no| R["revisit — work, but not<br/>new unique coverage"]
    B --> E{"sweep exhausted?"}
    E -->|no| B
    E -->|yes| M["file pass marker<br/>passes/host.jsonl"]
    M --> C["sweepsCompletedEpoch += 1<br/>currentPass += 1"]
    M --> S["restart sweep, stalest first"]
    S --> B
```

### Screening throughput and rescan ETA

The optimisation target is not "walk UUIDs quickly". It is **find
scorer-verified removable structure per wall-clock hour** (#162). A sweep can
reach seven thousand entries in a run while only a few hundred of them ever
become a candidate a scorer judges, so every stage of the walk is counted
separately and none of them is a synonym for another:

| Stage | What it counts | `coverage.json` |
|---|---|---|
| visits | Every visit attempt, revisits included | `throughput.funnel.visits` |
| revisits | Visits over keys the fleet had already checked at open | `throughput.funnel.revisits` |
| blocked | Visits the razor could propose no cut for — no scorer was paid | `throughput.funnel.blocked` |
| proposed | Valid pruning candidates constructed | `throughput.funnel.proposed` |
| sample-screened | Candidates that entered the sampled screen | `throughput.funnel.sampleScreened` |
| sample winners | Candidates the sampled screen promoted | `throughput.funnel.sampleWinners` |
| full-scored | Candidates the full corpus scored individually | `throughput.funnel.fullScored` |
| confirmed | Full-scored candidates whose own Δ beat `--min-improvement` (a ranked edge applied on a smaller gain counts under applied, not here) | `throughput.funnel.confirmed` |
| applied | Candidates an accepted winner applied | `throughput.funnel.applied` |

Every stage carries `neurons`, `synapses` and `total`, so a neuron rate and an
edge rate are never averaged into one number. A visit key that parses as a
[synapse visit](#synapse-visits) is an edge; everything else is a neuron, and
the full-scoring stages classify by the cohort label the entry was scored
under — `synapse` is the one that removes no hidden neuron (#138).

Two things are deliberately **not** in the funnel:

- **group proposals** (#108). A neighbourhood rides the batch as an extra
  candidate; it is not a sweep visit, and counting it would credit the walk with
  a visit the permutation never made;
- **replayed known winners** (#52, #101). Their candidates came from the
  learnings cache rather than from this run's screening pipeline. What a replay
  accept removed is still reported, by `cut:` and `winners:`.

Rates are per hour of **measured** wall clock — the optimisation loop's own
elapsed time, never the configured `--timeout-seconds`. A run that stopped on its
experiment cap after four minutes of a one-hour budget, or spent most of its
budget in replay and full scoring, reports the whole-run rate it actually
achieved.

Two rescan ETAs are reported, because "checked" costs two very different
amounts of work — a visit nothing can be proposed for files a record without
paying a scorer (#93):

| ETA | Question it answers |
|---|---|
| `visitRescanHours` | How long to walk every eligible visit once, at this run's measured visit rate? |
| `scoredRescanHours` | How long to construct and sample-score every currently **proposable** candidate once, at this run's measured screen rate? |

The proposable population is the current population scaled by the proposable
fraction the run measured, per kind (`proposableEstimate`): a creature whose
edges are mostly typed proposes few of them, so a rescan of it has
correspondingly little to score. Both ETAs are `null` rather than `0.0` when
nothing was measured to estimate from — a kind with a live population the run
never visited leaves `scoredRescanHours` **unknown**, because a total that
quietly omitted it would read as though it covered both kinds.

The two agree whenever every proposed candidate was screened, and that agreement
is a finding rather than a defect: finding the proposable candidates means
walking the blocked visits too, so both ETAs pay for the blocked population.
They diverge as soon as proposals go unscreened — a coverage tail (#91), a run
with screening off, a cohort the wall-clock budget stopped — which is the case
the two numbers exist to separate.

```mermaid
flowchart LR
    V["visits<br/>(walk rate)"] --> B{"proposable?"}
    B -->|no| K["blocked<br/>no scorer paid"]
    B -->|yes| P["proposed"]
    P --> S["sample-screened<br/>(screen rate)"]
    S --> W["sample winners"]
    W --> F["full-scored"]
    F --> C["confirmed"]
    C --> A["applied"]
    K --> E1["visit rescan ETA<br/>population / visits per hour"]
    V --> E1
    S --> E2["scored rescan ETA<br/>proposable / screened per hour, or the scan's own estimated per hour"]
```

### The GRQ commit-description contract

The `ockham` tag is one crowded line, so the readable answer to "how many
neurons have been checked, and have they earnt their keep?" belongs in the
commit **description**. Ockham produces that block; GRQ only pastes it.

On the normal completion path, a run with `--learnings-dir` writes two files
into `--output-dir`, beside `best.json`:

| Path | Contents |
|---|---|
| `coverage.txt` | The rendered description block, ready to paste into `git commit`. |
| `coverage.json` | The same figures as the serialised `CoverageReport` struct. |

`coverage.txt` is line-oriented and stable — treat it as a contract:

```text
🪒 Ockham neuron screening coverage
sweep:     1204 of 5013 visits (24.0% of epoch)
synapses:  330 of 2000 edge visits checked this epoch
epoch:     corpus 6fc028da — coverage counts this corpus only
cut:       7 this run
unchecked: 3809 remaining this epoch (~39 runs at 100/run)
blocked:   412 checked with no cut proposed
reasons:   other 380 (92.2%) · missing-activation 32 (7.8%)
tagged:    42 carry tags, screened like any other
snapshot:  final · creature 4b1d90c7 · 3013 hidden + 2000 edge visits = 5013 visits
progress:  100 newly checked this run
passes:    7 complete this epoch · 1 this run · pass 8 in progress
rescan:    0.02 creature-equivalent this run · 120 visit attempts
visits:    neurons 120 (118 revisits)
origin:    first-ever 2 · prior-epoch revisits 0 · current-epoch revisits 118
ordering:  composite · seed 42 · unchecked-first on
history:   4802 of 5013 ever checked across 3 corpus epochs
lifetime:  95.8% ever checked (all epochs, not a current-corpus score) · neurons 2890 of 3013 · edge visits 1912 of 2000
never:     211 never checked · neurons 123 · edge visits 88
staleness: epochs since last visit · 0: 3100 · 1: 1200 · 2-4: 402 · 5+: 0 · unknown: 100 · oldest 2
winners:   38 screened · 22 confirmed · 1 applied · 21 carried
bundles:   9 plans · best 14 cuts (Δ +1.2e-4) · 3 skipped
dropped:   12 entries over budget (est 18s/creature)
funnel:    neurons 9100 visits · 8680 blocked · 420 proposed · 312 screened · 24 scored
funnel:    synapses 31400 visits · 29295 blocked · 2105 proposed · 1840 screened · 60 scored
rate:      neurons 312 screened/h · synapses 1840 screened/h · full rescan ~0.8h
eta:       visit rescan ~0.2h · scored rescan ~0.8h · 5013 neurons + 2000 edge visits eligible
```

- the runs-remaining estimate divides `unchecked` by the configured
  `--candidates` batch size (`~1 run` when one batch would finish it), and the
  whole clause is **omitted** — never `inf` or `NaN` — when that batch size is
  zero. A finished sweep reads `0 remaining — sweep complete for this epoch`
  instead (#102), and a creature with no hidden neurons reads
  `0 remaining — no hidden neurons to sweep`: there was nothing to finish;
- the `synapses:` line is omitted when the creature carries no edge visits,
  and says how much of the edge-visit half of the `sweep:` denominator has been
  reached (#137). It carries **no percentage of its own**: the only percentage
  in the block is `sweep:`, over the whole visit population, so two
  identically-suffixed percentages with different denominators can never sit one
  above the other. The `sweep:` noun follows the same rule — `hidden` while the
  population is hidden neurons alone, `visits` once edges are in it — so an
  older `coverage.json`, which carries no synapse figures, still renders the
  block exactly as it did;
- the `blocked:` line is omitted when nothing is blocked, and says how many of
  the `checked` were reached by a visit that proposed no cut (#93) — they stay
  inside the percentage, because the sweep has been to them;
- the `reasons:` line follows it (#103) and splits that total by reason code,
  commonest first with each category's share of the blocked total. The counts
  are over UUIDs and sum to `blocked` exactly, so the line is a work list: the
  head of it is the category a new proposal path would pay for. Omitted with
  the `blocked:` line it qualifies;
- the `tagged:` line is omitted when no neuron is tagged, and says only how many
  hidden neurons carry tags — a tagged neuron the run cut is counted by `cut:`
  like any other (#87);
- the `progress:` line is **never** omitted, zero included (#77): coverage is
  cumulative fleet state, so the per-run figure beside it is the only thing that
  makes a plateau visible by reading two consecutive commits;
- the `epoch:` line names the corpus the figures were measured against (#100),
  directly under the percentage it qualifies (#102): `100.0% of epoch` above it
  is 100% of *that* corpus, and extending the training data starts a fresh
  epoch. The identity is the first eight characters of the corpus fingerprint —
  `coverage.json` keeps it in full. Every run that writes these files names its
  corpus, so the line is absent only from an artefact written before #100;
- the `passes:` line is **never** omitted either (#140): it says how many
  complete sweeps this epoch has had, how many of them this run made, and which
  pass is in progress. Once the percentage above it reaches 100% this is the
  only line that still moves, which is what stops a run re-screening a finished
  creature reading as one stuck at the tail of its first pass. The `visits:`
  line beside it counts the hidden neurons the run's sweep actually reached and
  how many of those were revisits — omitted when the run reached nothing; the
  `origin:` line beneath it splits the same attempts by origin (#317). See
  [Unique coverage is not passes](#unique-coverage-is-not-passes);
- the `history:` line is the cumulative counterpart (#102): how many of the
  current hidden neurons the fleet has ever checked, under how many corpus
  epochs. It is reported beside the percentage and never inside it — mixing a
  screen taken against last week's training data into today's figure is the
  misleading `100%` this reporting exists to prevent. Omitted when the screen
  store holds no records. The `lifetime:`, `never:` and `staleness:` lines
  (#317) break that same cumulative record down by neuron and synapse and by
  age, and are cumulative in the same way;
- the `winners:` / `bundles:` / `dropped:` lines are each omitted when they have
  nothing to report, so a run that screened nothing renders the coverage lines
  alone, exactly as it did before they existed;
- the `funnel:` / `rate:` / `eta:` lines say how fast the sweep got there rather
  than where it got to (#162), and the whole block is omitted when the run
  measured no wall clock or reached no visit. There is one `funnel:` line per
  kind — the synapse line is omitted when the run walked no edge, exactly as the
  `visits:` line above it is — and each names every stage separately, so
  `visited`, `proposed`, `screened` and `scored` can never be read as the same
  figure. `rate:` is the compact GRQ line: the per-kind screened-per-hour
  figures and the full rescan ETA — or, when a feasibility scan computed on
  the run, the scan's own estimated-per-hour figures over the time those scans
  took, beneath a `scan:` line that names the counts it estimated (a scan
  served wholly from the cache leaves the screen's lines in place) — the same figure `eta:` names `scored
  rescan`, carried alone so a reader of the subject line has it. `eta:` carries
  both rescan estimates beside the eligible population they are over, renders
  `unknown` — never a zero — for an estimate nothing was measured for, and
  `none left` when there is genuinely nothing proposable to get through. See
  [Screening throughput and rescan ETA](#screening-throughput-and-rescan-eta);
- the `snapshot:` line names the one measurement every figure above it came
  from (#171): the stage (`final` — after the last accepted creature was
  selected), the creature the counts were taken over, and the two populations
  that add up to the `sweep:` denominator. It sits directly under those figures
  and is omitted only by an artefact written before it existed. It scopes the
  **current-epoch** figures and the run's own counts; the `history:` line below
  it stays cumulative across every epoch and says so in its own words, so the
  two are never read as one number. See
  [One snapshot, four surfaces](#one-snapshot-four-surfaces);
- `coverage.json` carries the same per-run figure under `newlyScreened`, the
  epoch under `corpusIdentity` (in full), the cumulative figures under an
  additive `history` key, the pass counters under an additive `passes` key
  (`sweepRestartsRun`, `sweepsCompletedEpoch`, `currentPass`, `visitedRun`,
  `revisitedRun`), the visit origins under `passes.origins` (`firstEver`,
  `priorEpochRevisits`, `currentEpochRevisits`) (#317), the winner figures under an additive
  `winners` key and the funnel, rates and ETAs under an additive `throughput`
  key (`elapsedMs`, `funnel`, `hidden`, `synapses`, `visitsPerHour`,
  `proposedPerHour`, `screenedPerHour`, `fullScoredPerHour`,
  `proposableEstimate`, `visitRescanHours`, `scoredRescanHours`) and the
  measurement itself under an additive `snapshot` key (`stage`, `creature`),
  the lifetime figures under an additive `lifetime` key (`status`: `available`
  with the coverage and `staleness` figures, or `unavailable` with a `reason`),
  the run's ordering under an additive `ordering` key (`strategy`, `seed`,
  `uncheckedFirst`) (#317), and still deserialises straight into `Coverage` for
  a consumer that ignores them,
  so nothing downstream needs to parse the prose. `ockham report` reads the same
  `throughput` snapshot back off the journal's `coverage` record, so the three
  surfaces quote the same rates.

Both files are written only when coverage exists: no `--learnings-dir` means no
screen store, no coverage state, and neither file. A write fault warns and the
run still completes — reporting must never cost a verified prune.

```mermaid
flowchart LR
    L["--learnings-dir set?"] -->|no| N["no coverage state<br/>neither file written"]
    L -->|yes| C["Coverage over the final incumbent"]
    C --> J["journal: coverage record"]
    C --> T["coverage.txt — description block"]
    C --> S["coverage.json — Coverage struct"]
    T --> G["GRQ: git commit description"]
    S --> G
```

### Lifetime coverage, staleness and visit origins (Issue #317)

The `history:` line says how many of the creature's visit keys have ever been
checked. Issue #317 adds the breakdown behind that figure. It reads the same
screen history, is reporting only, and changes nothing about the sweep order.
The `sweep:` percentage and strict pass semantics are unchanged.

- **Lifetime coverage** (`lifetime:`, `never:`) counts the hidden neurons and
  edge visits the creature carries now that have a record in any corpus epoch,
  split into neurons and edge visits (an eligible pair is two visits, #309). `never:` counts the present keys with no
  record at all. Records for keys no longer on the creature are ignored. These
  are historical figures, not a current-corpus score: a neuron checked against
  last month's training data counts here.
- **Staleness** (`staleness:`) buckets each checked key by the corpus epochs
  since its last recorded visit: `0` for the current epoch, then `1`, `2-4` and
  `5+`. The only chronology the store records is the earliest record filed under
  each named epoch, so an age is given only when that establishes it. An epoch
  with no records yet has no place in the chronology, and its absence is not
  evidence that it is the newest, so while the current epoch has no records every
  checked key is `unknown`. Epochs first seen in the same second are tied, and
  the corpus identity is never used to break the tie: a key whose newest epoch is
  tied with an epoch the key was not checked in, and every key not checked in the
  current epoch when the current epoch is itself tied, is `unknown`. A key
  checked in the current epoch is `0` whatever else is tied. Also `unknown`: a
  key with a record under an unnamed epoch, and a key whose last epoch sorts
  after the current one. `oldest` is the largest age among the dated keys.
- **Never-checked keys are never stale.** Topology added since the last epoch
  has no record, so it is counted only by `never:`.
- **Visit origins** (`origin:`) split this run's visit attempts by the store as
  it stood when the run opened. `first-ever` counts first attempts on keys with
  no record in any epoch. `prior-epoch revisits` counts first attempts on keys
  with a record in an earlier epoch but none in the current one. `current-epoch
  revisits` counts attempts on keys checked in the current epoch when the run
  opened (the existing revisit figure), plus repeat attempts within this run on
  a key it had already reached. The three sum to the run's visit attempts.
- **Ordering** (`ordering:`) names the strategy, seed and unchecked-first flag
  the run actually used. The seed shown is the corpus-derived one
  (`exploration_seed` of the training corpus identity) unless `--seed` was
  given; see [Corpus-seeded exploration](#corpus-seeded-exploration).
- **Unavailable.** If the screen log cannot be read, or an unreadable legacy
  `screens-<identity>` directory had to be skipped so the history is incomplete,
  `lifetime:` renders `unavailable (reason)` in place of the three lines, the
  `origin:` line is omitted, and the line says that lifetime coverage, staleness
  and visit origins are unknown. A key with no record in the records that were
  read might have its record in the directory that was skipped, so neither
  never-checked nor first-ever can be claimed. The run carries on with the
  current-epoch coverage it could read: pruning and publication are unaffected.

`coverage.txt` is pasted verbatim into the commit description, so these lines
reach it without any change to GRQ. The fields are listed under
[The GRQ commit-description contract](#the-grq-commit-description-contract).

### One snapshot, four surfaces

A GRQ-sampler commit once reported `sweep 10338/55649 (18.6%)` in its subject
and `13481/55649 (24.2%)` in its body, with nothing to say which was which
(#171). Neither figure was wrong: they were **two snapshots**. The `ockham`
check-in tag is stamped the moment an accept publishes `best.json`, and the run
keeps screening afterwards — in the coverage tail a replay accept opens (#91),
or in the sweep a search accept rebuilds over the changed creature — so the
description written when the run ended counted everything screened after the
cut, and the subject still carried the figure at the cut.

Ockham now measures coverage **once**, after the final accepted creature is
selected, and renders every published figure from that one snapshot:

- the subject clause comes from `Coverage::subject_clause`, so the subject and
  the description share one numerator, one denominator, one epoch identity and
  one percentage calculation — the only way they could disagree is by being
  handed different snapshots;
- the check-in tag is re-stamped from the final snapshot before the run exits,
  whatever ended the search. It was previously re-stamped only after a coverage
  tail, which left every **search** accept publishing the figure at its cut;
- the snapshot names the creature it was measured over, so the hidden count,
  the synapse count and the `sweep:` denominator they add up to are provably of
  one creature — an accept that rewires the topology changes both the
  denominator and the visit keys inside it, and the `snapshot:` line is what
  makes that one legible state rather than two mixed.

Distinct semantics stay distinct: `sweep:` is **unique** visit coverage of the
current epoch, `passes:` counts **strict** sweep completions, `rescan:` counts
**visit attempts** and the creature-equivalent passes they add up to, and
`history:` is cumulative across every epoch. One snapshot means one moment, not
one number.

```mermaid
flowchart TD
    A["accept publishes best.json<br/>(working figure, superseded)"] --> K["run keeps screening<br/>coverage tail or rebuilt sweep"]
    K --> F["final snapshot:<br/>coverage over the creature<br/>the run finished on"]
    F --> R["CoverageReport"]
    R --> S["subject_clause<br/>→ re-stamped ockham tag"]
    R --> D["description<br/>→ coverage.txt"]
    R --> J["serialised<br/>→ coverage.json"]
    F --> V["journal coverage record<br/>→ ockham report"]
```

### Unchecked-first selection

With thousands of hidden neurons and roughly a hundred screened per run,
independent runs re-screen the same neurons by chance and coverage crawls.
`--unchecked-first` fixes that at selection time, one layer above the ordering
strategies: coverage is per-fleet state, while a strategy must stay reproducible
from `(--seed, --ordering, --ordering-random-quota)` alone.

The still-unvisited tail is **partitioned**, never filtered — it stays a
permutation of the same UUIDs, so a run that exhausts the never-screened block
rolls straight into re-screening the stalest neurons instead of stopping:

- **block A** — visits with no screen record under the current corpus. It
  alternates, slot by slot starting with the priority stream, between two
  streams over the same visits:
  - the **priority stream** — the ordering strategy's order, with the
    [ranked synapses](#ranked-edges) (#308) at the head of the synapse half and
    [old-corpus wins](#old-corpus-priority) moved to its front;
  - the **age stream** — never-visited-in-any-epoch first, then longest since
    last screened across every corpus epoch (from the full fleet screen history
    in the learnings cache), ties by explore key. With no readable history it is
    just the explore-key order;
  - a visit already taken by one stream is skipped by the other;
- **block B** — visits already screened in the current epoch, oldest-screened
  first. It follows all of block A.

Old-epoch screen records are scheduling evidence only: they feed the age stream,
never move a visit out of block A, never count as current-epoch coverage, and
never suppress or accept a cut.

```mermaid
flowchart LR
    O["ordering-strategy tail"] --> S{"screen record<br/>under this corpus?"}
    S -->|no| A["block A — unchecked"]
    S -->|yes| B["block B — recycled,<br/>oldest screened first"]
    A --> P["priority stream<br/>strategy order, old-corpus wins first"]
    A --> G["age stream<br/>never visited, then longest since screened"]
    P -->|"slots 1, 3, 5, …"| M["block A order<br/>alternating, duplicates skipped"]
    G -->|"slots 2, 4, 6, …"| M
    M --> V["visitation order"]
    B --> V
```

The flag defaults to on with `--learnings-dir` and off without it: with no
screen store there is no coverage state to prefer, so nothing is partitioned
into blocks A and B. The walk is then the seeded order with the same alternation
between the strategy order and the age order (never-visited and longest-unvisited
first when a cache supplies history, explore-key order otherwise), so a long
ranked prefix cannot take a whole short budget. The `permutation_identity` in the
journal is hashed **before** this reorder, so `--ordering` comparisons stay
valid; the `start` record carries `unchecked_first` so a run is reconstructable.
Known-failure skips still apply on top; a tag never skips a neuron (#87).

### Corpus-seeded exploration

Unless `--seed` is given, the sweep seed is `exploration_seed(corpus identity)`:
the first 8 bytes of a domain-separated SHA-256 of the training corpus
identity. It is not drawn from the clock or the process, so every run over the
same corpus walks the same order on any host, and a new corpus scrambles it. An
explicit `--seed` still overrides it; the seed is printed and journalled, so
passing a recorded seed back as `--seed` replays the order.

The random control order of hidden neurons and the unranked synapse visits are
not shuffled. Each visit is ordered by `explore_key(seed, visit key)` — SHA-256
over a domain tag, the seed and the visit's own key (hidden UUID or synapse
visit key), ties by key. The whole walk therefore does not depend on how the
creature file enumerates neurons or synapses, or on process, host or restart.
Under the random control the hidden neurons and the unranked synapse visits
share one explore-key stream, so adding or removing a visit cannot move two
survivors against each other, whatever their kinds; with no screen history the
unchecked-first layer keeps that order too. The priority layer is placed by
counts: the ranked synapse prefix (#308) keeps the synapse slots of the even
neuron/synapse interleave, a ranking strategy's neuron order keeps that
interleave, and the priority/age alternation takes turns. So a topology edit can
shift a ranked edge, a strategy-ranked neuron, or a visit whose screen history
places it in the age stream, against the explore-key visits around it. This is a
known limit, not a guarantee: with non-empty history, removing one unrelated
visit can swap two survivors whose own priority and history did not change,
because the alternation gives each stream a fixed share of slots, and a share
cannot be both bounded and independent of the visit counts.

A sweep rebuilt after an accept or after exhausting the walk keeps the same
seed, so the survivors keep their order; coverage still advances because what
this run screened moves to the recycled block. With unchecked-first off, the
visits this run already reached move behind the unvisited ones instead, and
the exploration alternation above still applies.

Between replay passes the run yields to the sweep: after each replay pass that
does not finish the replay stage, it fills and screens one sweep batch before
the next pass. Ranked-edge wins replay one per pass, so a long list of them —
old-corpus hypotheses included — can no longer spend the whole budget before the
sweep starts.

```mermaid
flowchart LR
    C["training corpus identity"] --> E["exploration_seed<br/>(--seed overrides)"]
    E --> K["explore_key(seed, visit key)<br/>per hidden UUID / synapse visit"]
    K --> P["priority stream<br/>strategy order, ranked edges,<br/>old-corpus wins first"]
    K --> G["age stream<br/>never visited, then longest<br/>since screened, ties by key"]
    P --> A["block A — alternating,<br/>priority first"]
    G --> A
    A --> B["block B — screened this epoch,<br/>stalest first"]
```

No scoring, screening threshold or acceptance rule changed, and there is no new
flag.

### Old-corpus priority

Unchecked-first says *do not repeat work*; this says *guess better about what is
left* (#88). GRQ regenerates the training corpus before every run, so the
`corpus-<identity>/` verdicts of earlier corpora are never consulted again even
though the fleet paid full-corpus scoring for every one of them. A hidden neuron
one of those corpora **removed** — and that is still on the incumbent, still
unchecked against the corpus in hand — was removable under at least one set of
training data, which makes it a better first guess than a neuron with no history
at all.

So Ockham reads every sibling `corpus-*` directory under `--learnings-dir` and
moves that set to the front of the **priority stream**, so the winners lead
block A's priority slots and take at most every other slot of block A (the age
stream has the rest):

- **qualifying** — *any* foreign-corpus record for the uuid is `Accepted`, or is
  a *confirmed but not applied* win: a `Rejected` record whose measured
  individual `fullDelta` beat `--min-improvement`, which lost its cohort to a
  better candidate rather than failing (#52). One corpus rejecting later does
  not cancel another corpus's win — that would be per-corpus suppression
  crossing corpora, which is precisely what this hint must not do;
- **still there** — the uuid is a hidden neuron of the current incumbent;
- **not yet checked here** — no screen record naming this run's
  `corpusIdentity`. Screening itself stays cross-corpus (#76): this filter only
  decides what to look at *first*, and it never changes how coverage is counted;
- **ordered** — best measured full-corpus delta first, applied cuts ahead of
  confirmed-only ones, recency and uuid breaking ties, so every host in the
  fleet builds the same queue.

Old data is a hint, never proof. A prioritised neuron passes the sampled screen
and full-corpus scoring exactly as any other candidate does, and nothing read
from another corpus can suppress or accept a cut — a foreign `Rejected`
does not deprioritise anything either, because failure suppression stays
per-corpus. A fault in one foreign directory is warned and skipped, so a single
truncated line costs that corpus's hint and nothing else.

```mermaid
flowchart LR
    P["sibling corpus-*/ verdicts"] --> Q{"accepted, or<br/>confirmed Δ &gt; min?"}
    Q -->|no| X["not a hint —<br/>old rejections never demote"]
    Q -->|yes| R{"still on the incumbent<br/>and unchecked here?"}
    R -->|no| X
    R -->|yes| F["lead the priority stream,<br/>best Δ first —<br/>every other slot of block A"]
    F --> V["screen → full corpus<br/>(unchanged gates)"]
```

The flag defaults to on with `--learnings-dir` and off without it, and
`--old-corpus-first=false` disables it. The count moved to the front of the priority stream is logged
beside the coverage line — `coverage: 7 neuron(s) prioritised from older corpus
caches (#88)` — so the reordering is observable in every run's log.

`Sweep::prefer` moves the hint to the front of the unvisited tail,
and the result has the same order as before: the hints lead in list order and
everything else keeps its place. Only the cost changes (Issue #334): the old
code rescanned and shifted the tail once per hint, O(visits × hints). Now a
list of up to sixteen hints is applied in place, one scan of the tail per hint
and one compaction with no allocation, and a longer list takes one pass over
the tail, linear in the visits plus the hints. To time it, run
`cargo run --release --example sweep_prefer_bench`.

Capped rankings — the neighbourhood proposals and the individuals `--max-full`
sends to full scoring — choose their kept prefix by partition and sort only that
prefix, via `select::sort_capped_by` (#335). The result is the same as a full
sort then a truncate, equal keys included. Short lists, caps that keep more than
a quarter of the list, and NaN keys still take the full sort. The merge partners
(`--merge-max-partners`) and the confirmed-winner pool stay on the full sort:
the bench found no benefit there, since no partner list in its default-config
fixtures reached the 64-item threshold, and the pool's cap keeps nearly all of
it. To time it, run `cargo run --release --example capped_rank_bench`.

#### Historical results are evidence; the current scorer is truth

A corpus epoch change resets *coverage*, and it must not throw away what the
fleet has already paid to learn (#101). Every learning is kept and read across
epochs, stamped with the corpus that established it — `load_prior_corpora`
returns the record and its epoch together, so the cache is longitudinal history
rather than a single generation of verdicts. The epochs are logged on every run
that has them:

```text
prior corpora: 46 verdict(s) from /fleet/learnings across 3 historical epoch(s),
  read as priority and replay hypotheses
  history: corpus 6fc028da266d6c51 — 31 verdict(s)
```

That evidence is put to work as a **replay hypothesis** as well as an ordering
hint. A cut an older epoch confirmed is the best guess the fleet has about the
new corpus, so the replay stage takes it up before the sweep starts — and
re-scores it against the corpus in hand, which is the only thing that may accept
it. Three rules keep evidence from becoming truth.

- **An old winner is replayed, never applied.** It enters the replay stage
  behind this corpus's own confirmed wins, is full-corpus scored here, and is
  filed as this corpus's `Accepted` or `Rejected` on the result. A run whose
  scorer says no cuts nothing.
- **An old failure suppresses nothing.** It is not a replay hypothesis and it is
  not a priority, and it never skips a current-epoch visit: the neuron is
  screened on its merits as though the fleet had never seen it. Only *this*
  corpus's fresh `Rejected` suppresses, and only for `DEFAULT_RETRY_AFTER_SECS`.
- **A current-corpus verdict settles it.** Once this corpus has scored the uuid,
  history stops proposing it: an `Accepted` or confirmed record is replayed from
  this corpus's own cache, and a `Rejected` one is the current answer, which
  older evidence does not overrule.

```mermaid
flowchart LR
    H["historical epoch verdict"] --> K{"scored by<br/>this corpus?"}
    K -->|yes| N["this corpus decides —<br/>history stays silent"]
    K -->|no| W{"accepted, or<br/>confirmed Δ &gt; min?"}
    W -->|no| E["eligible again —<br/>screened on its merits"]
    W -->|yes| R["replayed early<br/>as a hypothesis"]
    R --> S["full-corpus score<br/>against this corpus"]
    S -->|beats min| A["accepted here"]
    S -->|does not| J["rejected here"]
```

Both channels ride on `--old-corpus-first`: with it off the run reads nothing
historical, replaying and prioritising only what this corpus has measured. The
replay log line counts what came from where — `replay: 3 of 3 known
win(s) still on incumbent (1 applied elsewhere, 0 confirmed only, 2 from older
corpus epochs — re-scored here)`.

## Where this sits in the literature

Structured pruning of trained networks is one of the best-studied problems in
the field, and Ockham is a deliberately simple member of that family rather than
a new idea. The central question is not untested: it is decades old and largely
confirmed, which is good news for the razor. This section records the published
prior art each mechanism above already implements, and the one place the
literature says Ockham is most exposed.

```mermaid
flowchart LR
    O[activation statistics] -->|"OBD / OBS / Molchanov saliency"| A[mean-activation ablation]
    A -->|"Nagel bias correction, ThiNet"| B[downstream compensation]
    B -->|"Srinivas & Babu"| C["exact IDENTITY collapse"]
    C -->|"racing, F-Race, successive halving"| S[5% sampled screen]
    S -->|"Rissanen MDL, Hinton & van Camp"| F[full-corpus accept]
    F -->|"Frankle & Carbin, Dense-Sparse-Dense"| O
    F -.->|"Dwork, Blum & Hardt — the caveat"| X[adaptive overfitting]
```

### Removing structure from a trained network

The core question — whether deleting structure from an already-trained network
can improve it — is **Optimal Brain Damage** (LeCun, Denker & Solla, 1989) and
**Optimal Brain Surgeon** (Hassibi & Stork, 1993). Both rank a parameter by a
saliency estimate of the loss change its removal would cause: OBD from the
diagonal of the Hessian, OBS from the full inverse Hessian. The modern form of
the same criterion is a Taylor expansion of the loss around the trained weights
(Molchanov et al., 2017, 2019).

Ockham's [mean-activation ablation](#mean-activation-ablation) is the
**zeroth-order** member of that family. It uses no derivative of the loss at
all — only the measured mean activation — and then asks the scorer what actually
happened. First-order (gradient) or second-order (Hessian) saliency would rank
candidates better, but each order costs another corpus pass and a gradient the
external scorer does not expose. The order Ockham operates at is therefore a
deliberate cost choice, and closing part of that gap without gradients is
exactly what [candidate ordering](#candidate-ordering) measures.

### Compensating downstream after a removal

Folding a removed unit's mean activation into downstream biases is **bias
correction** (Nagel et al., 2019), where the expected error an approximation
introduces is absorbed by the following layer's bias. Reconstruction-based
pruning (**ThiNet**, Luo et al., 2017) attacks the same problem from the other
side by re-fitting the surviving weights to reproduce the next layer's response.

### Folding redundant and identity structure

Exact `IDENTITY` collapse and the removal of functionally redundant units is
**data-free parameter pruning** (Srinivas & Babu, 2015), which merges neurons
computing the same function and rewires their outgoing weights. That is the same
algebraic move as [exact cleanup](#exact-cleanup), restricted there to the cases
Ockham can prove rather than estimate, where the proof may use the corpus for
`IF` signs (the pre-pass itself is delegated to
core's `compact_creature`).

[Correlated-neuron merging](#correlated-neuron-merging) is the *measured* half
of the same idea: Srinivas & Babu identify duplicates from the weights alone,
while Ockham identifies them from sampled behaviour and lets the full-corpus
scorer settle whether the pair really was one neuron. The candidate generation
borrows the locality-sensitive hashing of **Indyk & Motwani** (1998) — the sign
signature and its bands are the SimHash construction of **Charikar** (2002) — so
near-duplicates are found without ever building the `N × N` matrix.

### Iterating: the compounding hypothesis

Prune, retest, then prune again from the survivor is the **lottery-ticket**
procedure (Frankle & Carbin, 2019) and **Dense-Sparse-Dense** training (Han et
al., 2017). Both report that iterated pruning leaves the model better than it
found it, which is direct published support for Ockham's central bet.

### The name is formalisable

Ockham's razor has a mathematical counterpart: **minimum description length**
(Rissanen, 1978). A model is scored by the cost of describing the model plus the
cost of describing the data given that model, so simpler structure is preferred
only where it does not cost accuracy. Hinton & van Camp (1993), *Keeping neural
networks simple by minimising the description length of the weights*, applies
MDL directly to network weights.

That is the shape of the growth gate. `growth_units` — `hidden + synapses / 10`,
the unitless quantity the scorer multiplies by its growth-cost knob
(`costOfGrowth` in NEAT-AI, `growthCost` in `NEAT-AI-scorer`) — is the
model-description term; the scorer's error over the corpus is the
data-given-model term. Accepting a cut only when the authoritative full-corpus
score improves is an MDL trade-off with the scorer supplying both terms. Citing
MDL turns the pun into a principle: `costOfGrowth` is a complexity penalty with
a formal justification, not a taste for small networks.

### Screening on a sample before confirming on the corpus

Testing many candidates cheaply and confirming only the survivors is **racing**
(Maron & Moore, 1994) and **F-Race** (Birattari et al., 2002); allocating the
budget by repeatedly discarding the worst half is **successive halving**
(Jamieson & Talwalkar, 2016). Ockham's
[5% screen](#sampling-and-authoritative-promotion) is the simplest possible
member of that family — one round, one rate — and it keeps the invariant those
methods rely on: a sample may reject or promote a candidate, but only the full
corpus may accept one.

### The caveat this README must carry

The stated hypothesis — many individually tiny, scorer-verified pruning wins may
compound into a material improvement — is precisely the hypothesis that fails
under evaluation noise. Every accept is selected against the same corpus, so
tiny wins accumulate **bias as readily as skill**: the adaptive-overfitting
results (Dwork et al., 2015, *The reusable holdout*; Blum & Hardt, 2015,
*The Ladder*) show that a long sequence of decisions taken against one held-out
set ends up measuring the set rather than the model.

Ockham accepts even tiny full-scorer local wins by design — `--min-improvement`
defaults to `1e-6` — so of the sibling experiments it carries the largest
exposure to this failure mode. The known remedy is a Ladder-style gate: accept
only when the improvement exceeds the previous best by more than the scorer's
noise floor, which turns an unbounded run of micro-accepts into a bounded number
of real ones. Ockham does not implement that gate today. It is documented here
so a compounding result is read with the right suspicion, and so the scorer's
noise floor is measured before it is trusted.

## Usage

```bash
neat_ai_ockham <creature.json> <training-data-dir> [OPTIONS]
neat_ai_ockham report <experiments.jsonl> [...]
neat_ai_ockham train-ordering <candidates.jsonl> [...] --out <model.json>
neat_ai_ockham --help
```

Common options:

| Flag | Default | Purpose |
|---|---:|---|
| `--timeout-seconds` | `2700` | Wall-clock optimisation budget. |
| `--candidates` | `100` | Candidates per sampled sweep batch. |
| `--screen-sample-rate` | `0.05` | Sample rate used only for screening; `0` disables it. |
| `--screen-stages` | none | Progressive screening ladder: ascending `rate[:margin]` stages, e.g. `0.0025:0.02,0.01,0.05`. Omitted, the screen is one stage at `--screen-sample-rate` — the control. See [Progressive screening](#progressive-screening). |
| `--screen-reject-margin` | `0.01` | Early-rejection margin for a ladder stage that names none: a sampled Δ at or below its negation is rejected there instead of re-tested. Refused without `--screen-stages`, where it would do nothing. |
| `--screen-threshold` | `0` | Sampled Δscore required for promotion. A [ranked edge](#ranked-edges) is promoted unless its Δ is at or below `-margin` (the stage's reject margin, or `0.01`); a laxer threshold still applies. |
| `--stats-sample-records` | `100000` | Records sampled for hidden-neuron and input activation statistics; `0` scans the whole corpus. See [Activation statistics](#activation-statistics). |
| `--merge-correlation` | none | Propose removing one of two hidden neurons whose sampled behaviour correlates at least this strongly, compensating through the survivor; see [Correlated-neuron merging](#correlated-neuron-merging). Omitted: merging is off and no probes are retained. A threshold only proposes — the full scorer still decides. |
| `--merge-probes` | `64` | Probe activations retained per hidden neuron for merge signatures. |
| `--merge-band-bits` | `8` | Minimum signature bits a pair must share to be compared at all; widened automatically on a large creature so the comparison count stays linear in the neuron count. |
| `--merge-max-bucket` | `48` | Neurons compared pairwise inside one signature bucket. Members beyond it are reported, never dropped quietly. |
| `--merge-max-partners` | `3` | Merge proposals kept per removable neuron. |
| `--max-full` | none | Cap sampled winners sent to full scoring (highest sample Δ first). |
| `--learnings-dir` | none | Shared full-corpus prune-verdict cache. Omitted: do not read or write. |
| `--learnings-host` | hostname | Per-host jsonl label (unqualified `$HOSTNAME` / `$HOST` / `hostname`). |
| `--learnings-replay` | `0` | Max known-win UUIDs to replay before the random sweep; `0` = all still present on the incumbent. |
| `--max-consecutive-scorer-failures` | `3` | Abort after this many consecutive scorer failures. |
| `--min-improvement` | `1e-6` | Strict authoritative improvement required locally. A [ranked edge](#ranked-edges) needs only a strictly higher full-corpus score. |
| `--scan` | `on` | Run the exact full-corpus [feasibility scan](#exact-feasibility-scan) ahead of the sampled screen. A bare `--scan` turns it on; `--scan=false` runs the screen-only control (the `=` form is required). |
| `--scan-block-records` | `8192` | Records held in one scan activation-cache block. Sizes the scan's working set at `records × neurons × 4` bytes per block. |
| `--seed` | corpus-derived | Sweep seed. When absent it is `exploration_seed(corpus identity)` — the first 8 bytes of a domain-separated SHA-256 of the training corpus identity — so every run over the same corpus walks the same order on any host and a new corpus scrambles it. An explicit value overrides it; the seed is printed and journalled, so passing a recorded seed back replays the order. |
| `--unchecked-first` | on with `--learnings-dir`, off without | Screen never-checked neurons first, then recycle the stalest; see [Unchecked-first selection](#unchecked-first-selection). Set `--unchecked-first=false` to skip the coverage blocks; the seeded walk still alternates with the age order, so a short budget reaches past a long ranked prefix. |
| `--old-corpus-first` | on with `--learnings-dir`, off without | Read what older corpus epochs learnt: check the hidden neurons they once removed before the rest, and replay their confirmed winners early as hypotheses; see [Old-corpus priority](#old-corpus-priority). Evidence only — every one is re-scored against the current corpus, and no historical record can suppress or accept a cut. Set `--old-corpus-first=false` to disable. |
| `--ordering` | `random` | Named candidate ordering; see [Candidate ordering](#candidate-ordering). |
| `--ordering-random-quota` | `0`, `0.1` for `learned` | Fraction of sweep slots reserved for the random control, in `[0, 1)`. A `learned` run reserves one visit in ten unless the flag says otherwise, so a fitted model cannot permanently starve the candidates it ranks last. |
| `--ordering-model` | none | Fitted ranking model for `--ordering learned`, built by `train-ordering`; see [Composite and learned priority](#composite-and-learned-priority). Ranking only — the scorer still decides what survives. |
| `--candidate-log` | none | Append one candidate feature/outcome row per scored candidate, as offline training data. Omitted: write nothing. |
| `--group-cuts` | off | Also propose bounded structural neighbourhoods — chains and low-fan-out branches cut as one candidate; see [Structural neighbourhood group cuts](#structural-neighbourhood-group-cuts). Experimental, opt-in, and no bypass: a group faces the same screen and the same full-corpus scorer. |
| `--group-max-size` | `4` | Hidden neurons in one group proposal, `2`–`8`. A size outside that range is refused rather than clamped. |
| `--group-proposals` | `8` | Group proposals offered per sweep batch, best-ranked first. |
| `--no-exact-cleanup` | off (the pre-pass runs) | Skip the exact structural cleanup pre-pass; see [The exact cleanup pre-pass](#the-exact-cleanup-pre-pass). The pre-pass removes only structure it can prove redundant (for `IF` branches, proof may come from one stream of the training corpus, valid for that corpus only), before the first sampled screen. It costs, when the creature has an `IF` it can check, one corpus stream (a forward pass per record, stopping early once no `IF` can still be decided) and one full score more than a run without it (the original and the compacted creature are each scored once), the score only when the pass changed something — skip it to measure what it buys. |
| `--max-experiments` | none | Optional experiment cap in addition to timeout. |
| `--scorer` | `rust_scorer` | NEAT-AI-scorer binary. |
| `--scorer-arg` | none | Extra scorer argument; repeatable. `--scorer-arg=--cohort` (the `=` form is required) turns on cohort scoring, see [Cohort scoring through the scorer](#cohort-scoring-through-the-scorer). |
| `--global-champion` | none | Latest champion JSON for the re-entry comparison. |
| `--output-dir` | `.` | Output workspace. |

The supplied creature is never modified in place.

### Cohort scoring through the scorer

`--scorer-arg=--cohort` (the `=` form is required, because a bare `--scorer-arg --cohort` is read as an unknown Ockham flag) hands NEAT-AI-scorer's cohort mode (stSoftwareAU/NEAT-AI-scorer#683) to every scorer call, so a batch of near-clone candidates is scored as one union network. Ockham logs the scorer's `[cohort]` note, a hosted batch as a detail line and a fallback as a warning, and never changes a score because of it. Cohort scores rank and screen only: before `best.json` is written, the winner is re-scored against the incumbent by the ordinary scorer (the same arguments without `--cohort`), and a win it does not confirm is not published. The exact-cleanup pre-pass (on by default) scores the original and the compacted creature with the ordinary scorer too, because it may publish the compacted creature to `best.json`; each call holds one creature, so cohort mode would save nothing there. The population re-entry comparison (`--global-champion`) is scored by the ordinary scorer too, so `population-candidate.json` never rests on a cohort score. The confirmation is a scorer call of its own: the run's time budget reserves its measured cost before it sizes a cohort, and starts no cohort that it cannot also confirm. On hostable synthetic shapes, with that confirmation charged, it measured 0.15–0.53× the wall time with rank and win parity; when the scorer falls back it costs 10–29% extra. Details and the benchmark (`cargo run --release --example cohort_scoring_bench`) are in [docs/cohort-scoring-experiment.md](docs/cohort-scoring-experiment.md).

## Candidate ordering

An ordering decides only **which hidden neuron is tested sooner**. It never
declares a neuron safe to remove, and it never weakens a gate: every candidate
still passes `creature.validate()`, the sampled screen and full authoritative
scoring exactly as it does under the random control.

| `--ordering` | Ranking signal (earliest first) |
|---|---|
| `random` | Seeded permutation — the control, and the default. |
| `low-variance` | Lowest activation variance (nearly constant neurons). |
| `low-mean-abs` | Lowest mean absolute activation (quietest neurons). |
| `narrow-range` | Smallest activation range (`max - min`). |
| `low-outgoing-contribution` | Smallest `mean_abs_activation × Σ abs(outgoing weight)`. |
| `low-fan-out` | Fewest outgoing synapses (smallest structural blast radius). |
| `high-growth-saving` | Largest growth-unit saving per removed structure. |
| `identity-first` | `IDENTITY` neurons — exact-fold opportunities. |
| `cascade-saving` | Largest **cascade-aware** growth-unit saving; see [Cascade-aware structural saving](#cascade-aware-structural-saving). |
| `cascade-risk-ratio` | Least `mean_abs_activation × Σ abs(outgoing weight)` per cascade growth unit. |
| `low-output-sensitivity` | Least **downstream output sensitivity**; see [Downstream output sensitivity](#downstream-output-sensitivity). |
| `low-estimated-effect` | Least `mean_abs_activation × output importance` — how loud the neuron is, scaled by how much of that reaches the outputs. |
| `composite` | Highest hand-built **expected pruning value**: every signal above read together; see [Composite and learned priority](#composite-and-learned-priority). |
| `learned` | The same economics with `P` from a fitted model (`--ordering-model`). |

Every strategy starts from the seeded, hash-keyed random order (each visit
sorted by `explore_key(seed, visit key)`, not shuffled) and then applies a
**stable** sort by its ranking key, so ties keep an unbiased random order and
the whole visitation order is reproducible from `(--seed, --ordering,
--ordering-random-quota)`. The permutation identity recorded in the journal
covers all three.

`--ordering-random-quota` reserves that fraction of visitation slots for the
random control, so a ranking can be mixed with deliberate exploration:

```bash
neat_ai_ockham creature.json training/ \
  --seed 42 --ordering low-variance --ordering-random-quota 0.2
```

The optimisation target is **cumulative local improvement**, not one large
deletion. A ranking earns its place by reaching a productive chain of tiny
scorer-verified wins sooner — which is what the report below measures.

```mermaid
flowchart LR
    S[seed] --> P[hash-keyed random order]
    P --> R{ordering}
    R -->|random| V[visitation order]
    R -->|ranked| K[stable sort by signal] --> Q[blend random quota] --> V
    V --> G["creature.validate()"] --> C[sampled screen] --> F[full scorer]
    F --> A[accept only on authoritative win]
```

The default ordering changes only if benchmark evidence shows better
scorer-verified improvement economics. Until then `random` stays the default and
remains available as the control for every comparison.

## Soft-gate experiment archive

The #262 soft-gate investigation did not establish representative optimisation
benefit. Its optional runtime implementation was removed because it had not
justified its maintenance cost. The [archived protocol, negative smoke results
and historical replay command](docs/experiments/soft-gate-v1.md) preserve the
investigation without adding a production command. Representative comparison
remains unperformed; the synthetic evidence supports no benefit claim. The
protocol's [representative run section](docs/experiments/soft-gate-v1.md#representative-run-private-not-yet-performed)
gives the commands for running it privately on one mature creature and its
corpus.

## Cascade-aware structural saving

Cutting one hidden neuron strands structure on both sides of it. A neuron that
fed only the cut neuron now feeds nothing; a neuron the cut neuron was the only
source for now folds to a constant. The ablation already removes that structure
recursively **after** a candidate is built — `cascade-saving` asks how much it
would remove **before** any scorer time is spent on the candidate.

The dry run is topology only and never touches the incumbent: it indexes the
creature once, then applies the same two exact rules the cleanup applies until
nothing more is strandable.

```mermaid
flowchart LR
    C[incumbent] --> I[index once per creature]
    I --> D["dry-run cut of neuron N"]
    D --> R1{"non-output with<br/>no outgoing?"}
    D --> R2{"hidden with<br/>no incoming?"}
    R1 -->|remove| D
    R2 -->|"fold to constant,<br/>remove"| D
    D --> E["estimate: hidden, folded,<br/>synapses, growth_units"]
    E --> O[ordering key]
```

Both rules only ever remove structure, so the fixpoint does not depend on the
order they are applied in: the estimate for a creature and a cut is the same on
every run and under any listing order. Estimates are built once per creature and
reused for every candidate, so ranking a whole sweep costs one index and no
clone of the creature.

Structure the transform would refuse is predicted too. An aggregate or unknown
squash, an aggregate fold target and a typed edge each make the ablation fail
closed, so a cut the razor could never build is reported as saving nothing and
ranks last — it keeps its place in the sweep, because the constant substitution
may still propose a candidate for it.

`high-growth-saving` counts only the neuron and the synapses touching it, so a
neuron with many edges outranks a chain head with two — even when cutting the
chain head takes five neurons with it. `cascade-saving` sees the chain.
`cascade-risk-ratio` divides the downstream sensitivity
`mean_abs_activation × Σ abs(outgoing weight)` by the cascade saving, so a quiet
cut that removes a lot of structure is tried before a loud one that removes
little.

```bash
cargo run --release --example cascade_ordering_bench
```

On a synthetic creature of 2,000 lone hidden neurons and 200 five-neuron chains,
the first 200 visits are worth — scored by putting every visited neuron through
the real ablation and its recursive cleanup, not by the ranking key:

| `--ordering` | Growth units in 200 visits | Per visit |
|---|---|---|
| `random` | 543.8 | 2.72 |
| `high-growth-saving` | 260.0 | 1.30 |
| `cascade-saving` | 1120.0 | 5.60 |
| `cascade-risk-ratio` | 1120.0 | 5.60 |

Building the order is a once-per-sweep cost, and the dry run pays for itself
against the ranking it replaces: at 7,000 hidden neurons and 19,200 synapses,
`cascade-saving` builds its order in 184 ms against `high-growth-saving`'s
232 ms.

The estimate is a **prioritisation signal only**. It reasons about topology and
knows nothing of aggregate squashes, typed synapses or behaviour: a candidate it
ranks first is cut by core whatever it is wired into — typed roles are rewritten
(#182) and an aggregate target is converted, folded or approximated (#196, #197
and #200), which is why neither `unsafe-topology` nor `aggregate-squash` is a
blocked reason any more — but it can still lose. Only the full-corpus scorer
accepts a cut — so every accept journals what the dry-run
predicted beside what the accepted creature actually removed:

```json
{"record":"cascade","kind":"individual","cuts":1,"estimated_hidden":3,
 "estimated_synapses":4,"estimated_growth_units":3.4,"actual_hidden":3,
 "actual_synapses":4,"actual_growth_units":3.4}
```

`report` folds those records into `cascadeAccepts`,
`cascadeEstimatedGrowthUnits`, `cascadeActualGrowthUnits` and
`cascadeEstimateRatio`. A ratio below `1.0` means the accept removed less than
the dry run predicted — an exact IDENTITY collapse rewires an edge the topology
said would go, and a constant substitution keeps one — and a signal that drifts
from what the razor really removes is a signal to stop paying for. The record is
written on every accept, whatever ordering the run used, so the control runs
measure the predictor too.

## Downstream output sensitivity

A neuron can fire hard and still change nothing. The weights and topology
between it and the outputs may attenuate everything it produces, and activation
statistics cannot see that: they measure how loud a neuron is, not whether
anything downstream listens. `low-output-sensitivity` and `low-estimated-effect`
ask the second question 🪒

```text
importance(output) = 1
importance(N)      = Σ abs(weight(N → child)) × importance(child)

estimated_effect(N) = mean_abs_activation(N) × importance(N)
```

The estimate is topology only and never touches the incumbent. The creature is
indexed once, condensed into its strongly connected components, and importance
is propagated backwards from the outputs through those components in reverse
topological order — `O(neurons + synapses)` work per creature, no scorer calls,
and no clone of the creature.

```mermaid
flowchart RL
    O["outputs<br/>importance = 1"] --> L3["Σ abs(w) × importance(child)"]
    L3 --> L2["Σ abs(w) × importance(child)"]
    L2 --> L1["importance(N)"]
    L1 --> E["× mean_abs_activation(N)"]
    E --> K["ordering key<br/>lowest screened first"]
```

`low-outgoing-contribution` is the one-layer special case of the same idea:
`mean_abs_activation × Σ abs(outgoing weight)` is `estimated_effect` with every
child's importance pinned at `1`. It therefore sees a dead edge only where that
edge touches an output, while the backward propagation keeps multiplying all the
way to the score — the difference the benchmark below measures.

Recurrent and otherwise cyclic topology is handled **conservatively**. A cycle
has no first-order fixpoint a single backward pass can read, so every member of
a cyclic component takes the largest importance any member sends out of that
component: a loop is never ranked as dead wood merely because it could not be
resolved, and the answer does not depend on which member the walk entered by.
Outputs anchor the recursion at `1` and are never propagated through. A weight
product too large to represent, and a neuron the estimate does not cover, rank
**last** rather than first — missing importance data never removes a neuron from
the sweep.

```bash
cargo run --release --example sensitivity_ordering_bench
```

The benchmark builds a creature carrying exactly the failure mode above: 60
loud four-neuron chains whose last edge into the output carries weight zero,
beside 600 quiet neurons wired straight into an output with a heavy weight and
600 ordinary contributors. Every visited neuron goes through the real
core prune and its cleanup fixed point, and the candidate is judged by a
compiled forward pass over 64 fixed probes — **not** by the ranking key. A cut
is *confirmed* when the outputs are unchanged within `1e-6`.

| `--ordering` | Time to first confirmed cut | Confirmed cuts/hour | Growth units/hour | Calls per confirmed cut |
|---|---|---|---|---|
| `random` | 59.9 ms | 193,217 | 869,478 | 7.1 |
| `low-variance` | none in 150 visits | 0 | 0 | none |
| `low-mean-abs` | none in 150 visits | 0 | 0 | none |
| `low-outgoing-contribution` | 2.6 ms | 548,245 | 2,467,101 | 2.5 |
| `low-fan-out` | 59.1 ms | 193,526 | 870,869 | 7.1 |
| `high-growth-saving` | 59.7 ms | 192,526 | 866,369 | 7.1 |
| `low-output-sensitivity` | 2.6 ms | 1,319,931 | 5,939,688 | 1.0 |
| `low-estimated-effect` | 2.6 ms | 1,312,038 | 5,904,173 | 1.0 |

The per-hour figures are the rate of this harness, whose judge is a forward pass
rather than a full corpus; the number that carries across to a real run is
**calls per confirmed cut**, which is the scorer time an ordering spends per cut
it earns. The activation-only rankings screen the quiet neurons that matter and
confirm nothing at all in 150 visits. Building the order costs 1.2 ms against
`high-growth-saving`'s 8.0 ms on the same creature, so the ranking pays for
itself several times over before the first candidate is scored. Visits the razor
could propose nothing for are counted and printed as `blocked` — a ranking that
spends its budget on refusals must not read as one that spends nothing.

The fixture is a **designed best case** for this failure mode: its dead wood is
also its loudest structure, and there is more of it than the 150-visit budget,
so `1.0` calls per confirmed cut is what the ordering achieves when the creature
really does carry attenuated structure — not a figure to expect from an
arbitrary creature.

This is a **prioritisation heuristic only**. It is first-order and knows nothing
of squash saturation or behaviour, so every candidate it ranks first still faces
`creature.validate()`, the sampled screen and full authoritative scoring. The
proxy judge above is not the scorer, so these two orderings are **not** the
default: `random` stays the control until scorer-verified benchmark economics
from real runs beat it, measured with the `report` recipe below:

```bash
for o in random low-outgoing-contribution low-output-sensitivity low-estimated-effect; do
  neat_ai_ockham creature.json training/ --seed 42 --ordering "$o" \
    --output-dir "runs/$o"
  neat_ai_ockham report "runs/$o/experiments.jsonl"
done
```

`firstWinMs`, `cutsPerHour`, `growthUnitsSavedPerHour` and `fullCalls` against
`acceptedCuts` are the four measures to compare — the same four the benchmark
above reports against its proxy judge.

## Composite and learned priority

Each ordering above reads one signal. `composite` reads them together and ranks
by the economics the sweep is actually paid in:

```text
expected_pruning_value = P(the full scorer confirms the cut)
                       × ln(1 + expected growth-unit saving)
                       ÷ expected evaluation cost
```

- **`P`** is a transparent logistic of the signals in `features.rs` — quietness
  (`mean_abs`, variance), downstream sensitivity, fan-out, `IDENTITY` squash,
  topology depth, and what earlier corpus epochs learnt about the uuid.
- **the saving** is the cascade dry-run's growth units, entered as
  `ln(1 + units)`: a cut twice the size is not twice as likely to compound into
  cumulative improvement, so the cascade breaks ties between candidates of
  similar odds rather than overruling them.
- **the cost** is one sampled screen plus a full score at the fleet's promotion
  rate. It is charged at a *rate*, not per candidate: the ranking cannot predict
  which candidates the screen promotes — sampled false positives are exactly the
  ones no signal saw coming — and charging `P × full-score cost` instead makes a
  hopeless candidate look cheap, promoting precisely the cuts the scorer will not
  confirm. The benchmark below measured that form as worse on both economics.

`learned` is the same expression with `P` from a fitted model. The model is a
logistic regression over the same fifteen named features — fifteen coefficients
and a bias in a JSON file, readable by a human — fitted offline from Ockham's own
outcomes:

```mermaid
flowchart LR
    R["run --candidate-log"] --> L[("candidates.jsonl")]
    L --> T["train-ordering"] --> M[("model.json")]
    M --> N["next run --ordering learned"]
    N --> K[ranking key only]
    K --> S[sampled screen] --> F[full scorer] --> A[accept]
    N --> L
```

**The model only ranks.** It chooses what is tested sooner and nothing else:
every candidate it promotes still passes `creature.validate()`, the sampled
screen and full-corpus scoring, and only that scorer accepts a cut. No model,
weight or historical record can remove a neuron.

### Telemetry

`--candidate-log <path>` appends one self-describing JSON line per candidate the
run spent scorer time on — the feature vector the ranking saw, beside what the
scorer made of it:

```json
{"version":1,"unixSecs":1770000000,"host":"GRQ-23","corpusIdentity":"9f3c…",
 "creatureChecksum":"a3d4…","ordering":"composite","seed":42,"uuid":"h_a",
 "kind":"ablation","features":{"measured":1.0,"logMeanAbs":0.916,"…":0.0},
 "sampleDelta":0.31,"fullDelta":0.002,"outcome":"accepted",
 "growthUnitsRemoved":1.1,"scorerMs":804}
```

Written **after** a verdict and never read during one. A candidate the screen
threw out is logged too, with its sampled Δ and no full Δ: it is the only
evidence the ranker gets about what does *not* work. `kind` is always the
sweep's — `identity`, `ablation`, `constant` or `merge`. A `merge` row also
carries `mergedWith`, the survivor that absorbed the neuron.

A **synapse** candidate writes no row at all. Every feature in the vector is a
hidden neuron's — fan-in, outgoing weight, depth, cascade estimate — and an edge
cut names no neuron of its own, so there is nothing to key a row on and a row
keyed on either endpoint would teach the ranker about a cut nobody made. That is
not a silent drop (#138): the log reports a per-kind tally of what each run
judged, so a `synapse` line names its proposals and its accepts beside the kinds
that did reach the training set —

```text
candidate log: ablation 6 proposed, 0 accepted, 6 logged · synapse 3 proposed, 1 accepted, 0 logged
```

— and the unlogged total is warned about rather than left to be inferred from a
row count.

Three exclusions, each for the same reason — a row must carry only what the
scorer actually said about that neuron:

- **replayed candidates are not logged.** A replay candidate is a uuid the
  learnings cache already called a winner, so its outcomes come from a
  population the ranking did not choose;
- **only individually scored uuids carry a `fullDelta`.** A uuid measured solely
  inside a bundle had no contribution of its own measured;
- **`growthUnitsRemoved` is non-zero only for an accepted individual.** A
  bundle's saving is shared structure no member removed alone, so it is
  attributed to none of them rather than counted once per member.

### Training

```bash
neat_ai_ockham train-ordering runs/*/candidates.jsonl --out model.json
neat_ai_ockham creature.json training/ --ordering learned --ordering-model model.json
```

`train-ordering` is offline, deterministic and reproducible: full-batch gradient
descent from a zero start, no RNG, and a holdout of every fifth row by position
— the same rows and hyper-parameters give the same model on every host. It
prints the fit's held-out ranking quality (`auc`, `accuracy`, `logLoss`), the
corpus identities the rows came from, and every coefficient by name. `--epochs`,
`--learning-rate`, `--l2`, `--holdout-every` and `--min-improvement` tune the
fit; `--holdout-every 0` evaluates on the training rows and says so rather than
presenting an optimistic number as a held-out one.

The model records the feature schema it was fitted on, and a model whose schema
differs from the running binary's is **refused at load** rather than read against
the wrong columns. `--ordering learned` without a model that loads stops the run
— a run that asked to be ranked by a model must not quietly rank by something
else.

Historical evidence is a **prior, not current truth**: verdicts from older corpus
epochs — and only older epochs — enter `P` as saturating `ln(1 + wins)` and
`ln(1 + failures)` terms that move a candidate earlier or later and can never
rule one in or out.

Every strategy keeps `--ordering-random-quota`, and a `learned` run reserves
`0.1` of its visits for the random control by default. A hand-written ranking is
a fixed function of the creature, so a neuron it buries is buried for a reason a
human can read; a fitted model learns from the outcomes of the candidates it
chose, so a uuid it ranks last is never tried, never logged and never gets to
change its own mind. Reserved exploration is what stops that loop closing — and
every strategy still visits every eligible neuron eventually.

### Controlled proxy/history comparison

The opt-in research mode for randomly selected, individually full-scored audit
pools, isolated source/calibration/validation groups and paired ranking
comparisons was retired after two synthetic pilots, both
`no-demonstrated-benefit`. The retirement was a maintenance decision, not
evidence that the method fails on representative data, and no representative
data has been available. The mode is replayable from the pinned commit
`39d44a43e92ed9bcb9ffa7d6d5124240292e3274`. See [the versioned research
protocol](docs/experiments/ranking-v1.md) for the calibration pilot, freeze,
reproducible commands, cost accounting and availability finding, and [the
retirement record](docs/experiments/ranking-retirement-v1.json) for what was
removed and how to replay it. The simulated benchmark below remains separate
from representative evidence.

### Benchmark

```bash
cargo run --release --example priority_ordering_bench
```

The benchmark simulates one budget per strategy against a declared ground truth,
the same screen and full-score costs, and the same creature — 2,250 hidden
neurons as 1,500 lone neurons and 150 five-neuron chains, with the loud neurons
carrying the heavy outgoing weights they earned. A quiet neuron is confirmable,
except that one in ten is not and one loud neuron in twenty is anyway: a ground
truth that *is* one of the ranking signals would score that signal against
itself. Growth units are what the real core prune and its cleanup fixed point
remove, not the ranking key. The budget is deliberately smaller than the sweep,
because an ordering only matters when the budget cannot reach everything:

| `--ordering` | Time to first cut | Confirmed cuts/hour | Growth units/hour | Missed winners |
|---|---:|---:|---:|---:|
| `random` | 0.9s | 3012 | 8044 | 59.6% |
| `low-variance` | 0.8s | 4212 | 11461 | 37.6% |
| `low-mean-abs` | 0.8s | 4212 | 11461 | 37.6% |
| `narrow-range` | 0.8s | 4212 | 11461 | 37.6% |
| `low-outgoing-contribution` | 0.8s | 4224 | 12612 | 37.4% |
| `low-fan-out` | 0.8s | 2928 | 12578 | 61.1% |
| `high-growth-saving` | 0.9s | 3000 | 3900 | 59.8% |
| `identity-first` | 0.9s | 3012 | 8044 | 59.6% |
| `cascade-saving` | 0.8s | 2928 | 12578 | 61.1% |
| `cascade-risk-ratio` | 0.8s | 4224 | 12612 | 37.4% |
| `composite` | 0.8s | 4128 | 12642 | 39.1% |
| `learned` | 0.8s | 4236 | 12628 | 37.1% |

Both new strategies beat the random control on every measure. `learned` — fitted
from 400 rows of a previous run's outcomes, held-out AUC 0.895 on 200 rows the
fit never saw — finds the most
confirmed cuts per hour and misses the fewest winners of any strategy;
`composite` removes the most growth units per hour, marginally ahead of
`cascade-risk-ratio`, while trailing it slightly on cuts. Order-building is a
once-per-sweep 29ms at this size, the same order as `cascade-risk-ratio`'s.

That is **not** a promotion. The simulated scorer's ground truth is quietness
plus noise, and quietness is a signal both new strategies read, so the harness
can show a ranking's discovery rate and cannot show whether a real scorer agrees.
`random` stays the default until real runs on a mature creature say otherwise:

```bash
for o in random cascade-risk-ratio composite; do
  neat_ai_ockham creature.json training/ --seed 42 --ordering "$o" \
    --candidate-log "runs/$o/candidates.jsonl" --output-dir "runs/$o"
  neat_ai_ockham report "runs/$o/experiments.jsonl"
done
```

`cutsPerHour`, `growthUnitsSavedPerHour` and `firstWinMs` are what to compare.

## Structural neighbourhood group cuts

Some dead wood is a branch, not a twig 🪒.

A hidden neuron is tested one at a time, and that is the right default — but a
chain, a leaf branch or a small low-importance subgraph can be collectively
redundant while **each** neuron in it is a poor approximation on its own.
`--group-cuts` proposes those neighbourhoods as single candidates (#108).

Three shapes are generated, from topology and the ranking signals Ockham
already builds — never from a brute-force search over neuron subsets:

- **chain** — `a → b → c`, where each link is the only way out of `a` and the
  only way into `b`, so nothing else reads the intermediate values;
- **branch** — a single-output tributary: a neuron with one outgoing synapse,
  grown upstream through predecessors that feed nothing but the group;
- **cluster** — a small connected subgraph grown from one neuron through hidden
  neighbours **no louder than the neuron it started from**. This is the shape
  that may leave through several edges, and therefore the one no single cut can
  stand in for.

```mermaid
flowchart LR
    C[incumbent] --> T[index topology once]
    T --> CH["chains: a → b → c"]
    T --> BR["branches: one-edge exit,<br/>grown upstream"]
    T --> CL["clusters: quiet neighbours,<br/>possibly several exits"]
    CH --> R{"rank: loudest<br/>mean_abs x importance<br/>÷ cascade saving"}
    BR --> R
    CL --> R
    R --> G["core prune_neuron per member,<br/>each on the last one's result"]
    G --> V["creature.validate()"]
    V --> S[sampled screen]
    S --> F[full-corpus scorer]
    F --> A["accept: journal cascade kind=group,<br/>file the membership"]
```

Groups are deliberately **bounded** (`--group-max-size`, 2–8 neurons) and
**capped** (`--group-proposals` per batch), because the number of connected
subgraphs grows combinatorially and a razor that spends its budget enumerating
them prunes nothing. Generation is deterministic: the walks follow the
creature's own listing order, and proposals are ranked by
`max(mean_abs × downstream importance) ÷ estimated growth units saved` with ties
broken on the member UUIDs. A proposal whose cascade removes exactly what a
larger proposal removes is dropped in favour of the larger one — otherwise every
two-neuron prefix of a chain outranks the chain, because it strands the same
tail with a quieter numerator. A membership already screened this run is passed
over and the search reaches further down the ranked list; an accept clears that
memory, because the incumbent those verdicts were measured against is gone.

Nothing about a group bypasses anything. It is built by the same mean
substitution applied member by member on one clone, followed by the same exact
cleanup; it must pass `creature.validate()`, the sampled screen and full-corpus
scoring; and only that scorer accepts it. What a group does **not** do is claim
screening coverage for its members, or a training row, or a place in the bundle
pool: a neighbourhood verdict is about the neighbourhood, and reading it as a
verdict on one of its neurons is the mistake this whole design avoids.

An accepted group files its **whole membership** on every member's learnings
record, so a later run rebuilds the plan it was:

```json
{"version":1,"uuid":"h_a","kind":"group","outcome":"accepted",
 "group":["h_a","h_b"],"host":"ockham-1","unixSecs":1764930000}
```

Replay uses it. Each member's own latest verdict may say the cut loses alone —
that is exactly why the group was proposed — so a group is replayed with the
group transform rather than as members applied one at a time. Applying a chain
member by member strands the rest of the chain in the cleanup cascade, the next
member is "already gone", and the plan would be dropped. A rejected group is
filed too, keyed on the membership, so a plan that has stopped paying stops
being replayed exactly as a single cut does. Group records are never read as
per-neuron evidence: they cannot replay a member alone, and they cannot suppress
one as a known failure. The membership is an additive optional field, so a
mixed-version fleet sharing one cache reads the record either way, and a group
is only replayed while **every** member is still on the creature.

### What a group is worth

```bash
cargo run --release --example neighbourhood_bench
```

On a synthetic creature of 1,161 neurons and 2,140 synapses — 500 lone neurons,
60 chains of four, 60 single-output tributaries and 60 two-exit webs — 300
bounded proposals are ranked in ~7 ms, and each is scored by what the **real**
transform removes, against the best single cut available in the same
neighbourhood:

| Shape | Proposals | Group units | Best single units | Group ÷ single |
|---|---:|---:|---:|---:|
| chain | 60 | 270.0 | 270.0 | 1.00x |
| branch | 120 | 360.0 | 360.0 | 1.00x |
| cluster | 120 | 444.0 | 228.0 | **1.95x** |
| all shapes | 300 | 1074.0 | 858.0 | 1.25x |

Those `1.00x` rows are the finding, not a disappointment. A chain and a
tributary each leave the creature through **one** edge, so cutting that exit
alone already strands the rest — and the arithmetic agrees exactly: the group
folds each member's own mean, but only the exit's mean ever reaches a surviving
neuron, which is precisely what the single cut folds. For those shapes a group
cut *is* the exit cut, written with more names.

A cluster can leave through several edges, and there no single cut stands in for
it: cutting either member leaves the other alive, because each survivor keeps
its own input. That is where the 1.95x comes from, and it is why the default
batch on this creature is filled with clusters.

Fidelity is a separate question from structure. On an off-centre three-neuron
chain over 401 inputs, the group cut is arithmetically identical to cutting the
chain's last neuron, and cutting the head is closer still:

| Transform | Mean abs Δoutput | Hidden removed |
|---|---:|---:|
| group cut | 0.429 | 3 |
| single cut of the head (`f0`) | 0.344 | 3 |
| single cut of the middle (`f1`) | 0.362 | 3 |
| single cut of the tail (`f2`) | 0.429 | 3 |

So the proposal may be clever; the scorer is still the judge. A run reports what
it actually bought:

```json
{"groupAccepts":3,"groupCutsAccepted":8,"groupHiddenRemoved":11,
 "groupSynapsesRemoved":19,"groupGrowthUnitsRemoved":12.9,
 "groupHiddenPerAccept":3.7,"groupSynapsesPerAccept":6.3,
 "groupGrowthUnitsPerAccept":4.3,"groupAcceptsPerHour":4.0,
 "groupGrowthUnitsRemovedPerHour":17.2}
```

`report` reads those off the `cascade` journal records an accept writes — the
same series that audits the cascade estimate — so `kind: "group"` accepts are
counted beside `individual`, `bundle` and `synapse` ones rather than in a series
of their own. A control run without `--group-cuts` reports `groupAccepts: 0` and
every derived figure as `null` rather than as a rate it never measured, which is
what makes the comparison a comparison.

Edge cuts are read off that same series (#138):

```json
{"synapseAccepts":4,"synapseCutsAccepted":4,"synapseSynapsesRemoved":6,
 "synapseHiddenRemoved":1,"synapseGrowthUnitsRemoved":0.7}
```

`synapseHiddenRemoved` is `0` for a run of purely structural edge cuts and
non-zero only where a cut stranded a neuron the cleanup then took, so the two
cases are distinguishable rather than averaged together. A run that accepted no
edge cut reports zeroes here, never a figure borrowed from another kind.

## Outputs

| Path | Purpose |
|---|---|
| `best.json` | Best authoritative local Ockham result found during the run. |
| `experiments.jsonl` | Append-only experiment journal. |
| `exact-cleanup.json` | What the exact cleanup pre-pass removed and why — written whenever the pass ran, because "already canonical" is a finding too. Absent under `--no-exact-cleanup`; see [The exact cleanup pre-pass](#the-exact-cleanup-pre-pass). |
| `coverage.txt` | Screening-coverage block for the GRQ commit description. Written only with `--learnings-dir`. |
| `coverage.json` | The same coverage figures as JSON. Written only with `--learnings-dir`. |
| `winners/` | Accepted intermediate Ockham incumbents. |
| `workspace/` | Isolated run state, baseline and statistics caches. |
| `population-candidate.json` | Written only after beating the supplied current global champion. |

`best.json` remains useful even when the moving frontier has already passed it;
it records a genuine pruning result against its own lineage. It is not presented
as population-ready unless the fresh frontier comparison also succeeds.

## Preservation audit (opt-in, report-only)

```bash
neat_ai_ockham audit-preservation <manifest.json> --out <report.json> \
  [--manifest-sha256 <SHA256>]
```

`audit-preservation` asks how much of its parent's behaviour a compressed child
keeps, scored on the same records against two controls: the parent's mean output
and the parent's outputs with the records shuffled under predeclared seeds. It
writes one JSON report and changes nothing else. It never changes acceptance,
never writes a creature, and its similarity scores never substitute for the
authoritative full scorer. The report also gives the paper's Functional
Preservation Score (`fps`), pinned to the authors' toolkit, as a diagnostic that
never enters the success rule. `--manifest-sha256` freezes the manifest, and the
report records `versions.manifestSha256` and `versions.manifestFrozen`. The
hypothesis, formulas, limits and success rule are in
[docs/preservation-audit.md](docs/preservation-audit.md).

## Stratum-guided pruning experiment (retired)

The opt-in research mode for worst-stratum, aggregate and Pareto pruning order,
`bench-strata`, was retired after one synthetic real-scorer pilot
([report](docs/research/strata-pilot-v1/report.md)) returned `inconclusive`.
Its three informed arms selected the same bundle on every seed, and no
representative corpus has been available. The retirement was a maintenance
decision, not evidence that the method fails on representative data. The mode is
replayable from the pinned commit `29781c784dc35cf6fc23ab404ee928c8fce49171`.
See [the historical protocol](docs/strata-experiment.md) for the predeclared
method, controls and success rule, and [the retirement
record](docs/experiments/strata-retirement-v1.json) for what was removed and how
to replay it. Ordinary pruning is unchanged.

## Reporting

```bash
neat_ai_ockham report path/to/experiments.jsonl
```

The report focuses on the experiment Ockham actually cares about: whether many
small verified cuts compound into useful improvement. Journals preserve per-step
and cumulative scorer deltas, accepted pruning steps, timing and structural
changes.

Useful measures include:

- the named `ordering` and its random quota, so runs are comparable;
- cumulative scorer improvement from the opening parent;
- distribution of individual accepted win sizes (`acceptedCutSizes`);
- time to the first authoritative local winner (`firstWinMs`);
- candidates screened before that first win (`candidatesBeforeFirstWin`);
- authoritative local accepts per hour (`acceptsPerHour`);
- confirmed cuts and growth units removed per hour (`cutsPerHour`,
  `growthUnitsSavedPerHour`) — the two economics an ordering is judged on;
- estimated versus actual cascade saving across accepted cuts
  (`cascadeAccepts`, `cascadeEstimatedGrowthUnits`,
  `cascadeActualGrowthUnits`, `cascadeEstimateRatio`);
- sample and full scorer calls consumed (`screenCalls`, `fullCalls`);
- progressive screening economics (`screenStageCalls`, `screenStageRecords`,
  `screenStageRejected`) — all `0` on a fixed-rate control run, which journals
  no stage records; see [Progressive screening](#progressive-screening);
- screen-coverage records filed (`screened`);
- sweeps rebuilt after reaching 100% of the hidden neurons (`sweepRestarts`);
- screening coverage of the incumbent — every figure of the commit-description
  block (`hidden`, `tagged`, `checkable`, `checked`, `synapses`,
  `synapsesChecked`, `unchecked`, `cut`, `coveragePercent`);
- growth-cost reduction (`growthUnitsSaved`);
- structure the exact pre-pass removed before the first statistical screen
  (`exactCleanupHiddenRemoved`, `exactCleanupSynapsesRemoved`,
  `exactCleanupGrowthUnitsSaved`, `exactCleanupMs`) — all `0` under
  `--no-exact-cleanup`, and at the cost of, when the creature has an `IF` it can check, one corpus stream (a forward pass per record, stopping early once no `IF` can still be decided) plus one full score more than a run without the pass (the original and the compacted creature are each scored once), the score only when the pass changed something;
- neurons and synapses removed;
- sampled-screen false positives;
- individual versus bundled winners;
- population headroom when a global-champion comparison was performed.

To compare an ordering against the control, run both on the same creature,
scorer configuration, seed and wall-clock budget, then report each journal:

```bash
neat_ai_ockham creature.json training/ --seed 42 --ordering random \
  --output-dir runs/control
neat_ai_ockham creature.json training/ --seed 42 --ordering low-variance \
  --output-dir runs/low-variance
neat_ai_ockham report runs/control/experiments.jsonl
neat_ai_ockham report runs/low-variance/experiments.jsonl
```

The same recipe benchmarks the cascade orderings against the edge-count ranking
they replace. `cutsPerHour` and `growthUnitsSavedPerHour` are what to compare:

```bash
for o in random high-growth-saving cascade-saving cascade-risk-ratio; do
  neat_ai_ockham creature.json training/ --seed 42 --ordering "$o" \
    --output-dir "runs/$o"
  neat_ai_ockham report "runs/$o/experiments.jsonl"
done
```

## Safety invariants

1. The supplied creature is never modified in place.
2. Version 1 accepts forward-only creatures only.
3. Every candidate starts from a known authoritative incumbent clone.
4. Every completed structural candidate must pass `creature.validate()`.
5. Unknown activation/synapse/aggregate semantics are skipped, never guessed.
6. Mean-activation substitution is explicitly approximate.
7. Sample scoring can screen candidates but cannot accept them.
8. Only full-corpus NEAT-AI-scorer results may replace the Ockham incumbent.
9. Scorer failure means no winner; Ockham fails closed.
10. Activation statistics are recomputed after an accepted topology change.
11. Bundle deltas are never assumed additive.
12. A local Ockham win and a current-global-frontier win are reported separately.
13. `best.json` may never be worse than the opening authoritative baseline.
14. A local Ockham winner is not automatically population-ready.

## Related repositories

- [NEAT-AI](https://github.com/stSoftwareAU/NEAT-AI) — evolutionary neural-network library and trainer.
- [NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core) — canonical Rust creature/network implementation, and the canonical pruning rewrite engine: see [docs/pruning-ownership.md](docs/pruning-ownership.md) for the boundary between what core rewrites and what Ockham chooses.
- [NEAT-AI-scorer](https://github.com/stSoftwareAU/NEAT-AI-scorer) — authoritative scorer used by Ockham.
- [NEAT-AI-Forests](https://github.com/stSoftwareAU/NEAT-AI-Forests) — experimental search for useful structure to add.
- [NEAT-AI-Lamarck](https://github.com/stSoftwareAU/NEAT-AI-Lamarck) — experimental acquired-information optimisation.

## Development

The project is pure Rust. `neat-core` arrives as a released git tag pinned in
`ockham/Cargo.toml`, so the workspace builds with nothing checked out beside it;
`NEAT-AI-scorer` is still expected as a sibling clone by the integration tests
that use the real scorer.

```bash
./quality.sh < /dev/null
```

Fleet hosts do not run `cargo build` on every run. Run
[`scripts/runlib.sh`](./scripts/runlib.sh) from the repository root: it installs
the CLI to `~/.cargo/bin/neat_ai_ockham` (`$CARGO_HOME/bin` when that is set)
with the crate version stamped beside it in `.neat_ai_ockham.version`, prints
that path on stdout, and removes `target/` after a successful install. A second
run on the same crate version prints `[neat_ai_ockham] already installed v<x>`
and runs no cargo command at all.

### Canonical runlib.sh

`scripts/runlib.sh` is **owned by
[NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core)** — its one home is
`scripts/runlib.sh` on that repository's `Develop` branch (NEAT-AI-core#680).
The copy here is byte-identical and is never edited in this repository: change
it in core, and the `version-increment` job refreshes the copy on the next PR,
riding the same commit as the version bump. That job fails when core's file
cannot be fetched (Issue #209).

A refreshed copy is linted and contract-tested **in the step straight after the
one that fetches it**, before anything else runs or commits it. This run's
`shell-checks` job sees the original SHA; the App push starts another run on the
updated head. Gating new bytes where they arrive also rejects a broken refresh
before committing it.

That step runs core's file before anyone here has reviewed it, so
`version-increment` can only read the repository. It hands its change over as a
patch, and the separate `version-commit` job, which holds the push token and
runs none of the scripts, commits it through
core's shared [`bot-push`](https://github.com/stSoftwareAU/NEAT-AI-core/tree/Develop/.github/actions/bot-push) action,
which fails the job when GitHub refuses the push.

### Routine writer credentials

The weekly `cargo-upgrade.yml` run (Monday at 06:00 UTC, with optional manual
dispatch) prepares dependency changes with a read-only native token and applies
the existing 24-hour dependency quarantine. A separate publication job accepts
only `Cargo.toml`, `ockham/Cargo.toml` and `Cargo.lock`, then mints a short-lived
App token to open the `chore/cargo-upgrade` PR against `Develop`.

The `version-commit` job likewise uses a read-only native token and the canonical
`bot-push` action for its restricted patch. It disables native-token fallback
and supplies no PAT. App-created PRs and pushes can trigger the normal
`pull_request` checks on the new head; `ci-required` retains both version jobs
in its dependency chain. Preparation jobs run no code with the App configuration.

Administrative bootstrap installs the existing push App for this repository
with **Contents: read/write** and **Pull requests: read/write**, and makes
`ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY` available as
repository Actions secrets (or organisation secrets restricted to this
repository). The version writer requests contents write only; the dependency
publisher additionally requests PR write. Neither needs administration access.
Dependabot-triggered runs need the same names in **Dependabot secrets**:
[GitHub uses that secret store for those runs](https://docs.github.com/en/code-security/reference/supply-chain-security/troubleshoot-dependabot/dependabot-on-actions#accessing-secrets).
Without either value the pinned
`bot-push` action fails the version writer itself, except on a Dependabot run,
where it warns and succeeds without pushing; the next step reads its `pushed`
output and fails that run. The dependency publisher's issuer also fails on
missing configuration.
No credential value or live provisioning is part of the code validation.

Both publication jobs have a 10-minute limit. The canonical issuer mints a fresh,
repository-scoped token immediately before publication on each job invocation,
so it never carries an hour-long installation token through dependency builds
or reuses an expired token on a later run. It retries server and network
issuance faults up to three times. Permanent errors or exhausted retries fail
the job without an ambient login; the issuer schedules token revocation at job
completion. Administrative installation and key provisioning remain separate
from routine renewal. No manual gate or dispatch is required for normal work.

`scripts/check-writer-workflows.py` parses both writer workflows and validates
the trigger, permission, patch and credential contracts. CI's `shell-checks`
job and `quality.sh` run `scripts/test-writer-credentials.sh`: accepted/rejected
YAML fixtures, real hand-over and push-check steps, and the pinned
issuer's shipped bundle with synthetic HTTP responses and an unregistered key
generated in memory. `scripts/prepare-writer-test-provider.sh` downloads public
pinned action code as a separate preparation command; the test runner uses no
live credential or network. To run locally, install the YAML parser and use
Node 24:

```bash
python3 -m pip install -r .github/requirements/workflow-requirements.txt
bundle="$(mktemp)"
trap 'rm -f "$bundle"' EXIT
./scripts/prepare-writer-test-provider.sh >"$bundle"
./scripts/test-writer-credentials.sh "$bundle" < /dev/null
```

### Canonical script refresh boundaries

Two carve-outs, both inherited from the job itself: `version-increment` is
skipped on **fork** PRs (nothing here can push to a fork's branch), so a fork's copy is
refreshed when a maintainer's follow-up branch runs the job; and a PR opened
while core's `Develop` is mid-change refreshes to whatever core has at that
moment, by design — `Develop` is the copy contract's source of truth.

```mermaid
flowchart LR
    A["PR opened / synchronised"] --> B["version-increment job"]
    B --> C["Fetch scripts/runlib.sh and<br/>scripts/family-pins.sh<br/>from NEAT-AI-core Develop"]
    C -->|fetch fails| D["Job fails —<br/>ci-required blocks the merge"]
    C -->|identical| F["Leave it alone"]
    C -->|differs| E["Overwrite the local copy"]
    E --> L["shellcheck + contract checks<br/>on the new bytes"]
    L -->|fails| D
    L -->|passes| M
    F --> M["Run family-pins.sh:<br/>move the neat-core pin<br/>to core's latest release"]
    M -->|pin cannot be resolved| D
    M --> G["Bump ockham/Cargo.toml"]
    G --> H["version-commit job:<br/>one commit, one push:<br/>bump + moved pin + refreshed scripts"]
```

### Canonical family-pins.sh

`scripts/family-pins.sh` is **owned by
[NEAT-AI-core](https://github.com/stSoftwareAU/NEAT-AI-core)** — its one home is
`scripts/family-pins.sh` on that repository's `Develop` branch
(NEAT-AI-core#681), and it is copied and refreshed here by exactly the same
fetch-and-overwrite the `runlib.sh` copy gets, in the same job and the same
commit.

It is what moves this repository's `neat-core` pin. `ockham/Cargo.toml` declares

```toml
neat-core = { git = "https://github.com/stSoftwareAU/NEAT-AI-core", tag = "v<semver>" }
```

and the `version-increment` job runs `scripts/family-pins.sh` before
`scripts/auto-version.sh`, so a pin behind core's latest release is rewritten,
`Cargo.lock` follows through `cargo update` (with any new crates.io version held
at the newest one at least 24 hours old), and the moved tag lands in the one
commit together with whatever bump that commit carries. (On a branch
CI has already bumped once, `auto-version.sh` leaves the version alone — it is
still ahead of the base branch, which is all the unattended machines need.) The
pin therefore moves **only** through this repository's own PR.

Nothing else is allowed to move it: edit the pin by hand and the next PR simply
moves it on to the latest release again. A pin that cannot be resolved fails the
job and `ci-required` blocks the merge.

A moved pin is **built and tested inside the move step**, before it is
committed. This run's `quality` job sees the original SHA; the App push starts
checks on the updated head. Testing the new core where it arrives rejects a
breaking release before committing it, just as refreshed scripts are linted in
their own step.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the local and CI quality gates.
Ockham commit messages use the **🪒** prefix.

## Version-1 constraints

- **Pure Rust.**
- **Forward-only creatures only.** Recurrent/self-connected networks are out of
  scope initially.
- **The supplied creature is immutable.** Every candidate starts from a clone of
  a scorer-verified incumbent.
- **The full scorer is king.** Highest full-corpus score wins locally.
- **45-minute default run budget.** The global champion is perishable while
  normal evolution and Forests continue elsewhere.

## Additivity experiment (opt-in)

`bench-additivity` is an opt-in offline experiment for issue #260. It asks
whether cached single-cut output deltas can rank pruning bundles more
economically than Ockham's current selection. It is disabled in ordinary runs,
changes no default, and never accepts or publishes a creature: predictions only
order candidates, and the full-corpus scorer stays the only acceptance
authority.

```sh
neat_ai_ockham bench-additivity <manifest.json> --out <report.json>
```

The manifest predeclares the parents, corpora, scorer, budgets, seeds and
decision rule. Runs over fewer than 20 parents are fixture-only and are not
evidence. See [`docs/additivity-experiment.md`](docs/additivity-experiment.md)
for the manifest, the four arms, the cache, the resource bounds and the report
fields.

## Repository layout

```text
NEAT-AI-Ockham/
├── Cargo.toml                 # workspace
├── ockham/
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs            # CLI
│       ├── lib.rs
│       ├── config.rs          # flags and defaults
│       ├── scorer.rs          # external rust_scorer judge
│       ├── incumbent.rs       # immutable forward-only load + checksum
│       ├── baseline.rs        # full-corpus scorer baseline
│       ├── stats.rs           # activation statistics + synapse-source values
│       ├── ablation.rs        # growth units, structure snapshots + exact cleanup
│       ├── prune.rs           # NEAT-AI-core prune requests + their reports
│       ├── collapse.rs        # exact IDENTITY neuron collapse
│       ├── canonical.rs       # adapter over core compact_creature (exact cleanup pre-pass)
│       ├── corpus_if.rs       # corpus-decided IF signs → core flatten (Issue #302)
│       ├── substitute.rs      # mean-valued constant substitution
│       ├── signature.rs       # behavioural signatures + correlated-pair discovery
│       ├── merge.rs           # correlated-neuron merging
│       ├── blocked.rs         # blocked-reason codes + per-epoch breakdown
│       ├── scan.rs            # exact full-corpus feasibility scan (Issue #321)
│       ├── sweep.rs           # seeded neuron + synapse visit sweep + 5% screen
│       ├── screening.rs       # progressive adaptive screening ladder
│       ├── promote.rs         # full-score winners + bundles
│       ├── select.rs          # capped ranking by partial selection (Issue #335)
│       ├── journal.rs         # experiments.jsonl
│       ├── reentry.rs         # population re-entry vs global champion
│       ├── report.rs          # experiments.jsonl summary
│       ├── tags.rs            # GRQ-sampler creature/neuron tag sidecar
│       ├── learnings.rs       # fleet prune-verdict cache + screen coverage
│       ├── coverage.rs       # checked/total/percent + coverage.txt / coverage.json
│       ├── lifetime.rs       # cross-epoch lifetime coverage, staleness and visit-origin report shapes (Issue #317)
│       ├── ordering.rs        # named candidate ordering strategies
│       ├── output_guard.rs    # shared --out overwrite guard and atomic report writer
│       ├── preservation.rs    # report-only preservation audit (Issue #264)
│       ├── cascade.rs         # topology-only cascade dry-run for ordering
│       ├── sensitivity.rs     # backward output-sensitivity estimate for ordering
│       ├── features.rs        # per-candidate feature vectors for ranking
│       ├── priority.rs        # composite expected-pruning-value ranking
│       ├── model.rs           # learned logistic ranker (ranking only)
│       ├── neighbourhood.rs   # bounded chain/branch group-cut proposals
│       ├── telemetry.rs       # candidate feature/outcome training rows
│       ├── throughput.rs      # screening funnel, per-hour rates, rescan ETAs
│       ├── fixtures.rs
│       ├── run.rs
│       ├── clock.rs           # injected run-budget time source (real or manual)
│       └── additivity/       # opt-in cached-output bundle-ranking experiment (#260)
├── docs/
│   ├── grq-integration.md   # audit: how GRQ invokes Ockham and reads it back
│   ├── blocked-reasons.md   # blocked codes, and the path built for the largest
│   ├── pruning-ownership.md # design reference: rewrites belong in NEAT-AI-core
│   ├── population-entry.md  # how cuts actually enter the live population
│   ├── incident-response.md # emergency dependency fast lane (SECURITY.md)
│   ├── additivity-experiment.md # opt-in offline experiment (#260): manifest, arms, report
│   ├── preservation-audit.md # report-only preservation audit: method and limits
│   ├── experiments/         # protocols, manifests and public smoke evidence
│   └── strata-experiment.md # retired bench's historical protocol (worst-stratum vs aggregate vs Pareto)
├── scripts/
│   ├── runlib.sh          # canonical build → install → clean (owned by core)
│   ├── family-pins.sh     # canonical neat-core pin mover (owned by core)
│   ├── auto-version.sh    # crate-version bump the version-increment job runs
│   ├── spell-check.sh     # codespell preflight
│   ├── test-runlib.sh             # runlib.sh contract
│   ├── test-runlib-refresh.sh     # the CI step that refreshes runlib.sh
│   ├── test-family-pins.sh        # family-pins.sh contract
│   └── test-family-pins-refresh.sh  # the CI steps that refresh and run it
├── quality.sh
└── rust-toolchain.toml
```

[docs/grq-integration.md](docs/grq-integration.md) is the checked-in audit of
the integration itself: the invocation path, every flag GRQ passes, how the
shared learnings cache is mounted, the check-in gates, where the commit subject
and description come from, and the table of Ockham surfaces GRQ reads — which is
what makes them load-bearing.

## Implementation roadmap

Shipped through the iterative loop, re-entry comparison, report command, GRQ
check-in tags, learnings replay, and named candidate orderings
(#1–#11, #23, #25–#27). Tagged neurons were exempt from screening under #26;
issue #63 reversed that, so neuron tags no longer keep a hidden neuron out
of the prune pool.

Correlated-neuron merging landed under #109: behavioural signatures, LSH
bucketing and the survivor-compensated cut, off by default behind
`--merge-correlation`.

Two experiments are now the work. First, ordering: run each named strategy
against the seeded random control on a mature creature and let the report decide
whether any of them earns the default. Second, merging: run a mature creature
with and without `--merge-correlation` and let the confirmed-removals-per-hour
figures decide whether the extra screen slots it spends are earning their keep.

## What success looks like

The useful metric is not simply how many neurons Ockham deletes. It is:

> **whether those structural cuts are adopted into the general population
> evolving independently on other machines.**

A local `best.json` that never checks in is a private notebook. A prune that
lands in `samples/*.json` (and then in non-Ockham offspring) is the proof. Small
cost-of-growth wins have to be published quickly or Forests supersedes them.

If nothing can be removed profitably, that is also useful evidence about how
efficiently evolution is already using its structure.

### Automatic Rust build cleanup

`scripts/runlib.sh` and `scripts/cargo-build-cleanup.sh` are canonical
[NEAT-AI-core helpers](https://github.com/stSoftwareAU/NEAT-AI-core/tree/Develop/scripts),
refreshed together without downstream edits. Target resolution requires `jq`;
active builds are protected with `flock` or Perl. Install and local quality runs
use private, locked build output and reclaim it after success, failure or a
handled interruption. A later run reclaims up to 32 abandoned owned runs;
active descendants retain their lock. Installed binaries, explicit Cargo targets,
configured shared targets, unmarked existing targets, training data and checkpoints
are preserved. Cleanup reports reclaimed bytes or why output was retained.
Direct manual `cargo` commands remain caller-owned; use the helper wrapper for
the same lifecycle: `bash scripts/cargo-build-cleanup.sh "$PWD" -- cargo test`.
