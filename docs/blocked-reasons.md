# Blocked visits, by reason — and what to do about each (Issue #103)

`blocked` counts the visits the sweep has made and could propose no cut for. It
has never meant *not pruneable forever*: it means the current proposal mechanism
does not know how to test that visit safely. The one exception is `frozen`: a
frozen neuron or synapse is the creature's own mark, so its visit stays blocked
for as long as the mark does (Issue #328). Since Issue #137 a **synapse
visit** is counted here beside a hidden neuron, because synapse visits are in
the coverage population — a typed edge is visited, blocked, and therefore
checked.

Until Issue #103 it was one number, and one number cannot be attacked. Every
blocked visit now carries a **reason code**, the code rides on the screen record
in `screens/<host>.jsonl`, and every reporting surface counts by it.

## The codes

| Code | What it means | Can the razor build a candidate? |
|---|---|---|
| `aggregate-squash` | **Retired (Issue #200) — no current binary files it.** It meant "the neuron, or something a bias fold would touch, uses an aggregate squash (`IF`, `MINIMUM`, `MAXIMUM`, …) that does not sum its inputs", and on a forest-heavy creature it was the dominant category. There is no such refusal left: NEAT-AI-core **converts** an aggregate target a cut leaves holding one inward edge to `IDENTITY`/`ABSOLUTE` (#197), **folds** one left holding none into its bias (#196), and otherwise **drops** the term and labels the candidate `Approximate`, naming the target on `uncompensated`. The aggregate refusals Ockham keeps — the ablation's aggregate neuron, aggregate target and unknown squash, the exact collapse's aggregate target, the merge's aggregate target — are alternate rungs whose refusal falls through to the core prune, so each is a finding about that transform, counted under `other`. The code is still **read**, so fleet history deserialises; a **blocked** record carrying it is dropped at load, because the visit deserves to be tried again. | Yes — it is an ordinary candidate now. |
| `unsafe-topology` | **Retired (Issue #192) — no current binary files it.** It meant "the transform cannot treat the neuron as an ordinary hidden unit", and on a real creature it was almost the whole blocked population: an edge out of an implicit `input-N`, and a typed role into an `IF`, were refused outright by Ockham's own rewrite. There is no such thing. Every hidden neuron the incumbent carries and every edge it lists is a target the shared NEAT-AI-core engine builds (#182), so what stops a visit is a request naming structure the incumbent does not carry — a defect, counted under `other`. Since Issue #199 an unmeasured visit is not one either: it is pruned uncompensated rather than blocked. The code is still **read**, so fleet history deserialises; a **blocked** record carrying it is dropped at load, because it was filed by a razor that no longer exists and the visit deserves to be tried again. | Yes — it is an ordinary candidate now. |
| `missing-activation` | A statistic that is present but not a usable number — a non-finite mean, a negative variance, a proxy that does not hold up. NEAT-AI-core refuses such a request outright, and Ockham's own rewrites refuse one the same way (a merge whose fitted relation is non-finite, a constant substitution or an ablation with a non-finite mean). Since Issue #199 an **absent** statistic is no longer one of these: an unmeasured neuron, and an edge whose source resolves to no fold value, go to core carrying no statistics at all, are pruned uncompensated under `no-statistics` and are screened as ordinary scored candidates. | No — but a sweep visit should not reach it either. NEAT-AI-core clamps every activation to a finite range, so a record carrying this code names a corrupt statistic to fix rather than a category to build a path for. |
| `validation-failed` | A candidate was built and NEAT-AI-core `creature.validate()` rejected it. | No — failing closed is the point. |
| `no-output-path` | The neuron feeds nothing, so no candidate could be built around it. | Not reachable on a valid incumbent (rule 18). |
| `frozen` | The cut would break a frozen neuron or synapse the creature carries (NEAT-AI-core#964), so the structure is left in place (Issue #328). Frozen structure is never pruned, and the mark is the creature's own: this is not a missing mechanism. | No — frozen structure is never pruned, by design. |
| `other` | An explicit reason outside the codes above, including a code written by a newer binary than the one reading it. Since #109 a merge that failed its own growth-unit invariant is counted here: it is a fault to report, not a category to build a path for. Since #192 the same is true of a request naming structure the incumbent does not carry — an unknown neuron, a protected one, an edge that is not there — and of a shape one particular transform does not model (a typed edge out of an IDENTITY collapse, a merge that would run backwards) where the neuron itself is still prunable. Since #200 an aggregate target or an aggregate source one of the alternate rungs will not rewrite is reported here too, with the skip's own message in the detail: the rung refuses, the core prune takes the visit, and the message is a finding about that transform rather than a category. | Case by case. |
| `unrecorded` | The record was filed before #103 and carries no reason. | Unknown — it is counted separately rather than guessed at. |

The counts are over visit keys and **sum to the `blocked` total exactly**, so
the breakdown is a partition of the blocked population rather than a sample of
it. That invariant holds across a mix of blocked neuron and blocked synapse
visits (#137).

## What a synapse visit can report (Issue #138)

Since #138 the run walks the edge half of the pool as well as the neuron half,
so these codes are the ones an operator will actually see against a visit key
rather than a neuron UUID. Five of the codes above are in scope for a synapse
visit and no others — and two of those five are now retired, so what an edge
can still report is `missing-activation`, `validation-failed` and `frozen`:

| Code | When a synapse visit reports it |
|---|---|
| `missing-activation` | Never in normal operation. Since Issue #199 a source that resolves to no fold value — an unmeasured hidden source, an unparsable constant, an output as a source — no longer stops the visit: the request goes to core with no statistic, the edge is cut, and the target core could not compensate is named `no-statistics` on the candidate's own report. The resolver filters a non-finite mean to nothing for exactly that reason, so an edge visit reaches this code only if a statistic that got past it is unusable. |
| `unsafe-topology` | Never. Retired by Issue #192 — see the table above. A request naming an edge the incumbent does not carry is a defect, counted under `other`. |
| `aggregate-squash` | Never. Retired by Issue #200 — see the table above. An aggregate destination refuses neither an **edge** cut nor a neuron one: since Issue #182 the shared engine removes the term and the scorer judges the result; since Issue #196 it *compensates* a destination the cut leaves with **no inward edge** — a zero-edge `MINIMUM` or `MAXIMUM` evaluates to its bias, so the term folds there like any point-wise one — and since Issue #197 it converts one left holding a single inward edge to `IDENTITY` or `ABSOLUTE`. A destination that keeps more than one inward edge is named on the core report as uncompensated, not blocked. `IF` is never folded, whatever it is left with. |
| `validation-failed` | The cleanup could not repair the cut into a valid canonical form, or the creature it returned failed Ockham's own validation. Following a *supported* core prune that is a rewrite-engine defect, not a normal outcome — see [pruning-ownership.md](pruning-ownership.md). |
| `frozen` | The edge is frozen, or one of its endpoint neurons is. Core refuses the cut and the synapse stays in place. Since Issue #328 this is the creature's own mark, not a validation failure. |

Since Issue #182 an edge out of an implicit `input-N`, and a typed role into an
`IF`, are **ordinary candidates**: the shared engine names an edge by its
`(from, to, role)` triple, so an observation-incident edge is cut rather than
refused, and typed structure is rewritten rather than failed closed. Both used
to be the common `unsafe-topology` case on a real creature, which is why that
code is retired (#192); an edge into an aggregate destination was the common
`aggregate-squash` case, which is why that one is retired too (#200).
`no-output-path` is a neuron path and is never reported for an edge; `other` is
reported for an edge only as a defect — a request naming a pair the incumbent
does not carry — and never as a category; `unrecorded` belongs to records filed
before #103 and pre-dates synapse visits entirely.

Nothing weighs the edge. No weight, magnitude or contribution threshold decides
whether a synapse visit is proposed, because the full-corpus scorer is the sole
acceptance gate — a refusal here is always structural or a missing value, never
a judgement that the edge was too small to bother with.

## Retired codes, and why a retired record is not coverage (Issues #192, #200)

A code is **retired** when no current binary can file it. There are two:
`unsafe-topology` (#192) and `aggregate-squash` (#200).

### `unsafe-topology` (#192)

It was the dominant category on a live GRQ creature. A check-in on 9 September
2026 reported `blocked: 44046 checked with no cut proposed` with
`unsafe-topology 44003 (99.9%)` against a creature of 7576 hidden neurons and
48515 edges — almost every edge in the pool refused. Every one of those refusals
came from Ockham's own rewrite failing closed on an `input-N` source or a typed
role, and every one of them is a candidate the shared engine builds. Runs on the
same creature after Issue #182 landed blocked **nothing**: `funnel: neurons …
0 blocked · synapses … 0 blocked`.

That leaves a record problem. A blocked screen record is what makes a visit
*checked*, and 44003 of them were filed by a razor that no longer exists — so
the epoch read 100% checked while tens of thousands of candidates sat untried
and the `reasons:` line kept reporting a category the binary could no longer
produce.

```mermaid
flowchart LR
    R["screens/&lt;host&gt;.jsonl"] --> L{"load_screens"}
    L -- "blocked, retired code" --> D["dropped — not coverage"]
    D --> U["visit reads unchecked"]
    U --> S["sweep visits it again"]
    S --> C["shared engine builds a candidate"]
    L -- "everything else" --> K["counted as it always was"]
```

So [`LearningsStore::load_screens`] drops a **blocked** record carrying a retired
code. The file is untouched — nothing rewrites fleet history — the record simply
stops being evidence about the razor in hand, and the visit goes back in front of
the sweep. A real screen on the same visit is unaffected: it clears the blocked
state permanently, exactly as it always did.

`BlockedReason::from_code` still reads a retired code, so a journal, a
`coverage.json` or a `blockedEpochs` row from before the retirement deserialises
unchanged and still says what that epoch measured.

### `aggregate-squash` (#200)

It was the *other* half of that population, and the reason it existed was a
real one: an aggregate squash does not sum its inputs, so a mean-activation
fold into a downstream bias is not a valid compensation, and Ockham's own
rewrite refused the visit rather than guess.

Refusing the **compensation** was right; refusing the **visit** was not. Core
now answers every aggregate case:

- a target the cut leaves holding **one** inward edge is converted to
  `IDENTITY` or `ABSOLUTE`, which is what a one-term `MINIMUM` or `MAXIMUM`
  is (#197);
- a target left holding **none** evaluates to its bias, so the removed term
  folds there like a point-wise one (#196);
- anything else drops the term, names the target on `PruneResult::uncompensated`
  and labels the candidate `TransformClass::Approximate`, so the full-corpus
  scorer judges the approximation instead of the razor pre-judging it.

Ockham keeps the refusals that mention an aggregate — the exact collapse's
`AggregateTarget` and the merge's `AggregateTarget`, each a pre-check in its own
transform — but none of them ends a visit. The collapse and the merge are **alternate rungs**: a
better candidate when they are available, and when they refuse the ladder falls
through to the core prune, which takes the visit. `AblationSkip` is the skip type
of the rewrite Issue #182 retired (`ablate_mean`) and of the cleanup cascade
Issue #295 moved to core, so nothing in Ockham produces it today; its
mapping is kept correct so a future reader of that enum is not told an aggregate
is a category. Either way the refusal is a finding about one transform, filed
under `other` with the skip's own message in the detail, and `aggregate-squash`
is filed by nothing.

The record problem is the same one #192 had, and so is the remedy: a **blocked**
record carrying `aggregate-squash` is dropped at load, the visit reads unchecked,
and the sweep goes back to it. That matters for the GRQ re-measure — a blocked
record left in the store keeps its visit out of the sweep, and the whole point of
the milestone is to measure what the engine can now cut.

[`LearningsStore::load_screens`]: ../ockham/src/learnings.rs

## The dominant category, and the path built for it

On a forest-heavy GRQ creature roughly four hidden neurons in five feed an
aggregate squash or carry a typed synapse, so `aggregate-squash` (with
`unsafe-topology` behind it) dominated the blocked population. That is the
measurement #93 recorded and the code paths agree with it: before #103 every one
of those visits ended at the aggregate or typed-synapse check in Ockham's own
rewrite (`ablation::ablate_mean`, retired by Issue #182). Those were the neurons
worth a new proposal path, and `ockham/src/substitute.rs` is it.

Neither half of that population is a blocked category any more. The visits filed
under `unsafe-topology` are ordinary candidates the shared engine takes (#192),
and the aggregate half is converted, folded or approximated by core
(Issues #196, #197 and #200). Both codes are retired, and constant substitution
stands on its own merits as an **alternate candidate**: the neuron ladder asks
core for the prune first and returns it when every target got the removal back as
a bias fold, and only where the prune could *not* compensate the cut does the
substitution win — it keeps the edge rather than approximating the term away.

The mean-activation ablation removes the neuron and folds its mean into every
downstream **bias**. That is only valid where the target sums its inputs. An
aggregate target does not sum, and a bias cannot stand in for a synapse role, so
the fold fails closed.

Constant substitution keeps the **edge** and replaces the **source**:

```mermaid
flowchart LR
    subgraph before
        X[input] --> H["h (TANH)"]
        H -->|condition| I[IF]
        I --> O[output]
    end
    subgraph substituted
        C["h (constant = mean)"] -->|condition| I2[IF]
        I2 --> O2[output]
    end
    subgraph cleaned ["after core cleanup"]
        I3["IF resolved to IDENTITY<br/>over the branch the mean selects"] --> O3[output]
    end
```

The middle stage is Ockham's rewrite; the last is what core's cleanup
(Issue #295) makes of it. Where the constant feeds an `IF` condition, the
constant goes with the `IF`. Where it feeds summing or aggregate targets, it
stays, normalised to bias 1 (core keeps its own bias where that rescale would
round a term reaching an `IF` condition or a discontinuous squash), unless the
cap of three support constants merges it
into an existing one.

- the hidden neuron becomes a `constant` neuron emitting its measured mean;
- its **incoming** synapses go, and whatever upstream structure that leaves
  feeding nothing cascades away with it — that is the pruning;
- its **outgoing** synapses still carry the constant to every target, and
  NEAT-AI-core's canonical cleanup (Issue #295) then normalises the constant to
  bias 1 and moves the mean into those weights, so `mean × weight` reaches each
  target unchanged. Aggregate targets such as `MAXIMUM` keep the same arity
  where the edge remains.

Where the constant is an `IF`'s **condition**, the creature now decides it, so
core rewrites that `IF` exactly into an `IDENTITY` over the branch the mean
selects (a positive mean keeps the positive branch); the constant and the
condition edge go with the other branch.

The claim being made is the razor's usual one — *this neuron's output is close
enough to its mean* — and core's downstream rewrites are exact given it. It is not, however,
a *weaker* claim than the bias fold: folding a mean into a summing target is
linear, whereas pinning a `MINIMUM`, `MAXIMUM` or `IF` **condition** input to
its mean can change which branch the target takes. That is why this is a proposal
and not a simplification: the sampled screen and the full-corpus scorer are what
decide whether the approximation held. Where the neuron really is constant, the
substitution is exact.

It remains a **proposal**. Every substituted candidate passes
`creature.validate()`, the sampled screen and the authoritative full-corpus
scorer like any other, and only the scorer accepts a cut.

### What it counts as

A substituted candidate is scored under a third kind, `constant`, beside
`identity` and `ablation`, in `screens/<host>.jsonl` and in the journal. An
accepted one removes a hidden neuron and the structure that fed it, so `cut:`
counts it as a cut (the hidden neuron is gone). It does not always leave a
`constant` neuron in its place: core's cleanup may normalise the constant to
bias 1, merge it into an existing support constant, or remove it with an `IF`
it resolved. So `neurons.len()` does not fall by a fixed
amount relative to the cut count. The growth
proxy Ockham reports, `hidden + synapses / 10`, moves the same way the scorer's
own cost of growth does, and the scorer is what accepts the trade.

### What it costs

A blocked visit used to be nearly free: the sweep rejected it before cloning the
creature (#91), so a batch of 100 candidates could walk five hundred neurons.
Every one of those neurons now produces a candidate instead, so a batch reaches
fewer neurons per sampled screen call — the same one screen call per batch, over
more useful work. That is the trade Issue #103 asks for: coverage per hour buys
less, and scorer-verified cuts per hour buys more, because the neurons being
screened are ones nothing was ever going to prune before.

## The unmeasured visit (Issue #199)

An absent statistic used to be a wall. If the sampled scan never reached a
hidden neuron, or an edge's source resolved to no fold value, Ockham filed
`missing-activation` and the visit was recorded as checked-and-blocked forever
— on a creature whose statistics cache did not cover it, that was the whole
razor stopping on a number it did not have.

It is not a wall, because the compensation was never Ockham's to withhold.
NEAT-AI-core's `prune_neuron` and `prune_synapse` both take `stats: None`: they
run every rewrite provable from the structure alone, fold what a source the
creature itself fixes is worth, and name whatever target is left carrying the
removal on `PruneResult::uncompensated` with the reason `NO_STATISTICS`. The
result is a valid canonical creature — an **approximate** transform, honestly
labelled — and the full-corpus scorer is what says whether losing that term was
worth it.

```mermaid
flowchart LR
    V["visit: neuron or edge"] --> S{"finite statistic?"}
    S -- yes --> H["hint: mean, variance"]
    S -- "no (Issue #199)" --> N["no statistics"]
    H --> C["core prune_neuron / prune_synapse"]
    N --> C
    C --> U["uncompensated: no-statistics<br/>transform: Approximate"]
    C --> P["candidate"]
    U --> P
    P --> R["screen · full-corpus scorer"]
```

So no Ockham code path files `missing-activation` for an **absent** statistic
any more. The neuron ladder still tries the exact IDENTITY collapse and the
correlated merge first — both are better candidates when they are available —
and it skips only the constant-substitution rung, which needs a mean to write
into the constant it creates. The code itself stays live for the one thing it
still means: a statistic that is present but not a usable number, whether it
was NEAT-AI-core that refused it or one of Ockham's own rewrites. Both the
neuron ladder and the edge resolver filter a non-finite mean to nothing before
the request is made, so the code names a corrupt measurement rather than a
category a sweep routinely fills.

## The categories with no path yet

`missing-activation` used to head this list. It does not any more — an
unmeasured visit is a scored candidate, see
[The unmeasured visit](#the-unmeasured-visit-issue-199).

- **`validation-failed`** — a candidate was built and NEAT-AI-core rejected it.
  This is the razor failing closed, and it is reported rather than retried: a
  candidate that cannot validate must never be silently replaced by a different
  transform, because the rejection is information about a shape the razor does
  not model. That reading covers Ockham's **own** rewrites; once a capability
  moves to the canonical NEAT-AI-core engine (#182), the same code after a
  supported core prune is an engine bug to raise there rather than a category
  to count — see [pruning-ownership.md](pruning-ownership.md).
- **`no-output-path`** — NEAT-AI-core rejects a hidden neuron with no outgoing
  edge (rule 18), so a validated incumbent never holds one. The code exists so a
  transform that would leave one refuses rather than emitting a candidate that
  cannot validate.
- **`frozen`** — the cut would break a frozen neuron or synapse (NEAT-AI-core
  #964). This is not a missing path: frozen structure is never pruned, and the
  mark is the creature's own (Issue #328), so the visit is left in place and
  counted here rather than under `validation-failed`.

## The fixture gate: zero blocked, and a kind on every record (Issue #202)

Everything above says a category was retired or a path was built. Issue #202 is
the executable statement of the result: a sweep over **any** pruning fixture
blocks nothing, under any live reason, and a non-zero count fails the build.

One test per fixture family in `ockham/src/run.rs` runs `establish_run` with a
batch wide enough for every hidden neuron and every edge the fixture carries,
then asserts `blocked == 0`, `blockedByReason == BlockedBreakdown::default()`
and — the positive half — that every screen record carries no
`blockedReason` and names a candidate kind. A zero that came from a sweep that
visited nothing would prove nothing, so the width comes from the fixture itself
and `checked == checkable` is asserted beside the zero.

The families covered are the aggregate (`MAXIMUM`) creature of Issue #93,
`fixtures::wide_creature` with an aggregate squash and point-wise,
`fixtures::hidden_identity_creature`, `fixtures::shortcut_edge_creature`,
`fixtures::identity_creature`, and `fixtures::if_minimum_creature` — added for
this gate because none of the others walks the aggregate paths: it carries an
`IF` output whose three inward edges hold the `condition`, `positive` and
`negative` roles, over a `MINIMUM` hidden neuron with two inward edges, so the
visits put core's `IF` rewrite (#198) and its one-edge aggregate conversion
(#197) in reach. The gate asserts the outcome — a candidate rather than a
blocked visit — not which rewrite produced it; the transforms themselves are
pinned in NEAT-AI-core's own tests.

```mermaid
flowchart LR
    F["pruning fixture"] --> S["establish_run<br/>candidates = hidden + edges"]
    S --> C["coverage.json"]
    C --> Z{"blockedByReason<br/>all zero?"}
    Z -- no --> X["test fails — Ockham or core regressed"]
    Z -- yes --> K{"every record names<br/>a candidate kind?"}
    K -- no --> X
    K -- yes --> G["gate green"]
```

One of those runs is handed a cached measurement carrying **no** neuron and no
input statistics at all, and asserts the run really read it — one cache file in
the workspace, still empty afterwards — because a seeded cache the run failed to
key would leave it measuring the corpus and the test would pass for the wrong
reason. That is the unmeasured case of Issue #199 held to the
same standard: with nothing measured, every visit still goes to core
uncompensated and comes back an approximate candidate, so `missing-activation`
stays at zero rather than absorbing the whole sweep.

Ockham builds against the NEAT-AI-core release its pin names, which the
`version-increment` job moves to the latest release on every PR, so these tests
are also the fleet's detector for a core pruning regression: a rewrite that starts
refusing a shape shows up as a blocked visit on a fixture in the `CI`
workflow rather than as a stalled sweep on a live creature.

## Where to read the breakdown

| Surface | What it carries |
|---|---|
| `screens/<host>.jsonl` | `blockedReason` per visit — hidden neuron or synapse — per screening epoch. |
| `coverage.txt` | The `reasons:` line under `blocked:`, commonest first with each category's share. |
| `coverage.json` | `blockedByReason`, one fixed key per code. |
| `experiments.jsonl` | The `coverage` record carries `blockedByReason` beside `blocked`. |
| `report` | `blockedByReason` and `dominantBlockedReason` for the latest snapshot, plus `blockedEpochs` — one row per screening epoch, holding that epoch's freshest breakdown as counts and as a rendered `reasons` string with each category's share. |

`blockedEpochs` is the historical half: a corpus change opens a new screening
epoch, and the series says whether a category is growing, shrinking, or was
solved by a new proposal path. The rows appear in the order the journals name
the epochs, and a journal that carries a blocked total with no reasons — every
journal written before #103 — has the difference filed as `unrecorded`, so the
sum invariant holds on the replay path too rather than only on the live one.

Every artefact is additive. A `coverage.json`, journal or screen record written
before #103 still deserialises — as no reasons, and as the `unrecorded`
category — and a reason code from a newer host reads as `other` rather than
failing the load of every record beside it.
