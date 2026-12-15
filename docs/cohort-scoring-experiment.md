# Native cohort scoring for pruning batches (Issue #310)

NEAT-AI-scorer (stSoftwareAU/NEAT-AI-scorer#683) added `rust_scorer --cohort`, which scores a directory of
near-clones as one union network so that shared neurons are computed once per
record. Pruning batches are exactly that: many candidates cut from one parent.
This document records what Ockham's scorer wrapper already did, what this change
adds, and a benchmark of cohort scoring against ordinary directory scoring.

## Audit of the existing wrapper

`ExternalScorer` appends every `--scorer-arg` value verbatim to each scorer call:
each sampled screen and each full-corpus cohort, and the baseline too unless the
exact-cleanup pre-pass scores it (see [Publication needs ordinary
verification](#publication-needs-ordinary-verification)). So
`--scorer-arg=--cohort` already turns cohort mode on. There is no new Ockham
flag. The `=` form is required: clap reads a bare `--scorer-arg --cohort` as an
unknown Ockham flag and exits with a usage error, which
`ockham/tests/cli.rs::a_bare_scorer_arg_cohort_is_a_usage_error` pins, beside
`the_documented_cohort_opt_in_reaches_the_scorer`.

What this change adds to the wrapper:

- `score_directory_reporting` returns the scorer's `[cohort]` stderr note as a
  `CohortNote`.
- `DirectoryScorer::score_directory` logs a hosted note as a detail line and a
  fallback as a warning that names the reason.
- The note never changes a score.
- `DirectoryScorer::without_cohort` returns the same scorer with `--cohort`
  removed, and `evaluate_full` uses it to verify a winner before publishing (see
  [Publication needs ordinary verification](#publication-needs-ordinary-verification)).

A failing scorer still fails the run loudly. For example, `--cohort` with
`--gpu on` is refused by the scorer.

## What the scorer cannot host

In these cases the scorer falls back to ordinary directory mode. Scores are the
same, at extra cost:

- a cost other than MSE or RMSE;
- a recurrent creature (`forwardOnly: false`);
- a neuron whose squash is an aggregate other than MINIMUM, MAXIMUM or IF;
- a union larger than core's node limit.

Cohort mode is CPU only.

## Method

The bench is `ockham/examples/cohort_scoring_bench.rs`. For each (shape, seed)
it runs three arms on one real sweep batch (`Sweep::fill_batch`):

- `ordinary`: sampled `screen_batch`, then `evaluate_full`, in plain directory
  mode.
- `cohort`: the same two stages with `--cohort`, then the ordinary full
  verification of the accepted winner that production runs before it publishes.
  The verification is charged to this arm.
- `hybrid`: one cohort full-corpus call ranks every candidate, then the top
  `--verify` (8) positive candidates go through `evaluate_full` with the
  ordinary scorer.

The two screen arms run `evaluate_full` with a `best.json` path inside the
benchmark's own temporary directory, so the cohort arm exercises the production
publication rule. The hybrid arm's verify stage is ordinary already. Nothing
leaves the temporary directory.

Shapes:

- `layered`: 32 inputs, two TANH layers of 96, 2 outputs, every fifth hidden
  neuron dead wood.
- `forest-if`: 60 shallow trees with IF gates (hostable).
- `mean-fallback`: `layered` plus one MEAN neuron, so cohort mode falls back and
  its cost is charged. This shape has since been removed from the bench, with
  the `MEAN` squash itself (NEAT-AI-core issue #975); its rows below are kept as
  the recorded result.

Seeds 1 to 3, 100 candidates per batch, default sample rate, corpora of 20,000
and 200,000 synthetic records. Scorer: NEAT-AI-scorer Develop `c6af5d9`, CPU,
MSE. Host: a shared 7-core container. Timings are indicative only and never a
gate.

## Reproduce

```bash
cargo run --release -p neat_ai_ockham --example cohort_scoring_bench -- \
  --scorer /path/to/rust_scorer --seeds 3 --candidates 100 --records 20000 \
  --out docs/experiments/cohort-scoring-v1-20k.jsonl
```

Use `--records 200000` and `--out docs/experiments/cohort-scoring-v1-200k.jsonl`
for the larger corpus. The raw results are in `docs/experiments/`: one JSON
object per line, per-seed rows with `ordinary`, `cohort` and `hybrid` arms, then
a per-shape `summary` row.

## Results

Median total milliseconds over 3 seeds, with the ratio to ordinary.

20,000 records:

| shape | ordinary ms | cohort ms | hybrid ms | parity (all seeds) | max screen Δ diff | summed gain ordinary / cohort / hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| layered | 1056 | 506 (0.48×) | 326 (0.31×) | yes | 1.6e-8 | 0.9641 / 0.9641 / 0.8916 |
| forest-if | 1429 | 755 (0.53×) | 353 (0.25×) | yes | 1.3e-8 | 5.9397 / 5.9397 / 5.4952 |
| mean-fallback | 1200 | 1554 (1.29×) | 1431 (1.19×) | yes | 0 | 0.6738 / 0.6738 / 0.5832 |

200,000 records:

| shape | ordinary ms | cohort ms | hybrid ms | parity (all seeds) | max screen Δ diff | summed gain ordinary / cohort / hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| layered | 2707 | 1027 (0.38×) | 1009 (0.37×) | yes | 2.7e-9 | 0.9714 / 0.9714 / 0.8735 |
| forest-if | 7907 | 1195 (0.15×) | 1843 (0.23×) | yes | 3.3e-9 | 5.9972 / 5.9972 / 5.5709 |
| mean-fallback | 5924 | 6494 (1.10×) | 9539 (1.61×) | yes | 0 | 0.7401 / 0.7401 / 0.6478 |

"Parity" means, for ordinary against cohort, the same screen candidate set, the
same screen ranking by sampled Δ, the same screen winners and the same accepted
full-corpus winner. The accepted-gain difference between ordinary and cohort is
at most 4.4e-10.
The cohort time includes the ordinary confirmation of the accepted winner.

Ordinary made exactly 2 scorer calls per seed, and cohort made 3: the sampled
screen, the cohort full score and the ordinary confirmation. Cohort made 2
hosted notes on the hostable shapes and 2 fallbacks on `mean-fallback`; the
confirmation prints no note. Hybrid made 1 hosted or fallback rank call and 1
ordinary verify call. Every row had 100 candidates per
batch and 0 skipped.

Gain per host-hour at 200,000 records (seeds 1 / 2 / 3):

| shape | ordinary | cohort |
| --- | --- | --- |
| layered | 712 / 332 / 183 | 2038 / 874 / 486 |
| forest-if | 604 / 461 / 1613 | 3366 / 2972 / 11378 |
| mean-fallback | 242 / 93 / 133 | 204 / 88 / 121 |

Hybrid matched the ordinary accepted winner on 2/3, 1/3 and 1/3 seeds (layered,
forest-if, mean-fallback) at 20,000 records, and on 1/3 seeds for every shape at
200,000. Its summed gain was lower than ordinary on every shape, because it
bundles only its 8 verified candidates.

## Parity, baselines and caches

The scorer documents each cohort score as bit-identical to scoring that creature
alone in a directory, and within the directory-mode regrouping tolerance
(about 1e-9 relative) of the same creature scored inside a larger directory.
The measured screen Δ differences above (at most 1.6e-8, absolute) changed no ranking, screen winner or accepted winner.

The baseline is scored in the same call as its candidates, so every Δ stays
paired within one call.

The fleet verdict cache does not key on scorer arguments. It needs no key change
because directory mode itself already moves scores by that tolerance when a
batch's make-up changes.

Unique edge roles (typed IF edges in `forest-if`) are untouched: the bench
drives the production `Sweep`, `screen_batch` and `evaluate_full`. Deadlines are
not untouched, because the ordinary confirmation is a scorer call of its own;
see [Publication needs ordinary verification](#publication-needs-ordinary-verification).

## Publication needs ordinary verification

Issue #310 allows no publication without ordinary full verification. Cohort
ranking is exact, but a cohort-mode score is still not the ordinary score, so
`evaluate_full` does not publish on one:

- When it has a `best_path` to publish to and the scorer is in cohort mode
  (`DirectoryScorer::without_cohort` returns the ordinary scorer), it scores the
  incumbent and the winner together, paired in one call, with `--cohort`
  removed.
- The winner is written to `best.json` only if it still beats the incumbent by
  more than the entry's floor. Otherwise a warning is logged, no winner is
  returned and nothing is published.
- A scorer that is not in cohort mode needs no second call, because its full
  score already is the ordinary one.

Covered by `ockham/src/promote.rs::a_cohort_win_the_ordinary_scorer_refuses_is_not_published`,
`a_cohort_win_the_ordinary_scorer_confirms_is_published` and
`an_ordinary_scorer_publishes_with_no_second_verification`, and for the scorer
by `ockham/src/scorer.rs::without_cohort_strips_only_the_cohort_flag`.

Population re-entry publishes too. `reentry::compare_with_champion` scores the
Ockham best, the champion and the baseline in one call, and a positive headroom
writes `population-candidate.json`. It therefore scores with the ordinary
scorer (`without_cohort()` when the run is in cohort mode), never on a cohort
score. The call holds three creatures, so cohort mode would save nothing there.
Covered by `ockham/src/reentry.rs::a_frontier_win_seen_only_in_cohort_mode_writes_no_population_candidate`
and `a_frontier_win_the_ordinary_scorer_confirms_is_published`.

The exact-cleanup pre-pass publishes too. When it changes the creature it scores
the original and the compacted creature, adopts the compacted one unless its
score is lower, and writes the adopted creature to `best.json`. It therefore
scores both with the ordinary scorer (`without_cohort()` when the run is in
cohort mode), never on a cohort score. Each call holds one creature, so cohort
mode would save nothing there, and the opening baseline then matches the two
ordinary creatures that the confirmation reserve prices. Covered by
`ockham/src/run.rs::the_pre_pass_judges_the_compacted_creature_by_the_ordinary_scorer`
and `ockham/tests/cli.rs::the_documented_cohort_opt_in_reaches_the_scorer`.

### The confirmation is not free, and the deadline pays for it

The confirmation scores two creatures with nothing shared, so it is not cheap
beside the cohort. In the 200,000-record rows the cohort call
(`fullOutcomeMs`) took about 265 to 395 ms and the confirmation (`fullMs` less
`fullOutcomeMs`, scorer start-up included) a comparable 160 to 480 ms. It is
charged in the cohort arm above (3 scorer calls, not 2), which is why the
cohort arm's totals include it.

The run's wall-clock budget accounts for it as well:

- `FullOutcome::confirm_ms` reports the confirmation's own time, apart from
  `full_ms`, so the cohort's per-creature cost estimate stays a cohort figure.
- The run's cost model keeps a smoothed `confirm_ms`. Until one has been
  measured it prices the confirmation as two opening-baseline creatures.
- `cohort_budget` subtracts that figure from the usable budget (after the
  existing 25% apply reserve) before it sizes the cohort. When the remaining
  time cannot pay for both a cohort and its confirmation, no cohort starts, the
  run stops with reason `budget`, and the win is left in the screen cache for
  the next run, as for any cohort that cannot finish.

Covered by `ockham/src/run.rs::a_cohort_mode_budget_pays_for_the_ordinary_confirmation`,
`ockham/src/run.rs::a_cohort_mode_run_starts_no_cohort_it_cannot_also_confirm`
(a fake-clock run of the whole loop with a cohort-mode scorer) and
`ockham/src/promote.rs::the_confirmation_time_is_reported_only_when_one_ran`.

## Conclusion

Cohort screen and promote is retained as an opt-in through the existing
`--scorer-arg=--cohort`, with the ordinary confirmation before every publish. On
hostable shapes it cut median wall time to 0.15 to 0.53× with full rank and win
parity and identical gain, confirmation included.

It is not made the default: a scorer older than stSoftwareAU/NEAT-AI-scorer#683 rejects the flag, `--gpu on`
conflicts with it, and an unhostable creature (MEAN here) pays a 10 to 29%
fallback cost, confirmation included.

The hybrid arm is not retained. It never beat ordinary gain, and at 200,000
records it was slower than plain cohort scoring on `forest-if` and
`mean-fallback`. No production code path runs the hybrid.

## Owner step

Owner step: an operator with the private corpora runs the reproduce command's
arms against a production creature and corpus (`--scorer-arg=--cohort` in a
normal Ockham run vs without) on a quiet host; this repository holds synthetic
public fixtures only.
