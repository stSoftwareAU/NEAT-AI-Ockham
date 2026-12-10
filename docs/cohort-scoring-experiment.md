# Native cohort scoring for pruning batches (Issue #310)

NEAT-AI-scorer (stSoftwareAU/NEAT-AI-scorer#683) added `rust_scorer --cohort`, which scores a directory of
near-clones as one union network so that shared neurons are computed once per
record. Pruning batches are exactly that: many candidates cut from one parent.
This document records what Ockham's scorer wrapper already did, what this change
adds, and a benchmark of cohort scoring against ordinary directory scoring.

## Audit of the existing wrapper

`ExternalScorer` appends every `--scorer-arg` value verbatim to each scorer call:
the baseline, each sampled screen and each full-corpus cohort. So
`--scorer-arg --cohort` already turns cohort mode on. There is no new Ockham
flag.

What this change adds to the wrapper:

- `score_directory_reporting` returns the scorer's `[cohort]` stderr note as a
  `CohortNote`.
- `DirectoryScorer::score_directory` logs a hosted note as a detail line and a
  fallback as a warning that names the reason.
- The note never changes a score.

A failing scorer still fails the run loudly. For example, `--cohort` with
`--gpu on` is refused by the scorer.

## What the scorer cannot host

In these cases the scorer falls back to ordinary directory mode. Scores are the
same, at extra cost:

- a cost other than MSE or RMSE;
- a recurrent creature (`forwardOnly: false`);
- a neuron whose squash is an aggregate other than MINIMUM, MAXIMUM or IF (MEAN,
  for example);
- a union larger than core's node limit.

Cohort mode is CPU only.

## Method

The bench is `ockham/examples/cohort_scoring_bench.rs`. For each (shape, seed)
it runs three arms on one real sweep batch (`Sweep::fill_batch`):

- `ordinary`: sampled `screen_batch`, then `evaluate_full`, in plain directory
  mode.
- `cohort`: the same two stages with `--cohort`.
- `hybrid`: one cohort full-corpus call ranks every candidate, then the top
  `--verify` (8) positive candidates go through `evaluate_full` with the
  ordinary scorer.

Nothing is published (`FullConfig` with no `best.json`).

Shapes:

- `layered`: 32 inputs, two TANH layers of 96, 2 outputs, every fifth hidden
  neuron dead wood.
- `forest-if`: 60 shallow trees with IF gates (hostable).
- `mean-fallback`: `layered` plus one MEAN neuron, so cohort mode falls back and
  its cost is charged.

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
| layered | 1113 | 561 (0.50×) | 324 (0.29×) | yes | 1.6e-8 | 0.9641 / 0.9641 / 0.8916 |
| forest-if | 1450 | 642 (0.44×) | 306 (0.21×) | yes | 1.3e-8 | 5.9397 / 5.9397 / 5.4952 |
| mean-fallback | 1474 | 1546 (1.05×) | 1573 (1.07×) | yes | 0 | 0.6738 / 0.6738 / 0.5832 |

200,000 records:

| shape | ordinary ms | cohort ms | hybrid ms | parity (all seeds) | max screen Δ diff | summed gain ordinary / cohort / hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| layered | 2387 | 632 (0.26×) | 688 (0.29×) | yes | 2.7e-9 | 0.9714 / 0.9714 / 0.8735 |
| forest-if | 7866 | 832 (0.11×) | 1825 (0.23×) | yes | 3.3e-9 | 5.9972 / 5.9972 / 5.5709 |
| mean-fallback | 5027 | 5559 (1.11×) | 8862 (1.76×) | yes | 0 | 0.7401 / 0.7401 / 0.6478 |

"Parity" means, for ordinary against cohort, the same screen candidate set, the
same screen ranking by sampled Δ, the same screen winners and the same accepted
full-corpus winner. The accepted-gain difference between ordinary and cohort is
at most 4.4e-10.

Every arm made exactly 2 scorer calls per seed. Cohort made 2 hosted notes on
the hostable shapes and 2 fallbacks on `mean-fallback`. Hybrid made 1 hosted or
fallback rank call and 1 ordinary verify call. Every row had 100 candidates per
batch and 0 skipped.

Gain per host-hour at 200,000 records (seeds 1 / 2 / 3):

| shape | ordinary | cohort |
| --- | --- | --- |
| layered | 748 / 376 / 236 | 2049 / 1421 / 1000 |
| forest-if | 604 / 469 / 1621 | 6352 / 3466 / 19011 |
| mean-fallback | 271 / 118 / 146 | 240 / 107 / 139 |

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

Unique edge roles (typed IF edges in `forest-if`) and deadlines are untouched:
the bench drives the production `Sweep`, `screen_batch` and `evaluate_full`.

## Conclusion

Cohort screen and promote is retained as an opt-in through the existing
`--scorer-arg --cohort`. On hostable shapes it cut median wall time to
0.11 to 0.50× with full rank and win parity and identical gain.

It is not made the default: a scorer older than stSoftwareAU/NEAT-AI-scorer#683 rejects the flag, `--gpu on`
conflicts with it, and an unhostable creature (MEAN here) pays a 5 to 11%
fallback cost.

The hybrid arm is not retained. It never beat ordinary gain and is slower than
plain cohort scoring at 200,000 records. No production code path runs the
hybrid.

## Owner step

Owner step: an operator with the private corpora runs the reproduce command's
arms against a production creature and corpus (`--scorer-arg --cohort` in a
normal Ockham run vs without) on a quiet host; this repository holds synthetic
public fixtures only.
