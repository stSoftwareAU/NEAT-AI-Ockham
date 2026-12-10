# PR summary — Issue #310

## Summary

Benchmarks NEAT-AI-scorer's `--cohort` mode (stSoftwareAU/NEAT-AI-scorer#683) on real Ockham pruning batches against the ordinary directory path. It keeps what measurably helps, as an opt-in through the existing `--scorer-arg=--cohort`, and publishes nothing on a cohort score alone. Closes #310.

- **Wrapper audit:** `ExternalScorer` already appends every `--scorer-arg` value to each scorer call, so no new flag was needed. `ockham/src/scorer.rs` now reads the scorer's `[cohort]` stderr note into a `CohortNote`, exposed through `ExternalScorer::score_directory_reporting`. `DirectoryScorer::score_directory` logs a hosted batch as a detail line and a fallback as a warning. The note never changes a score.
- **Publication rule:** `DirectoryScorer::without_cohort` returns the same scorer with `--cohort` removed. `evaluate_full` uses it: when it has a `best_path` and the scorer is in cohort mode, it re-scores the incumbent and the winner together with the ordinary scorer, and writes `best.json` only if the winner still beats the incumbent by more than its floor. A refused win is logged and not published. Issue #310 requires ordinary full verification before publication.
- **Pre-pass publication:** the exact-cleanup pre-pass may write the compacted creature to `best.json`, so it scores the original and the compacted creature with `scorer.without_cohort()` when the run is in cohort mode. Each call holds one creature, so cohort mode saves nothing there, and the opening baseline is an ordinary one-creature score, as the confirmation reserve assumes.
- **Re-entry publication:** `reentry::compare_with_champion` writes `population-candidate.json`, so it also scores with `without_cohort()` when the run is in cohort mode. Its call holds three creatures, so cohort mode saves nothing there.
- **Deadline accounting:** the confirmation is a scorer call after the cohort. `FullOutcome::confirm_ms` reports its time apart from `full_ms`. The run's cost model keeps a smoothed figure, priced as two opening-baseline creatures until one has been measured, and `cohort_budget` subtracts it from the usable budget before sizing a cohort. A budget that cannot pay for both starts no cohort and leaves the win for the next run.
- **Benchmark:** `ockham/examples/cohort_scoring_bench.rs` runs three arms on one real sweep batch per (shape, seed):
  - ordinary screen and promote;
  - cohort screen and promote, including the ordinary confirmation above, which is charged to this arm;
  - hybrid: an exact cohort full-corpus rank, then ordinary paired verification of the top 8.
  It drives the production `Sweep`, `screen_batch`, `evaluate_full` and `ExternalScorer`. It uses synthetic, public fixtures only, and the two screen arms publish only into their own temporary directory.
- **Record:** `docs/cohort-scoring-experiment.md` holds the method, the results and the conclusion. The raw rows are in `docs/experiments/cohort-scoring-v1-{20k,200k}.jsonl`. The README has a short "Cohort scoring through the scorer" subsection and a pointer from the `--scorer-arg` row.
- **Flag form:** every document names `--scorer-arg=--cohort`. clap rejects a bare `--scorer-arg --cohort` as an unknown Ockham flag, because `--scorer-arg` does not allow hyphen values, and the existing research docs already use the `=` form.

## Spec

### Intent and Rationale

- Pruning batches are about 100 near-clones of one parent. Cohort mode computes their shared neurons once per record, so the question was whether that speeds up Ockham's screen and promote without changing any decision.
- Reusing the existing `--scorer-arg` pass-through avoids a second scorer path, and Ockham keeps no pruning or scoring logic of its own for this. The code added to the wrapper is the note reader, so fallbacks are visible rather than silent, and the `without_cohort` hook that lets the publisher verify on the ordinary path.

### Essential Design Decisions

- **Opt-in, not the default.** A scorer older than #683 rejects the flag, the scorer refuses `--cohort` with `--gpu on`, and an unhostable creature (MEAN here) pays 10–29% extra for the fallback, confirmation included. Making it the default would turn those into run failures or hidden cost.
- **The hybrid arm is not retained.** Its summed gain was lower than ordinary on every shape, and at 200,000 records it was slower than plain cohort scoring on `forest-if` and `mean-fallback`. It exists only in the benchmark.
- **The confirmation is not free.** In the 200,000-record rows it took 160 to 480 ms beside a cohort call of 265 to 395 ms, so it is charged in the cohort arm and reserved in the run's deadline budget rather than treated as negligible.
- **Cohort ranking is exact but not the publisher.** The scorer's parity claim does not satisfy the issue's rule, so the confirmation is mandatory in cohort mode and not configurable. The alternative, cohort for the sampled screen only, would keep an ordinary full score but give up the cohort saving on the full-corpus stage, so it was not taken.
- **The fleet verdict cache keys are unchanged.** The cache does not key on scorer arguments. Cohort scores agree with directory mode within the regrouping tolerance that directory mode already shows when a batch's make-up changes. In every recorded row, ranks, screen winners and the accepted winner matched.
- **Cohort notes are matched only at the start of a trimmed stderr line**, so a look-alike in the middle of a line never counts. The scan is linear, with no regex.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7409b71642c6 — since 2026-12-07T00:54:47Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- Measured against NEAT-AI-scorer Develop `c6af5d9`, built locally (CPU, MSE). The rows were re-recorded after the confirmation was added. The real stderr lines were observed: `[cohort] hosted 2 creatures: 3 neuron activations per record (directory mode 3, 1.0000x), 3 synapses per record (directory mode 3, 1.0000x)`, and `[cohort] fallback to directory mode: cost MAE is not hosted (MSE and RMSE only)`.
- Timings come from a shared 7-core container and are indicative only. The deterministic evidence is parity (identical ranks, winners and accepted creatures, and accepted-gain differences of at most 4.4e-10, confirmed by the ordinary scorer) and the counts of scorer calls and notes.
- Owner step: an operator with the private corpora reruns the comparison on a production creature and corpus on a quiet host (a normal Ockham run with `--scorer-arg=--cohort` against one without). This repository holds synthetic public fixtures only, as the issue directs.

## Evidence

Backend and CLI only; no UI files are touched.

| corpus | shape | ordinary ms | cohort ms | hybrid ms | parity | summed gain ordinary / cohort / hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| 20,000 | layered | 1056 | 506 (0.48×) | 326 (0.31×) | yes | 0.9641 / 0.9641 / 0.8916 |
| 20,000 | forest-if | 1429 | 755 (0.53×) | 353 (0.25×) | yes | 5.9397 / 5.9397 / 5.4952 |
| 20,000 | mean-fallback | 1200 | 1554 (1.29×) | 1431 (1.19×) | yes | 0.6738 / 0.6738 / 0.5832 |
| 200,000 | layered | 2707 | 1027 (0.38×) | 1009 (0.37×) | yes | 0.9714 / 0.9714 / 0.8735 |
| 200,000 | forest-if | 7907 | 1195 (0.15×) | 1843 (0.23×) | yes | 5.9972 / 5.9972 / 5.5709 |
| 200,000 | mean-fallback | 5924 | 6494 (1.10×) | 9539 (1.61×) | yes | 0.7401 / 0.7401 / 0.6478 |

Each figure is a median over seeds 1–3, with 100 candidates per batch. Ordinary and hybrid made 2 scorer calls per seed and cohort made 3 (screen, cohort full score, ordinary confirmation). The fallback cost and the confirmation are charged in the cohort arm, and the verification cost in the hybrid arm.

```mermaid
flowchart LR
    B[Sweep batch of 100 near-clones] --> O[ordinary: sampled screen → full promote]
    B --> C[cohort: same stages with --cohort → ordinary confirm of the winner]
    B --> H[hybrid: cohort full rank → ordinary verify top 8]
    C -->|hosted| U[union network, shared neurons once]
    C -->|MEAN, MAE, recurrent, too large| F[fallback note → directory mode, warning logged]
    O & C & H --> P[parity, gain, gain per host-hour]
```

## Test Plan

- Added `ockham/tests/real_scorer.rs::real_scorer_cohort_mode_reports_its_note_and_keeps_the_scores`. Against the real binary it checks:
  - an ordinary run carries no note;
  - `--cohort` yields a `Hosted` note starting with the text "2 creatures:", with scores and errors within 1e-9 of the ordinary run;
  - `--cost MAE --cohort` yields a `Fallback` whose reason names `MAE`, with scores identical to `--cost MAE` alone.

  It passed with `NEAT_SCORER_BIN` pointing at the locally built scorer. CI builds no scorer, so there it skips, like the file's existing test.
- Added `ockham/src/promote.rs` tests for the publication rule: `a_cohort_win_the_ordinary_scorer_refuses_is_not_published` (a win scored only in cohort mode is not published and no winner is returned), `a_cohort_win_the_ordinary_scorer_confirms_is_published` (publishes after exactly one cohort and one ordinary call) and `an_ordinary_scorer_publishes_with_no_second_verification`.
- Added `ockham/src/reentry.rs` tests `a_frontier_win_seen_only_in_cohort_mode_writes_no_population_candidate` (the cohort scorer is never asked and no `population-candidate.json` is written) and `a_frontier_win_the_ordinary_scorer_confirms_is_published`.
- Added `ockham/src/run.rs::a_cohort_mode_budget_pays_for_the_ordinary_confirmation` (a cohort-mode budget shrinks by the confirmation's cost and is `TooSmall` when it cannot pay for both; ordinary mode is unchanged) and `ockham/src/promote.rs::the_confirmation_time_is_reported_only_when_one_ran`.
- Added `ockham/src/run.rs::a_cohort_mode_run_starts_no_cohort_it_cannot_also_confirm`, which drives `establish_run_with_clock` on a `ManualClock` with a cohort-mode wrapper scorer whose ordinary call is slow. With a 0.1 s ordinary baseline (confirmation cheap) the run launches a full cohort. With an 8 s one, within the same 20 s budget, it stops with reason `budget` and journals no `full` record. The same 8 s costs with no cohort mode launch the cohort, so the stop is the confirmation reserve and nothing else. With `cost.confirms` forced to false the test fails.
- Added `ockham/src/run.rs::the_pre_pass_judges_the_compacted_creature_by_the_ordinary_scorer`: a cohort-mode scorer whose cohort score keeps the compacted creature (0.4 against 0.35) and whose ordinary score rejects it (0.6 against 0.65). `best.json` keeps 3 neurons, `exact-cleanup.json` records the rejection and the baseline is the ordinary 0.65. It fails when the pre-pass scores in cohort mode.
- Added `ockham/tests/cli.rs::the_documented_cohort_opt_in_reaches_the_scorer`, which runs the binary with `--scorer-arg=--cohort` and a logging stub scorer and asserts that the opening baseline (the pre-pass's ordinary call) carries no `--cohort` and every later call does, and `a_bare_scorer_arg_cohort_is_a_usage_error`, which pins why the `=` form is documented.
- Added `ockham/src/scorer.rs::without_cohort_strips_only_the_cohort_flag`, and `ockham/src/scorer.rs` unit tests for `cohort_note`: a hosted line, a fallback line, a note after other stderr noise, and `None` for no note or a mid-line look-alike. A stub-scorer test checks that the note is surfaced while `score_directory` returns the same map. All of these pass.
- Edited existing tests:
  - `ockham/src/scorer.rs::cohort_note_reads_a_hosted_line` and `cohort_note_is_surfaced_without_changing_the_scores` only changed while on this branch: their hosted fixture lines now use the real scorer's full format, which includes the `synapses per record` clause. Every assertion was kept.
  - `ockham/tests/readme_contract.rs` adds `--cohort` to `FOREIGN_FLAGS`, because it is a scorer flag the README now quotes, like `--cost`. Both contract directions still run against the real CLI help.
- Benchmark reproducibility: the rows in `docs/experiments/` were re-recorded with `cohort_scoring_bench --seeds 3 --candidates 100` at 20,000 and 200,000 records against the locally built scorer, after the last edit to the example. Every row has 100 candidates, 0 skipped and parity on candidate set, ranking, screen winners and accepted winner.
- Local gate: cargo fmt, clippy with `--all-targets`, the lib tests (896 pass) and the `cli`, `real_scorer` and `readme_contract` integration tests (the real-scorer one with `NEAT_SCORER_BIN` set) pass, plus markdownlint.

## Not done or not checked

- Production-corpus timings: these are external, an owner step with private data, as described above.
- The benchmark example has no unit tests of its own. The gate builds and lints it but runs no example tests. Its fixture validity fails loudly at run time through `checked()`.
- The real-scorer integration test skips in CI because no scorer is built there. It was run locally only.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
