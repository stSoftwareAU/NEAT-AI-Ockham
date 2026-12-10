# PR summary — Issue #310

## Summary

Benchmarks NEAT-AI-scorer's `--cohort` mode (stSoftwareAU/NEAT-AI-scorer#683) on real Ockham pruning batches against the ordinary directory path. It keeps what measurably helps, as an opt-in through the existing `--scorer-arg --cohort`. Closes #310.

- **Wrapper audit:** `ExternalScorer` already appends every `--scorer-arg` value to each scorer call, so no new flag was needed. `ockham/src/scorer.rs` now reads the scorer's `[cohort]` stderr note into a `CohortNote`, exposed through `ExternalScorer::score_directory_reporting`. `DirectoryScorer::score_directory` logs a hosted batch as a detail line and a fallback as a warning. The note never changes a score.
- **Benchmark:** `ockham/examples/cohort_scoring_bench.rs` runs three arms on one real sweep batch per (shape, seed):
  - ordinary screen and promote;
  - cohort screen and promote;
  - hybrid: an exact cohort full-corpus rank, then ordinary paired verification of the top 8.
  It drives the production `Sweep`, `screen_batch`, `evaluate_full` and `ExternalScorer`. It publishes nothing and uses synthetic, public fixtures only.
- **Record:** `docs/cohort-scoring-experiment.md` holds the method, the results and the conclusion. The raw rows are in `docs/experiments/cohort-scoring-v1-{20k,200k}.jsonl`. The README has a short "Cohort scoring through the scorer" subsection and a pointer from the `--scorer-arg` row.

## Spec

### Intent and Rationale

- Pruning batches are about 100 near-clones of one parent. Cohort mode computes their shared neurons once per record, so the question was whether that speeds up Ockham's screen and promote without changing any decision.
- Reusing the existing `--scorer-arg` pass-through avoids a second scorer path, and Ockham keeps no pruning or scoring logic of its own for this. The only code added to the wrapper is the note reader, so fallbacks are visible rather than silent.

### Essential Design Decisions

- **Opt-in, not the default.** A scorer older than #683 rejects the flag, the scorer refuses `--cohort` with `--gpu on`, and an unhostable creature (MEAN here) pays 5–11% extra for the fallback. Making it the default would turn those into run failures or hidden cost.
- **The hybrid arm is not retained.** Its summed gain was lower than ordinary on every shape, and at 200,000 records it was slower than plain cohort scoring. It exists only in the benchmark.
- **The fleet verdict cache keys are unchanged.** The cache does not key on scorer arguments. Cohort scores agree with directory mode within the regrouping tolerance that directory mode already shows when a batch's make-up changes. In every recorded row, ranks, screen winners and the accepted winner matched.
- **Cohort notes are matched only at the start of a trimmed stderr line**, so a look-alike in the middle of a line never counts. The scan is linear, with no regex.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@7409b71642c6 — since 2026-12-07T00:54:47Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- Measured against NEAT-AI-scorer Develop `c6af5d9`, built locally (CPU, MSE). The real stderr lines were observed: `[cohort] hosted 2 creatures: 3 neuron activations per record (directory mode 3, 1.0000x), 3 synapses per record (directory mode 3, 1.0000x)`, and `[cohort] fallback to directory mode: cost MAE is not hosted (MSE and RMSE only)`.
- Timings come from a shared 7-core container and are indicative only. The deterministic evidence is parity (identical ranks, winners and accepted creatures, and accepted-gain differences of at most 4.4e-10) and the counts of scorer calls and notes.
- Owner step: an operator with the private corpora reruns the comparison on a production creature and corpus on a quiet host (a normal Ockham run with `--scorer-arg --cohort` against one without). This repository holds synthetic public fixtures only, as the issue directs.

## Evidence

Backend and CLI only; no UI files are touched.

| corpus | shape | ordinary ms | cohort ms | hybrid ms | parity | summed gain ordinary / cohort / hybrid |
| --- | --- | --- | --- | --- | --- | --- |
| 20,000 | layered | 1113 | 561 (0.50×) | 324 (0.29×) | yes | 0.9641 / 0.9641 / 0.8916 |
| 20,000 | forest-if | 1450 | 642 (0.44×) | 306 (0.21×) | yes | 5.9397 / 5.9397 / 5.4952 |
| 20,000 | mean-fallback | 1474 | 1546 (1.05×) | 1573 (1.07×) | yes | 0.6738 / 0.6738 / 0.5832 |
| 200,000 | layered | 2387 | 632 (0.26×) | 688 (0.29×) | yes | 0.9714 / 0.9714 / 0.8735 |
| 200,000 | forest-if | 7866 | 832 (0.11×) | 1825 (0.23×) | yes | 5.9972 / 5.9972 / 5.5709 |
| 200,000 | mean-fallback | 5027 | 5559 (1.11×) | 8862 (1.76×) | yes | 0.7401 / 0.7401 / 0.6478 |

Each figure is a median over seeds 1–3, with 100 candidates per batch and 2 scorer calls per arm per seed. The fallback cost is charged in the cohort arm on `mean-fallback`, and the verification cost in the hybrid arm.

```mermaid
flowchart LR
    B[Sweep batch of 100 near-clones] --> O[ordinary: sampled screen → full promote]
    B --> C[cohort: same stages with --cohort]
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
- Added `ockham/src/scorer.rs` unit tests for `cohort_note`: a hosted line, a fallback line, a note after other stderr noise, and `None` for no note or a mid-line look-alike. A stub-scorer test checks that the note is surfaced while `score_directory` returns the same map. All of these pass.
- Edited existing tests:
  - `ockham/src/scorer.rs::cohort_note_reads_a_hosted_line` and `cohort_note_is_surfaced_without_changing_the_scores` only changed while on this branch: their hosted fixture lines now use the real scorer's full format, which includes the `synapses per record` clause. Every assertion was kept.
  - `ockham/tests/readme_contract.rs` adds `--cohort` to `FOREIGN_FLAGS`, because it is a scorer flag the README now quotes, like `--cost`. Both contract directions still run against the real CLI help.
- Benchmark reproducibility: after the last edit to the example, `cohort_scoring_bench --shape layered --seeds 1 --records 20000` reproduced the recorded row's synapse count, candidate count, accepted winners and gains exactly.
- `./quality.sh < /dev/null` passed on commit 167fa2c: fmt, clippy with `--all-targets`, 870 lib tests plus the integration suites, rustdoc, cargo-deny, codespell and markdownlint.

## Not done or not checked

- Production-corpus timings: these are external, an owner step with private data, as described above.
- The benchmark example has no unit tests of its own. The gate builds and lints it but runs no example tests. Its fixture validity fails loudly at run time through `checked()`.
- The real-scorer integration test skips in CI because no scorer is built there. It was run locally only.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
