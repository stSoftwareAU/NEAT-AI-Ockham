# PR summary — Issue #321: exact full-corpus feasibility scan

## Summary

Adds an exact feasibility scan (`ockham/src/scan.rs`). It predicts a
full-corpus Δscore for every scan-eligible synapse and hidden-neuron visit in
one pass. The scan caches the incumbent's activations per record block and
propagates each cut exactly through only the neurons it changes: ordinary
squashes via core's `apply_squash`, `IF` branch re-selection, and
`MINIMUM`/`MAXIMUM`/`MEAN`. There are no gradients anywhere. The per-record Δerror comes from
`neat_core::loss::mse_record`, and the Δcomplexity from
`neat_core::score::complexity_penalty` over the post-cut score components.
Cuts are evaluated in parallel (rayon) over a shared, immutable block.

The run loop (`ockham/src/run.rs`) runs the scan once per incumbent, after
replay and before the sampled screen:

- Each scanned visit is filed as checked under a new `estimated` state.
- Predictions at or above `--min-improvement` go straight to full-corpus
  scoring, best first. Only the scorer accepts.
- Each scored proposal's predicted Δ is compared with the scorer's Δ in
  `scan-calibration.jsonl`, and a gap above 1e-7 is warned about.
- Previously full-scored single-synapse cuts from the learnings cache are
  replayed as a back-test (matched rows, mean/max gap, AUC).
- The `scan:`, `rate:` and `full rescan` lines report the scan's own measured
  rate.

New flags: `--scan` (default on; `--scan=false` is the screen-only control)
and `--scan-block-records` (default 8192).

Part of #321. Two acceptance criteria can only be measured on the private
production corpus on a GRQ host: the 45-minute budget on the production
creature, and the observed sub-1e-7 calibration.

## Spec

### Intent and Rationale

- One full-corpus scorer pass per candidate costs about 3,254 h per rescan on
  the production creature. A 1% sampled screen cannot resolve wins of about
  2e-6. Exact sparse recomputation over cached activations gives a
  full-corpus Δ per cut for about the cost of one forward pass plus each cut's
  cone.
- Gradients were ruled out by the issue: `apply_derivative` returns 0 for
  aggregates, and the output is `MINIMUM`. The propagator recomputes exactly
  and never linearises.

### Essential Design Decisions

- **Index-order propagation.** `CompiledView::build` refuses any edge with
  `from >= to` (`ScanError::RecurrentEdge`), so compiled index order is
  topological. `propagate_record` recomputes each cone neuron exactly once, in
  ascending order, with its own cut modification. An earlier version on this
  branch counted twice any output reached by two paths, and dropped a target's
  own modification when the cone revisited it.
- **No silent estimates.** Some cuts are not predicted. They are listed as
  `unmodeled` and left to the existing sampled sweep:
  - a cut whose core prune would also cascade (it strands a hidden or constant
    neuron; also recorded in `cascade_unmodeled`);
  - neurons with a correlated-merge proposal;
  - neurons with no outgoing edge.
  Unsupported structure ends the run with a `ScanError`: a non-MSE/RMSE cost,
  a recurrent edge, or an aggregate other than IF/MIN/MAX/MEAN. A cancel or the
  run deadline during the scan ends the run gracefully as `cancelled` or
  `timeout`.
- **The growth cost is inferred, not configured.** It is taken from the
  incumbent's authoritative baseline:
  `complexityPenalty / complexity_penalty(components, 1.0)`.
- **Cache entries are versioned.** Scan caches (`workspace/scan.v3.*.json`)
  are reused only when the creature, corpus, stats sample, scorer cost and
  baseline complexity penalty all match. `SCAN_FORMAT_VERSION` is 3, so caches
  from earlier versions of this branch are never read. This follows the
  persisted-shape rule by bumping the key.
- **Existing tests opt out of the default-on scan.** `test_defaults()` sets
  `scan: false`, and three integration tests pass `--scan=false`, so they keep
  testing the screen path they were written for. The scan path has its own
  tests.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@6a81401692ba — since 2026-12-09T21:09:10Z (issue opened) — NOT verified: `samples/GRQ-23-ockham.json` is not a file at that path on Develop and no commit since the issue was opened touched it, so it was not checked.
  - Classification: **actionable**. I listed the Develop commits since the
    issue was opened with `gh api`: `ba3bf56` (#322, Issue #309, a separate
    bare single-synapse deletion visit) and `6a81401` (#323, a benchmark).
    Neither contradicts the issue. The scan models #322's bare-deletion visit
    (`is_bare_deletion_key` in `build_cuts`). The repository has no
    `INTENT.md`. The worker's revalidation was unverified, so this check is
    my own.
- The shared score formula lives in NEAT-AI-core's `neat_core::score`
  (core PR #931), released in neat-core **v0.31.13**. This branch's pin moved
  there through `scripts/family-pins.sh`.

## Evidence

Backend/CLI change; no UI files.

```mermaid
flowchart LR
    A[incumbent + activation stats] --> B[CompiledView + per-block activation cache]
    B --> C{each cut, in parallel}
    C -->|cascade / merge / no outgoing| U[unmodeled → sampled sweep]
    C --> P[exact sparse propagation]
    P --> D[Δerror via mse_record\nΔcomplexity via complexity_penalty]
    D --> E[estimated coverage + ranked predictions]
    E -->|Δ ≥ --min-improvement, best first| F[full-corpus scorer — sole acceptor]
    F --> G[scan-calibration.jsonl: predicted vs scored Δ]
```

Exactness tests compare each prediction against the creature core actually
builds for the cut:

- `ockham/src/scan.rs::a_neuron_ablation_with_a_moved_target_downstream_matches_the_applied_candidate`
  and `ockham/src/scan.rs::a_minimum_output_fed_by_two_moved_inputs_counts_each_record_once`
  were observed failing on the earlier propagator. Both predictions were
  exactly 2× the applied value (0.4623 against 0.2312, and 0.1018 against
  0.0509). Both pass after the fix.
- `ockham/src/scan.rs::a_synapse_cut_predicts_the_core_complexity_change` was
  observed failing on the proxy formula (−0.001 against core's 0.00758), and
  passes at 1e-12 after the change.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — On the production creature, one run produces a full-corpus predicted Δ for **all** eligible synapses and hidden neurons, within the normal 45-minute budget. — evidence: `ockham/src/scan.rs::scan_feasibility`, `ockham/src/run.rs::a_scan_estimates_every_visit_and_stops_scan_complete_when_nothing_is_promising` — reviewer: partial — reason: external: the 45-minute timing must be measured by running Ockham with the scan on (the default) against `samples/GRQ-23-ockham.json` and the private corpus on a GRQ host, then reading the `scan:` log line and the journal `scan` record. Separately, cascading cuts, neurons with a correlated-merge proposal and neurons with no outgoing edge are left `unmodeled` for the sampled sweep rather than predicted.
- **partial** — Calibration: for every cut the run full-scores, report predicted Δ against scorer Δ. The two should agree to f32 accumulation noise, well under 1e-7. Any larger gap is a bug to fix, not a tolerance to widen. — evidence: `ockham/src/run.rs::a_scan_proposal_goes_straight_to_full_scoring_and_is_calibrated`, `ockham/tests/cli.rs::the_feasibility_scan_estimates_proposes_and_calibrates`, `CALIBRATION_WARN_GAP = 1e-7` — reviewer: partial — reason: reporting is delivered. external: agreement must be observed in `scan-calibration.jsonl` from a production run, because the in-repo tests use scripted scorers. One known risk is unverified: for duplicate from→to pairs, the scan removes only the first compiled row.
- **met** — Back-test against the learnings cache: replay previously full-scored single-synapse cuts and report how well the prediction ranks them. — evidence: `run_feasibility_scan` `back_test_rows`, `ockham/src/scan.rs` `BackTest` (matched, mean/max gap, AUC) in the journal `scan` record and log — reviewer: met
- **met** — The coverage, throughput and `rate:` / `eta:` lines report the scan, so `full rescan ~Xh` reflects the new path. — evidence: `ockham/src/throughput.rs::the_scan_rate_is_over_the_scans_own_time`, `::a_computed_scan_under_a_millisecond_is_still_measured`, `::a_cache_hit_only_scan_falls_back_to_the_screen`, `::the_scan_line_sits_between_the_funnel_and_the_rate` — reviewer: met
- **partial** — Unsupported structure fails the run with a clear error. No zero-derivative or other fallback. — evidence: `ockham/src/scan.rs::a_recurrent_creature_fails_loudly`, `::an_unsupported_cost_fails_loudly`, `::an_unknown_aggregate_fails_loudly` — reviewer: partial — reason: the reviewer cited three gaps. Unmodeled visits are left to the sweep (by design, and listed explicitly). `SynapseType::from` is infallible in the scan, which relies on `compile_creature` to refuse unknown types. Some penalty lookups default to 0.0 where core reports no penalty.
- **unrequested** — on-disk scan cache `workspace/scan.v3.*.json` with cross-run reuse — reviewer: unrequested — reason: makes "once per incumbent" hold across GRQ's repeated runs over the same incumbent.
- **unrequested** — `--scan` / `--scan=false` toggle (default on), and existing tests opted out — reviewer: unrequested — reason: a control arm and escape hatch for the new default path.
- **unrequested** — `MEAN` aggregate support in the propagator — reviewer: unrequested — reason: creatures carry MEAN, and the alternative was failing the whole run on it.
- **unrequested** — new stop reason `scan-complete` — reviewer: unrequested — reason: the run ends when every scan-covered visit is checked and none clears the floor, so it does not idle.
- **unrequested** — neat-core v0.31.11 → v0.31.13 pin, crate version bump, and lockfile refreshes (`getrandom`, `r-efi`, `serde*`) — reviewer: unrequested — reason: the shared `neat_core::score` formula ships in v0.31.13. The pin moved through `scripts/family-pins.sh` and the auto-version commit.
- **unrequested** — the new `scan:` line and the `coverage.json` keys `scanEstimated` / `scanEstimatedPerHour` — reviewer: unrequested — reason: these are how the coverage and rate lines "report the scan". They are additive in `docs/grq-integration.md`.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. The reviewer used `CONTRIBUTING.md`, the README safety invariants and `docs/pruning-ownership.md`.

- **violation** — Δcomplexity omitted core's cleanup cascade, so cascading cuts were under-predicted and could be silently filed as checked — evidence: `ockham/src/scan.rs` — reason: fixed in this diff: `cascades()` routes those cuts to `unmodeled`/`cascade_unmodeled`. Tests: `a_cut_that_strands_its_hidden_source_is_unmodeled_not_predicted` and `a_cut_that_strands_its_constant_source_is_unmodeled_not_predicted`.
- **violation** — under RMSE, the baseline check compared the scan's MSE with the scorer's RMSE — evidence: `ockham/src/run.rs` — reason: fixed in this diff: `ScanOutcome.baseline_error` is now finalised under the cost. Test: `an_rmse_scan_reports_the_finalised_baseline_error`.
- **violation** — the `UnsupportedSquash` arm is untested — evidence: `ockham/src/scan.rs` — reason: fixed in this diff: core's parser refuses `HYPOT`/`HYPOTv2` before the scan, so the arm is unreachable today. The guard stays as the fail-loud refusal for a future aggregate, and the test comment now says so.
- **violation** — `a_scan_cache_is_reused_by_the_next_run` did not fail without the cache-load path — evidence: `ockham/src/run.rs` — reason: fixed in this diff: the cached `recordCount` is tampered with, and the second run must report the tampered value.
- **violation** — a cancel during the scan failed the run, and the first scan had no deadline — evidence: `ockham/src/run.rs` — reason: fixed in this diff. Tests: `a_cancel_during_the_scan_ends_the_run_cancelled_not_failed` and `a_deadline_during_the_scan_ends_the_run_timeout_not_failed`. Each was observed failing with the graceful mapping reverted.
- **clean** — The supplied creature is never written. Scan proposals reach acceptance only through the full-corpus cohort, and candidates are built by `sweep::propose` (core). Squash and complexity penalties are read from core, not copied. Each cut's sum is sequential inside the rayon map. `--scan` and `--scan-block-records` are documented in the README options table. No workflow changes. No document declares any review-enforced rule, so none were checked.

## Test Plan

- `./quality.sh < /dev/null` on head `fddff9f`: passed ("All quality checks passed!").
- New tests in `ockham/src/scan.rs`, all passing (38 in the `scan` filter):
  - Exactness against the applied candidate: `a_neuron_ablation_with_a_moved_target_downstream_matches_the_applied_candidate`, `a_minimum_output_fed_by_two_moved_inputs_counts_each_record_once`, `a_prune_model_matches_the_core_prune_per_record`, `an_if_condition_cut_models_the_flatten_per_record`, `a_mean_target_drop_matches_the_core_prune`, `a_substitution_model_keeps_aggregate_arity`.
  - Formula: `a_synapse_cut_predicts_the_core_complexity_change`, `an_rmse_scan_reports_the_finalised_baseline_error`.
  - Refusals: `a_recurrent_creature_fails_loudly`, `an_unsupported_cost_fails_loudly`, `an_unknown_aggregate_fails_loudly`, `a_cut_that_strands_its_hidden_source_is_unmodeled_not_predicted`, `a_cut_that_strands_its_constant_source_is_unmodeled_not_predicted`.
  - Classification and ranking: `a_constant_source_folds_exactly_and_is_classified`, `predictions_rank_best_first`.
  - Cache: `cache_round_trip_and_key_mismatch` (v1/v2 version, cost-name and complexity-penalty mismatches refused; a full match loads).
- New tests in `ockham/src/run.rs`: `a_scan_estimates_every_visit_and_stops_scan_complete_when_nothing_is_promising`, `a_scan_proposal_goes_straight_to_full_scoring_and_is_calibrated`, `a_scan_cache_is_reused_by_the_next_run`, `a_cancel_during_the_scan_ends_the_run_cancelled_not_failed`, `a_deadline_during_the_scan_ends_the_run_timeout_not_failed`. All 140 `run::tests` pass.
- `ockham/src/throughput.rs`: `a_scan_measures_the_full_rescan`, `the_scan_rate_is_over_the_scans_own_time`, `a_computed_scan_under_a_millisecond_is_still_measured`, `a_cache_hit_only_scan_falls_back_to_the_screen`, `the_scan_line_sits_between_the_funnel_and_the_rate`.
- `ockham/tests/cli.rs::the_feasibility_scan_estimates_proposes_and_calibrates`: an end-to-end CLI run with the scan on.
- Existing tests edited:
  - `ockham/tests/cli.rs` (two tests), `ockham/tests/sweep_restart.rs`, and `test_defaults()` in `ockham/src/run.rs` only add `--scan=false` / `scan: false`.
  - No assertion or expected value changed; each still tests the screen path it was written for.
  - Two scan-fixture tests (`a_mean_target_drop_matches_the_core_prune`, `a_prune_model_matches_the_core_prune_per_record`) and `a_constant_source_folds_exactly_and_is_classified` gained one edge each, so the cut under test no longer strands a neuron. Their assertions are unchanged, and the stranding case is now covered by the two `…_is_unmodeled_not_predicted` tests.

**Not done or not checked:**

- The production-corpus timing and calibration measurement (external, above).
- The duplicate from→to pair modelling (387 duplicates on the production creature) is not verified against core's `prune_edge`.
- A constant-source edge into an IF/MIN/MAX target is labelled plain `Prune` rather than `FoldableConstant`. Constant-source cuts are not counted separately in the log or journal.
- Bundles reach the existing promote path through the predicted Δ in `SampledWinner.delta`; the additivity module is not called.
