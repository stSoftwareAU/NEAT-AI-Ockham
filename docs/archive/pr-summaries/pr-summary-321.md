# PR summary — Issue #321: predict stranding scan cuts, fail loud

## Summary

PR #324 delivered the exact feasibility scan. This follow-up fills the gaps it
recorded in `ockham/src/scan.rs`:

- **Source-stranding cuts are now predicted.** Some cuts make core's cleanup
  remove a hidden or constant source left with no outward edge (and possibly
  that source's own feeders). PR #324 left all of these unmodeled. That
  cleanup removes only dead structure, so the direct cut's sparse propagation
  stays exact. Only the complexity differs, and the scan now takes it from the
  candidate core builds for the cut (`sweep::propose`, then
  `compute_score_components`). The builds run in parallel with rayon and stop
  on cancel or at the run deadline, and stop starting at the build budget
  (see **Bounded builds**).
- **Target-stranding cuts are now predicted too.** A cut that leaves a hidden
  *target* with no inward edge makes core fold that target. Core folds it at
  the value it computes from no inward edge: its squashed bias, after the
  cut's bias fold. That is the value the propagator already gives the target,
  so the propagated Δerror stands, and the complexity again comes from core's
  build.
- **Refusals.** A cut is unmodeled instead (`cascade_unmodeled`) when core
  refuses it, proposes a different kind of candidate, folds any neuron other
  than a target the cut strands, or rewrites an `IF` (a static flatten, a
  restored role or a downgrade). The check is `rewrites_beyond_the_model`.
- **Bounded builds.** Each stranding build is a whole-creature cleanup, and
  they run before the first corpus record is read. They now share a quarter of
  the time left to the run deadline (`BUILD_BUDGET_DIVISOR`, `build_deadline`
  in `ockham/src/scan.rs`). A build not started by then leaves its cut in
  `unmodeled` and `cascade_unmodeled`, as before this PR. Which cuts are
  skipped depends on timing; a skipped cut only loses its prediction.
- **Fail loud.** An unknown compiled synapse-type code is now a
  `ScanError::Compile`. Previously `SynapseType::from` read it as a default
  role. Magnitude and squash penalty failures, and core failing to score a
  candidate it built, are now a new `ScanError::Score`. They no longer
  default to `0.0` or quietly drop the cut. Core's own scoring charges an
  unknown squash name nothing, so `core_squash_penalty` parses the name first
  and refuses an unknown one. A scorer that reports no cost name now fails
  the scan with `ScanError::CostNotReported`. It is no longer read as `MSE`.
- **Calibration bounds at 1e-7.** Every scan test that compares a predicted
  Δerror with the applied candidate's forward pass now asserts a gap under
  1e-7, down from 1e-5 or 1e-6, and all of them pass. The run's
  baseline-error check (scan forward pass against the scorer's figure) now
  warns above `CALIBRATION_WARN_GAP` (1e-7), down from 1e-4.
- **Cache.** `SCAN_FORMAT_VERSION` is now 5. v3 and v4 caches carry the old
  routing, so they are not read.
- **Duplicate from→to pairs** into an `IF` are checked against core's prune.
  The scan already matched it, so no change was needed.

Part of #321. Three things are still open:

- The 45-minute budget can only be measured on the private production corpus
  on a GRQ host. The cost of the stranding builds alone is measured below on
  a synthetic forest, and is large: the bound keeps the scan inside the run,
  but at that size nearly every stranding cut stays unmodeled.
- So can the observed sub-1e-7 agreement with the production scorer.
- Neurons with a correlated-merge proposal, and neurons with no outgoing
  edge, still go to the sampled sweep.

## Spec

### Intent and Rationale

- Stranding cuts were the largest class of scan-eligible visits still sent
  back to the slow sampled sweep. Core's cleanup is the only owner of what a
  cascade removes or folds, so the scan reads core's built candidate rather
  than copying the cleanup rules.
- The Δerror still comes from the scan's exact propagation. Dead structure
  feeds no output, and a folded target keeps its value, so the propagated
  Δerror is already the applied cut's.

### Essential Design Decisions

- **Complexity from core, error from the propagator.** A stranding cut takes
  core's components. For a source, the cascade removes only dead structure.
  For a target, core's fold (`fold_zero_inward_hidden` in core's
  `prune_cleanup.rs`) keeps the value the target computes with no inward
  edge. Core either moves that value into the outward weights, which can
  differ by one f32 ulp per term, or keeps the neuron as a constant at its
  exact f32 value where the value reaches a decision. Either way the
  propagated Δerror is the applied cut's to f32 noise.
- **Refuse rather than guess.** If core's candidate does any rewrite the
  propagator does not model, the cut is routed to `cascade_unmodeled`. That
  covers a fold of a neuron the cut does not strand, a static `IF`, a
  restored `IF` role, and a downgrade. A core error on a candidate it built
  ends the scan.
- **No cost name is an error, not `MSE`.** Without the name the scan cannot
  tell an `MSE` mean from an `RMSE`, so it refuses. Every scorer fixture in
  the repo reports `costName`, and so does the real scorer's recorded output
  (`docs/experiments/soft-gate-smoke-results-v1.json`).
- **Cache key bumped, not converted.** The persisted shape is unchanged, but
  its routing is stale. Bumping to v5 forces a live rescan rather than
  reading old routing as new.

### Undiscoverable Facts

- Intent revalidation: unverified — reviewed Develop@f22d397a8a26 — since 2026-12-09T21:09:10Z (issue opened) — NOT verified: `samples/GRQ-23-ockham.json` is not a file at that path on Develop and no commit since the issue was opened touched it, so it was not checked.
  - Classification: **actionable** (remaining scope). The Develop commits
    since the issue opened are `f22d397` (this issue's own PR #324, merged),
    `6a81401` (#323, a benchmark) and `ba3bf56` (#322, bare-deletion visits,
    which the scan models). None of them contradicts the issue. The repository
    has no `INTENT.md`. A `gh api` re-check hit the GitHub rate limit in this
    run, so this list comes from the branch history (`git log`) at
    `f22d397`.
- Core validation rule 26b lets a from→to pair repeat only into an `IF`, with
  distinct roles. Core's `prune_edge` removes the rows that match the first
  listed row's role. The scan's `pair_row` keeps that same first row,
  because compiled rows follow the creature's own listing order, and
  `CompiledView::build` checks that order.
- Core's `compute_score_components` skips a squash name it cannot parse
  (penalty 0). The scan's compile step already refuses such a creature, and
  `core_squash_penalty` now refuses the name as well.

## Evidence

Backend/CLI change; no UI files.

```mermaid
flowchart LR
    C[cut] --> T{strands a target or a source?}
    T -->|no| D[direct structural delta]
    T -->|yes| B{inside the build budget?}
    B -->|no| U
    B -->|yes| P[core builds candidate in parallel]
    P -->|refused / IF rewrite / other fold| U[unmodeled + cascade_unmodeled]
    P -->|built| K[core's post-cut components]
    D --> E[exact propagated Δerror + Δcomplexity]
    K --> E
```

- `ockham/src/scan.rs::a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade`
  was observed failing on the old routing. Its first assertion panicked with
  `unmodeled = ["synapse␟input-0␟h_src", "synapse␟h_src␟output-0"]`. It passes
  now. Δerror matches the applied candidate under 1e-7, and Δcomplexity
  matches core's figure at 1e-12.
- `ockham/src/scan.rs::a_cut_that_strands_its_target_is_predicted_with_cores_fold`
  replaces `a_cut_that_strands_its_target_stays_unmodeled`. It asserts the
  cut is not in `unmodeled`, which is exactly what the old routing produced.
  It checks that core really folds `h_t` (`folded_neurons == ["h_t"]`). Δerror
  matches the applied candidate under 1e-7, and Δcomplexity matches core's
  figure at 1e-12.

- `ockham/examples/scan_cascade_bench.rs` builds a forest of N hidden neurons
  (84% `IF`, five inward edges and one outward edge each; N=10,606 gives
  63,636 synapses) and runs `scan_feasibility` over a one-record corpus. It was
  run on a shared 9-core host, so the timings are indicative only. With no
  deadline the scan took 0.4 s at N=200, 2.5 s at N=400 and 19.6 s at N=800,
  growing about cubically. At N=10,606 there are 20,147 stranding cuts. With a
  120 s budget the builds got their 30 s share and finished about 15 of them:
  the scan completed in 34.5 s with 62,590 predictions and 20,132 stranding
  cuts left in `cascade_unmodeled`. Unbounded, that size would not finish
  inside the run, which the review flagged.
- `ockham/src/scan.rs::a_cut_whose_core_build_flattens_an_if_is_unmodeled_not_predicted`
  drives `scan_feasibility` on a creature where cutting an `IF`'s only
  condition edge strands its hidden source. It checks first, with
  `sweep::propose`, that core really flattens the `IF` statically. The cut is
  then in `unmodeled` and `cascade_unmodeled` with no prediction, and the
  sibling cut is still predicted. With the `rewrites_beyond_the_model` call
  removed from `core_after`, it fails on its first scan assertion
  (`unmodeled = []`).
- `ockham/src/scan.rs::a_stranding_cut_not_built_in_time_is_unmodeled_and_the_rest_are_kept`
  calls `build_cuts` with a build deadline already reached: both cuts that
  strand `h_src` are unmodeled and the cut that strands nothing stays. A
  positive control with time left builds and keeps both.
  `the_build_deadline_is_a_share_of_the_time_left_and_none_without_a_deadline`
  checks `build_deadline`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — On the production creature, one run produces a full-corpus predicted Δ for **all** eligible synapses and hidden neurons, within the normal 45-minute budget. — evidence: `ockham/src/scan.rs::a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade`, `ockham/src/scan.rs::a_cut_that_strands_its_constant_source_is_predicted_with_cores_cascade`, `ockham/src/scan.rs::a_cut_that_strands_its_target_is_predicted_with_cores_fold`, `ockham/src/scan.rs::core_may_fold_only_the_targets_the_cut_strands` — reviewer: partial — reason: target-stranding cuts are now predicted, but merge-proposal neurons and neurons with no outgoing edge still go to the sampled sweep, and the 45-minute budget has not been measured on the production corpus (it needs a GRQ host and the private corpus). On a synthetic forest of the production shape, the stranding builds are bounded to a quarter of the run budget, so most stranding cuts there stay unmodeled.
- **partial** — Calibration: for every cut the run full-scores, report predicted Δ against scorer Δ. The two should agree to f32 accumulation noise, well under 1e-7. Any larger gap is a bug to fix, not a tolerance to widen. — evidence: `ockham/src/run.rs::a_scan_proposal_goes_straight_to_full_scoring_and_is_calibrated`, `ockham/tests/cli.rs::the_feasibility_scan_estimates_proposes_and_calibrates`, the scan tests now asserting under 1e-7 against the applied candidate (`ockham/src/scan.rs::a_prune_model_matches_the_core_prune_per_record`, `ockham/src/scan.rs::a_cut_that_strands_its_target_is_predicted_with_cores_fold`, `ockham/src/scan.rs::a_duplicate_pair_into_an_if_matches_the_core_prune`) — reviewer: partial — reason: the reporting is delivered and the fixtures agree under 1e-7, but agreement with the production scorer has not been measured. The reviewer also named the run's 1e-4 baseline-gap warning as a widened tolerance; it is now `CALIBRATION_WARN_GAP` (1e-7) in this diff, but the reviewer has not re-checked that change.
- **met** — Back-test against the learnings cache: replay previously full-scored single-synapse cuts and report how well the prediction ranks them. — evidence: `ockham/src/scan.rs` `BackTest` (matched, mean/max gap, AUC), fed from `ockham/src/run.rs` `run_feasibility_scan` — reviewer: met
- **met** — The coverage, throughput and `rate:` / `eta:` lines report the scan, so `full rescan ~Xh` reflects the new path. — evidence: `ockham/src/throughput.rs` `scan_estimated` / `scan:` line; the newly predicted cuts flow in through `predictions` — reviewer: met
- **met** — Unsupported structure fails the run with a clear error. No zero-derivative or other fallback. — evidence: `ockham/src/scan.rs::a_scorer_that_reports_no_cost_fails_loudly`, `ockham/src/scan.rs::a_penalty_core_cannot_compute_fails_with_a_score_error`, `ockham/src/scan.rs::an_unknown_synapse_type_code_is_refused_not_defaulted`, plus the PR #324 tests `a_recurrent_creature_fails_loudly`, `an_unsupported_cost_fails_loudly`, `an_unknown_aggregate_fails_loudly` — reviewer: met
- **unrequested** — `SCAN_FORMAT_VERSION` 3 → 5 and the v3 refusal in `cache_round_trip_and_key_mismatch` — reviewer: unrequested — reason: the reviewer listed none; this is recorded because it follows from the changed routing (persisted-data rule).

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. The reviewer used `CONTRIBUTING.md`, the README safety invariants and `docs/pruning-ownership.md`.

- **violation** — stale PR summary still said target-stranding cuts stay unmodeled — evidence: `docs/archive/pr-summaries/pr-summary-321.md` — reason: fixed in this diff (this rewrite).
- **violation** — the README's fail-loud list omitted the new no-cost refusal — evidence: `README.md:247` — reason: fixed in this diff.
- **violation** — the new fold-refusal rule in `core_after` had no test — evidence: `ockham/src/scan.rs` `rewrites_beyond_the_model` — reason: fixed in this diff (`core_may_fold_only_the_targets_the_cut_strands`).
- **violation** — stale test comment said a stranded source is routed to the sweep — evidence: `ockham/src/scan.rs` — reason: fixed in this diff (an earlier review round).
- **clean** — Persisted format: the cache version was bumped to v5, with a doc note. Pruning ownership: post-cut structure comes from core's `propose` and `compute_score_components`, and `stranded_targets` only routes cuts. No stale comments remain in `ockham/src` or `docs/`. No fallback defaults. The new target-fold, no-cost and unknown-squash tests fail without their code. `an_unknown_synapse_type_code_is_refused_not_defaulted` covers code that already existed. README safety invariants 1, 5, 7 and 8 hold.

## Test Plan

- `cargo test -p neat_ai_ockham < /dev/null` passed every suite (1089 tests, 931 of them lib tests). `cargo clippy -p neat_ai_ockham --all-targets -- -D warnings` and `cargo fmt --check` were also clean. This was on the final tree. `./quality.sh` was not run in this round.
- New tests in `ockham/src/scan.rs`:
  - `a_cut_that_strands_its_target_is_predicted_with_cores_fold` (replaces `a_cut_that_strands_its_target_stays_unmodeled`). Obsolete expectation: the cut is unmodeled. Kept: the sibling cut stays predicted. Added: core's fold of `h_t`, Δerror under 1e-7, and Δcomplexity at 1e-12.
  - `core_may_fold_only_the_targets_the_cut_strands`: only stranded-target folds are accepted. Any other fold, or an `IF` downgrade, is refused.
  - `a_scorer_that_reports_no_cost_fails_loudly`, `a_penalty_core_cannot_compute_fails_with_a_score_error`, `an_unknown_synapse_type_code_is_refused_not_defaulted`.
  - `a_cut_whose_core_build_flattens_an_if_is_unmodeled_not_predicted`: the refused-build path through `scan_feasibility`.
  - `a_stranding_cut_not_built_in_time_is_unmodeled_and_the_rest_are_kept` and `the_build_deadline_is_a_share_of_the_time_left_and_none_without_a_deadline`: the build budget.
  - `a_duplicate_pair_into_an_if_matches_the_core_prune` (earlier round). It is green on the base too.
- Existing tests edited:
  - The source-stranding tests now expect the cut to be predicted, checked against the applied candidate and core's figure.
  - `cache_round_trip_and_key_mismatch` now also refuses a v3 file.
  - The predicted-against-applied Δerror bounds were tightened to 1e-7.

**Not done or not checked:**

- The production timing and the production-scorer calibration (external, above). The stranding builds were measured only on a synthetic forest (above), not on the production creature.
- Within the build budget the builds are not prioritised: which stranding cuts get built depends on thread timing. A cut skipped for time is unmodeled, never mispredicted.
- Merge-proposal neurons and neurons with no outgoing edge are still unmodeled.
- Only a synapse cut into a `TANH` target is tested end to end for target stranding. The following are untested:
  - an ablation that strands a target;
  - a stranded fan-in-1 `MEAN`/`MIN`/`MAX` target;
  - core's in-place constant fold;
  - reuse of a support constant.
- The other refusal arms of `core_after` (the sweep refusing the cut, a different candidate kind, a non-stranded fold, an `IF` downgrade or role restore) are reached only through the predicate test `core_may_fold_only_the_targets_the_cut_strands`; the scan-level test covers the static `IF` flatten.
- No test covers cancel or deadline tripping during the parallel builds. The run tests `a_cancel_during_the_scan_ends_the_run_cancelled_not_failed` and `a_deadline_during_the_scan_ends_the_run_timeout_not_failed` cover the scan as a whole.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
