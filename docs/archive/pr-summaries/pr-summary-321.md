# PR summary — Issue #321: predict source-stranding scan cuts, fail loud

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
  on cancel or at the run deadline.
- **Refusals.** A cut is unmodeled instead when core refuses it, proposes a
  different kind of candidate, folds a neuron, or rewrites an `IF` (a static
  flatten, a restored role or a downgrade). A cut that leaves a hidden
  *target* with no inward edge stays unmodeled, because core folds that target
  into a constant.
- **Fail loud.** An unknown compiled synapse-type code is now a
  `ScanError::Compile`. Previously `SynapseType::from` read it as a default
  role. Magnitude and squash penalty failures, and core failing to score a
  candidate it built, are now a new `ScanError::Score`. They no longer
  default to `0.0` or quietly drop the cut.
- **Cache.** `SCAN_FORMAT_VERSION` is now 4, so v3 caches, which carry the old
  routing, are not read.
- **Duplicate from→to pairs** into an `IF` are checked against core's prune.
  The scan already matched it, so no change was needed.

Part of #321. Two things can only be measured on the private production corpus
on a GRQ host: the 45-minute budget, and the observed sub-1e-7 calibration.

## Spec

### Intent and Rationale

- Source-stranding cuts were the largest class of scan-eligible visits still
  sent back to the slow sampled sweep. Core's cleanup is the only owner of what
  a cascade removes, so the scan reads core's built candidate rather than
  copying the cleanup rules.
- The Δerror still comes from the scan's exact propagation. Dead structure
  feeds no output, so the propagated Δerror is already the applied cut's.

### Essential Design Decisions

- **Complexity from core, error from the propagator.** Only a source-only
  cascade takes core's components. Target stranding stays unmodeled, because
  core rewrites the target's behaviour (a fold into a constant), and the
  propagator does not model that.
- **Refuse rather than guess.** If core's candidate does any rewrite the
  propagator does not model (fold, static `IF`, restored `IF` role,
  downgrade), the cut is routed to `cascade_unmodeled`. A core error on a
  candidate it built ends the scan.
- **Cache key bumped, not converted.** The persisted v3 shape is unchanged,
  but its routing is stale. Bumping to v4 forces a live rescan rather than
  reading old routing as new.
- **A scorer that reports no cost is still read as `MSE`**, as in PR #324.
  This is left as it was; see criterion 5.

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

## Evidence

Backend/CLI change; no UI files.

```mermaid
flowchart LR
    C[cut] --> T{strands a target?}
    T -->|yes| U[unmodeled + cascade_unmodeled]
    T -->|no| S{strands a source?}
    S -->|no| D[direct structural delta]
    S -->|yes| P[core builds candidate in parallel]
    P -->|refused / IF rewrite / fold| U
    P -->|built| K[core's post-cut components]
    D --> E[exact propagated Δerror + Δcomplexity]
    K --> E
```

- `ockham/src/scan.rs::a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade`
  was observed failing on the old routing. Its first assertion panicked with
  `unmodeled = ["synapse␟input-0␟h_src", "synapse␟h_src␟output-0"]`. It passes
  now, with Δerror matching the applied candidate (1e-5) and Δcomplexity
  matching core's figure (1e-12).

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **partial** — On the production creature, one run produces a full-corpus predicted Δ for **all** eligible synapses and hidden neurons, within the normal 45-minute budget. — evidence: `ockham/src/scan.rs::a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade`, `ockham/src/scan.rs::a_cut_that_strands_its_constant_source_is_predicted_with_cores_cascade`, `ockham/src/scan.rs::a_cut_that_strands_its_target_stays_unmodeled` — reviewer: partial — reason: external: the 45-minute timing must be measured on a GRQ host by running Ockham (scan on by default) against `samples/GRQ-23-ockham.json` and the private corpus, then reading the `scan:` log line and the journal `scan` record. That run now includes the per-cut core builds for source-stranding cuts. Target-stranding cuts, merge-proposal neurons and neurons with no outgoing edge remain unmodeled.
- **partial** — Calibration: for every cut the run full-scores, report predicted Δ against scorer Δ. The two should agree to f32 accumulation noise, well under 1e-7. Any larger gap is a bug to fix, not a tolerance to widen. — evidence: `ockham/src/run.rs::a_scan_proposal_goes_straight_to_full_scoring_and_is_calibrated`, `ockham/tests/cli.rs::the_feasibility_scan_estimates_proposes_and_calibrates`, `ockham/src/scan.rs::a_duplicate_pair_into_an_if_matches_the_core_prune` — reviewer: met — reason: the reporting is delivered (the reviewer's "met"). The sub-1e-7 agreement itself is external: it must be read from `scan-calibration.jsonl` after a production run, because the in-repo tests use scripted scorers and compare Δerror at 1e-5.
- **met** — Back-test against the learnings cache: replay previously full-scored single-synapse cuts and report how well the prediction ranks them. — evidence: `ockham/src/scan.rs` `BackTest` (matched, mean/max gap, AUC), fed from `ockham/src/run.rs` `run_feasibility_scan` — reviewer: met
- **met** — The coverage, throughput and `rate:` / `eta:` lines report the scan, so `full rescan ~Xh` reflects the new path. — evidence: `ockham/src/throughput.rs` `scan_estimated` / `scan:` line; the newly predicted cuts flow in through `predictions` — reviewer: met
- **partial** — Unsupported structure fails the run with a clear error. No zero-derivative or other fallback. — evidence: `ockham/src/scan.rs` `synapse_type_of` (`ScanError::Compile`), `penalty_of` / `core_squash_penalty` / `core_after` (`ScanError::Score`), plus the PR #324 tests `a_recurrent_creature_fails_loudly`, `an_unsupported_cost_fails_loudly`, `an_unknown_aggregate_fails_loudly` — reviewer: partial — reason: the reviewer's `core_after` `.ok()` finding is fixed in this diff. Two gaps remain. First, a scorer that reports no cost name is still read as MSE. Second, the new unknown-type and score-failure errors have no test, because core's compiler and validator refuse those inputs before the scan sees them. Its third point, a zero growth cost when the unit penalty is 0, applies only to a creature with no hidden neurons or synapses, which leaves nothing to cut.
- **unrequested** — `SCAN_FORMAT_VERSION` 3 → 4 and the v3 refusal in `cache_round_trip_and_key_mismatch` — reviewer: unrequested — reason: the reviewer listed none; this is recorded because it follows from the changed routing (persisted-data rule).

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

The repository has no `CODING-STANDARDS.md`. The reviewer used `CONTRIBUTING.md`, the README safety invariants and `docs/pruning-ownership.md`.

- **violation** — stale test comment said a stranded source is routed to the sweep — evidence: `ockham/src/scan.rs` — reason: fixed in this diff (the comment now says the second edge keeps the cut a direct prediction).
- **clean** — README safety invariants 1, 5, 7 and 8. The fail-loud README prose matches the code. Cache versioning has a refusal test. `docs/pruning-ownership.md` holds: post-cut structure is read from core's candidate, never re-implemented. Parallel results are applied in build order. No workflow, pin or hidden-file change. Each edited test still fails without its code: the flipped strand tests and the v3 cache refusal. No document declares a review-only rule.

## Test Plan

- `./quality.sh < /dev/null` on head `37f805f`: passed ("All quality checks passed!").
- `cargo test -p neat_ai_ockham --lib` (924 tests) passed after the first commit, and the `run::` filter (140 tests) passed after the review fixes. Both runs were by the executor, before the gate.
- New tests in `ockham/src/scan.rs`:
  - `a_cut_that_strands_its_target_stays_unmodeled`: the target-stranding cut is in both `unmodeled` and `cascade_unmodeled`. It also includes a sibling cut that is still predicted, so the test can tell the two cases apart.
  - `a_duplicate_pair_into_an_if_matches_the_core_prune`: an `IF` fed by one source as both `condition` and `positive`. The prediction matches the applied candidate at 1e-5. It is expected green on the base too, because it pins behaviour the base already had.
- Existing tests edited:
  - `a_cut_that_strands_its_hidden_source_is_unmodeled_not_predicted` → `a_cut_that_strands_its_hidden_source_is_predicted_with_cores_cascade`, and likewise the constant-source test.
    - Obsolete expectation: the cut is unmodeled. The remaining partial reason on criterion 1 named cascading cuts as the gap to close.
    - Kept: the assertion that core's applied prune really removes the stranded neuron.
    - Added: Δerror against the applied candidate, and Δcomplexity against core's figure.
    - The old "unmodeled + cascade" assertions now live in `a_cut_that_strands_its_target_stays_unmodeled`.
  - `cache_round_trip_and_key_mismatch`: now also refuses a v3 file.
  - One comment in an unrelated scan test was reworded; its assertions are unchanged.

**Not done or not checked:**

- The production timing and calibration (external, above). The cost of the per-cut core builds on the 10,610-neuron creature has not been measured.
- No test reaches the refused-build path of `core_after`. No small fixture was found where core proposes a different kind for a source-stranding cut, or rewrites an `IF` in that case.
- No test covers cancel or deadline tripping during the parallel builds. The existing run tests `a_cancel_during_the_scan_ends_the_run_cancelled_not_failed` and `a_deadline_during_the_scan_ends_the_run_timeout_not_failed` cover the scan as a whole.
- A scorer that reports no cost name is still read as MSE.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
