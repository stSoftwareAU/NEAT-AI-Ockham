# PR summary — Issue #295

## Summary

The exact cleanup pre-pass now uses NEAT-AI-core's shared compaction engine instead of Ockham's own rewrite rules. `family-pins.sh` moved the neat-core pin to the released `v0.27.1`, which ships `compact_creature` (NEAT-AI-core#779).

`ockham/src/canonical.rs` is now a thin adapter. It calls core's Safe-mode `compact_creature` until core reports a no-op and maps core's steps into the unchanged `exact-cleanup.json` report shape. Ockham's own rules (`dead-structure`, `constant-fold`, `zero-weight-synapse`, `identity-collapse`) and the `ExactRule` enum are deleted.

`ockham/src/run.rs` now scores the original and the compacted creature before adopting the result. The original is kept if the compacted score is lower by any amount, including a drop caused only by rounding, or if the compacted creature fails to score.

The duplicated cascade cleanup used by IDENTITY collapse, correlated merge and constant substitution (`ablation::cleanup_cascade`) still runs in Ockham; see Acceptance Criteria. Part of #295.

## Spec

### Intent and Rationale

- Core now owns the one canonical compaction engine. Ockham keeps only the adapter (fixed-point loop, report mapping) and its adoption guards, so there is no second copy of the exact rules to drift.
- Core's rewrites change the order of f32 arithmetic, so "exact" holds only up to rounding. The score comparison is what proves the compacted creature is no worse before it replaces the incumbent.

### Essential Design Decisions

- `feedback_loop: true` is passed to core. This is the conservative setting: backward synapses are kept and the COMPLEMENT bypass stays guarded. It is an assumption, because the issue does not say which training flag Ockham's scorer implies.
- Adoption needs three things: the result validates, its growth units do not rise, and its full score is `>=` the original's. A tie adopts the compacted creature. Any failure calls `CleanupReport::retain_original`, which sets `changed: false`, records the reason in `rejected` and writes no journal record. Scoring the original failing still fails the run, as before.
- The adapter takes each removed neuron's type from the supplied creature, not from the creature handed to the current core call. Core can retype a hidden neuron to `constant` in one call (zero-weight prune and cleanup) and fold it in the next; reading the type from the supplied creature means it is still counted as a hidden neuron, so the per-rule `growthUnitsSaved` adds up to the report total and `removedNeurons[].neuronType` stays `hidden`.
- The JSON field names are unchanged, but `rule` values are now core's `CompactRule::name()` strings (camelCase, e.g. `identityChainFold`). `collapseSkips` is kept for schema stability but is always empty. A removed synapse whose removal core does not attribute carries `unattributed`. `ExactRule` was removed from the public re-exports and the `rule` fields are now `String`.
- The pre-pass costs one extra full score, and only when compaction changed something: the original and the compacted creature are each scored once. The baseline of whichever creature is kept is reused, so `establish_baseline` never runs a third time.

### Undiscoverable Facts

- Core's identity-chain fold never folds a relay fed directly by an observation input. The pre-pass therefore removes less on `input → IDENTITY → output` shapes than Ockham's own `identity-collapse` did. The re-run bench shows every input-fed `ident` relay kept and every zero-weight branch removed.
- NEAT-AI-core#779 closed on 2026-12-01. `v0.27.0` and `v0.27.1` are its releases.

## Evidence

Backend/CLI change; no UI files touched.

```mermaid
flowchart TD
    A[incumbent] --> B["canonicalise: core compact_creature Safe, repeated until NoOp"]
    B -->|no change| C[score original once, keep it]
    B -->|changed, valid, growth not up| D[score original + compacted]
    B -->|invalid or growth up| R[retain_original: reason in rejected]
    D -->|compacted >= original| E[adopt compacted, journal exactCleanup]
    D -->|compacted lower, or scoring it failed| R
    R --> F[keep original baseline]
```

Bench (`cargo run --release --example exact_cleanup_bench`; timings are indicative, from a shared host running other jobs in parallel):

```text
   live   ident    zero |   hidden↓    growth↓  pass ms |  screen+full        saved
     50      25      25 |        25       30.0      4.3 |         2625         609×
    200     100     100 |       100      120.0     20.0 |        10500         526×
   1000     250     250 |       250      300.0    131.4 |        26250         200×
   2000     500     500 |       500      600.0    341.2 |        52500         154×
```

## Acceptance Criteria

- **missing** — "Replace ... duplicated collapse/cascade structural logic with shared core API/primitives" — reason: `ablation::cleanup_cascade` (`ockham/src/ablation.rs`, called from `collapse.rs` and `merge.rs`) still runs in Ockham. It folds a dead constant into downstream biases and records a `BiasCompensation` that ablation transform records, telemetry and replay read. Core's `cleanup_creature` instead folds into constant support and rescales or merges constants, and reports no per-neuron bias compensation. Swapping it in this cutover would change the telemetry and replay the issue says to preserve, so it is left for a later run.
- **missing** — "route equivalent structural cleanup through core, no duplicated compaction rules" (correlated merge / constant substitution) — reason: the same `cleanup_cascade` dependency as above. The proposal selection stays in Ockham as the issue asks, but their structural cleanup is not yet routed through core.

## Test Plan

- `./quality.sh < /dev/null` on the head before the review-fix commit: passed ("All quality checks passed!"; 918 tests passed, 0 failed). After the review fix, `cargo test --lib canonical` passed (10 passed, 0 failed); the worker re-runs the full quality gate on the final head.
- New adapter tests in `ockham/src/canonical.rs`:
  - `an_identity_chain_folds_the_relay_core_allows`
  - `a_relay_behind_a_listed_identity_source_folds_to_a_fixed_point`: needs more than one core call, so it shows the fixed-point loop is needed.
  - `an_already_canonical_creature_is_unchanged`: also asserts `rejected` is empty and `summary()` contains "already canonical", as the base test did.
  - `an_invalid_incumbent_is_refused`: also asserts the error text contains "before cleanup", as the base test did.
  - `a_hidden_neuron_retyped_to_constant_before_folding_is_reported_as_hidden`: fixture `input-0 →(0.0) h_const(TANH) →(2.0) output-0` plus `input-0 →(1.0) output-0`. Asserts the removed neuron is typed `hidden`, the per-rule `growth_units_saved` sums to the report total, and per-rule `neurons_removed` sums to `removed_neurons.len()`. Red-checked: with the type map built from the per-call creature it fails (`left: "constant"`, `right: "hidden"`).
  - `retain_original_resets_the_report_and_records_why`
  - `the_report_is_deterministic`
  - `the_report_round_trips_through_json_with_camel_case_fields`
- Ockham's own rule tests in `canonical.rs` (zero-weight, typed-synapse, aggregate-target and last-output-inbound cases, and output-equivalence checks) were deleted with the rules they pinned. Core's own test suite now covers those rule semantics. In Ockham, the score guard is what catches a behaviour change.
- New tests for the score guard in `ockham/src/run.rs`:
  - `a_compacted_creature_that_scores_lower_is_not_adopted`: a lower score keeps the original, `changed: false`, the reason is in `rejected`, `best.json` keeps 3 neurons and no journal record is written.
  - `a_compacted_creature_that_scores_higher_is_adopted`: the allowed control.
  - `a_compacted_creature_that_fails_to_score_keeps_the_original`
- Edited tests in `ockham/src/run.rs`:
  - `the_exact_pre_pass_removes_provable_structure_before_the_first_screen`: hidden after is now 1 (was 0), and `best.json` keeps `h1` with its tags. Core does not fold an input-fed relay, which is a behaviour core owns. Still asserted: the report is filed and equals the returned one, `exactCleanup` is the first journal record, removed neurons' tags are dropped, and the source file is untouched.
  - `the_exact_pre_pass_spends_no_scorer_call_per_rewrite` is renamed `the_exact_pre_pass_costs_one_comparison_score_not_one_per_rewrite`. It now asserts `with == without + 1`, because the issue requires comparing scores before adopting. It uses the new `tagged_relay_chain` fixture and checks that at least 2 rewrites were applied, so it can tell "one score per rewrite" from "one per pass".
  - `an_already_canonical_incumbent_reports_and_changes_nothing` now also asserts that no extra scorer call is made.
  - `coverage_and_learnings_describe_the_canonicalised_creature`: the fixture is rebuilt so that core can still fold a relay (`h_pass`). The counts changed to match (hidden 2, candidates 7).
- Not done: the README's generic "Exact cleanup" section (L438–465) and the `report.rs` test fixtures that still use the old kebab-case rule names as plain journal strings were read but not changed. Remaining risk: the pre-pass now removes less than before on input-fed IDENTITY relays.
