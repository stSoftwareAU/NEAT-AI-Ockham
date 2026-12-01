# PR summary — Issue #295

## Summary

PR #297 moved the exact cleanup pre-pass onto NEAT-AI-core's `compact_creature`. This PR finishes the issue: the identity collapse, the correlated merge and the constant substitution no longer run their own structural cleanup.

`ablation::cleanup_cascade` and `substitute::cascade_dead_sources` are deleted, and with them every helper only they used and the `BiasCompensation` type, which nothing produced any more. All three strategies now call one adapter, `ablation::core_cleanup`, after their own rewrite. The adapter calls core's `cleanup_creature_with` and maps what core removed into Ockham's existing `RemovedNeuron` records.

Candidate selection and the strategy rewrites themselves stay in Ockham: which IDENTITY neuron to collapse, the merge's fitted relation, and the substitution's mean constant. Closes #295.

## Spec

### Intent and Rationale

- Core's `cleanup_creature_with` is the canonical cleanup that `prune::prune_hidden_neuron` / `prune_edge` already reach through core's `prune_neuron` / `prune_synapse`. Routing the other three strategies through it leaves one cleanup implementation in the family instead of two.
- The adapter does only what core does not: it turns core's outcome into the `RemovedNeuron` records that the merge and substitution reports, telemetry and journal already carry. The record shape is unchanged.

### Essential Design Decisions

- `IfRepair::Rewrite` is the same policy both core pruning entry points use, so an `IF` left short of a role is rewritten exactly rather than flattened.
- `splice_identity: false`: cleanup never collapses an IDENTITY neuron the strategy did not choose, so candidate selection stays Ockham's.
- Record mapping:
  - `removed_neurons` → reason `no-outgoing`, typed from the creature before the call. A uuid not found there is a loud error, never a default type.
  - `folded_neurons` → reason `no-incoming`, type `hidden`.
  - `merged_constants` → the new reason `constant-merge`, type `constant`.
- A creature core refuses becomes the calling strategy's existing `Invalid` skip (`CollapseSkip`, `MergeSkip`, `SubstitutionSkip`), and its text carries core's message. The cost guards and `validate_creature` after cleanup are unchanged.

### Undiscoverable Facts

- Core folds a hidden neuron with nothing to sum into the **weights** of bias-1 support constants, not into target biases. A merge's `bias_updates` therefore now holds only the merge's own `w × offset` compensation, and a substituted constant comes back at bias 1 with the mean moved into its outward weights. The value `mean × weight` that reaches each target is the same.
- Core goes further than the old cascade in two exact ways. Where the substituted constant is an `IF`'s condition, core resolves that `IF` into `IDENTITY` over the branch the mean selects. And it repairs an `IF` short of a role, where the old path refused it.
- `AblationSkip` (public, re-exported) now has no producer in Ockham. Its mapping is kept.

## Evidence

Backend/CLI change; no UI files touched.

```mermaid
flowchart LR
    S["strategy rewrite (Ockham):<br/>collapse / merge / substitute"] --> A["ablation::core_cleanup"]
    A --> C["neat_core::cleanup_creature_with<br/>IfRepair::Rewrite, no splice"]
    C -->|Ok| R["RemovedNeuron records<br/>no-outgoing / no-incoming / constant-merge"]
    C -->|Err| E["strategy's Invalid skip"]
    R --> G["cost guard + validate_creature (unchanged)"]
```

## Test Plan

- `./quality.sh < /dev/null` passed on the final head: 932 tests passed, 0 failed ("All quality checks passed!"). `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check` are clean.
- New adapter tests in `ockham/src/ablation.rs`, all calling `core_cleanup` on real creatures:
  - `core_cleanup_strips_a_chain_that_reaches_no_output`: `no-outgoing` records with the correct types; the kept structure survives.
  - `core_cleanup_folds_a_hidden_neuron_left_with_nothing_to_sum`: a `no-incoming` record; the hidden count drops; compiled outputs are unchanged.
  - `core_cleanup_records_surplus_constants_core_merges`: the fixture has four constants. At least one `constant-merge` record is written, each such uuid is gone, at most three constants remain, and the output is `x + 1` on four inputs.
  - `core_cleanup_fails_loud_on_a_creature_core_refuses`: the error names the offending uuid, and `working` is unchanged.
- Removed tests: `the_cascade_strips_a_chain_that_reaches_no_output`, `the_cascade_folds_a_hidden_neuron_left_with_nothing_to_sum` and `the_cascade_fails_closed_on_structure_a_bias_cannot_absorb`. The code they tested is deleted. The first two behaviours are covered by the new tests above. The third tested refusals that core no longer makes: core folds into support constants and handles typed and aggregate structure exactly.
- Edited tests in `ockham/src/substitute.rs`:
  - `a_typed_edge_the_prune_removes_can_substitute_a_constant_instead`: the assertions that `h_cond` stays as a constant with bias 0.5 and keeps its `condition` edge are obsolete, because core now resolves that `IF` exactly. They are replaced with a behaviour check: the candidate's output equals the positive branch, i.e. the input, on inputs including -2.0 and -0.5. Those negative inputs are where the incumbent takes the negative branch, so the check tells the two apart. It also checks that `h_cond` is recorded as removed. Still asserted unchanged: the prune part, candidate validation, the untouched incumbent, the removed incoming half, and the hidden count dropping.
  - `a_candidate_that_fails_validation_is_reported_not_emitted`: the old fixture (an `IF` short of its `positive` role) is now repaired by core. The fixture is now a synapse from a uuid no neuron carries. It keeps both existing asserts (`SubstitutionSkip::Invalid`, `BlockedReason::ValidationFailed`) and adds one that the error names `ghost`.
- Every other existing collapse, merge, substitution and `ockham/tests/prunable_topology.rs` test passed unchanged. That includes the `merge:no-outgoing` and `substitute:no-outgoing` reason checks.
- Docs updated to match: `docs/pruning-ownership.md`, `docs/blocked-reasons.md`, and the module docs of `ablation.rs` and `substitute.rs`. `cargo test --test pruning_ownership` passed (10 passed).
- `cargo run --release --example correlated_merge_bench` (`ockham/examples/correlated_merge_bench.rs`) ran to completion on the head. Of the 860 merge proposals, 9% were confirmed by the full judge, removing 40 neurons and 280 synapses. That matches the fixture's 40 exact twin pairs. Timings were indicative only, taken on a shared host running other jobs.
- Not done: the bench was not run on the base branch, so there is no before/after comparison. No collapse or substitution bench exists in `ockham/examples/`; the exact-cleanup bench was run in #297. Remaining risk: where core refuses a creature (for example one with a dangling synapse), these three strategies now skip it. The old cascade might have emitted a candidate there.
