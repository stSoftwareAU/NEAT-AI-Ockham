## Summary

Before the prune search, Ockham now finds every `IF` whose condition sum keeps one sign on the whole training corpus, and drops the untaken branch through NEAT-AI-core's sweep `flatten_corpus_decided_ifs`. The sweep shipped in core v0.30.1 (NEAT-AI-core#898), and the neat-core pin moves from `v0.28.0` to `v0.30.1`. The step runs inside the exact-cleanup pre-pass, so the sweep never screens or scores a synapse that the forward pass cannot read on this corpus. Closes #302.

## Spec

### Intent and Rationale

- Core's cleanup treats an observation as varying, so it kept the dead branch of an `IF` whose condition reads an input that keeps one sign on the corpus. Only Ockham holds the corpus, so Ockham supplies the proof and core does the flatten. Ockham reimplements none of it, and `fixed_activation` is unchanged.
- The step sits in the existing exact-cleanup pre-pass (`run.rs::exact_cleanup_pre_pass`). That way the result goes through the pre-pass's existing checks: validation, the growth guard, and adoption only when the full score is not lower. It is also reported in `exact-cleanup.json` and the journal like any other rule, under `corpusDecidedIf`.

### Essential Design Decisions

- **The proof covers every record.** `corpus_if::decide_corpus_ifs` streams the corpus through `compile_creature` and stops early once no `IF` can still be decided; it then returns no rewrites. A branch is decided only when every record agrees and the scan streamed all `corpus.record_count` records; a full scan with a different count is an error. An empty corpus proves nothing.
- **Rounding margin.** Each record's sum is computed in f64. A sign counts only when `|sum| > (n + 2) · f32::EPSILON · Σ|term|`, which bounds the f32 rounding error of the forward pass's sum, in any summation order. That relative bound holds only while every `f32` product is normal and no `f32` partial sum can overflow, so `record_branch` also forms each product in `f32` as the forward pass does (`activation * weight`) and leaves the record undecided when that product is not finite, when it is zero or subnormal while the f64 product is non-zero, or when `Σ|term|` exceeds `f32::MAX`. A sum that is exactly zero, with every term zero, takes the negative arm, as the forward pass does. A sum inside the margin, or any term that is not finite, leaves that `IF` undecided.
- **Fail closed on back edges.** An `IF` is decided only when every `condition` source is an input or a neuron placed earlier in the creature, so it is read on the current tick.
- **A refused proof fails the run.** If core refuses the proof (`CorpusIfError`), the run fails with `CleanupError::CorpusIf`, because a refused proof is an Ockham bug and must not be skipped silently. If the flatten would grow the structure, the canonical result is kept and the reason goes into `rejected`. `splice_identity` is `false`, so a flattened `IF` stays as the `IDENTITY` sum of its live branch.
- **The flatten's removed edges come from core.** `canonical::flatten_corpus_decided` labels `corpusDecidedIf` each incumbent synapse the canonical creature still had when either endpoint is in core's `CleanupOutcome::removed_neurons` (its edges go with it, even when core had retyped the edge before a later decided `IF` made the neuron dead, so its recorded role differs from the incumbent's), or when its `(from, to, role)` is in core's own `CleanupOutcome::removed_synapses` (an untyped edge is the positive role, as core reads it at an `IF`). Ockham restates no rule for which edges into a decided `IF` survive, so a kept edge that core retypes is not listed, and when one source feeds both arms the dropped edge is listed and the surviving one is not. The tally's `synapses_removed` is the net synapse count of the flatten step (synapses after it minus before it), so it can differ from the number of `corpusDecidedIf` entries: it can be lower when core adds a support edge, and higher when the flatten removes an edge that canonicalisation created (for example an identity-chain fold's rewired edge), because the incumbent never had that edge and so no entry is listed for it. The entries are the incumbent's own edges that core removed. An edge that canonicalisation had already removed keeps the canonical report's rule even when the flatten later removes its endpoint.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5ca239b48020 — since 2026-12-04T00:22:17Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- An earlier run deferred this issue on NEAT-AI-core#898. That issue closed at 2026-12-04T21:18Z through NEAT-AI-core PR #907 (merge `d5f2394`), which was released as v0.30.1.
- The pin bump from v0.28.0 to v0.30.1 needed no Ockham API changes, but it changes existing pre-pass behaviour. It also brings NEAT-AI-core#864 (v0.30.0, a breaking change: Safe compaction can now remove an input-fed relay it kept before). `canonicalise` calls Safe compaction, so the exact-cleanup pre-pass now folds an input-fed `IDENTITY` relay whose inbound weight is exactly ±1 with a ±0 bias (under core's admission rules), where at v0.28.0 it kept every input-fed relay. Input-fed relays with any other weight are still kept. The existing fixtures use weights 2.0 and 0.5, so their assertions are unchanged; the comments that said core never folds an input-fed relay (`ockham/src/canonical.rs` `an_identity_chain_folds_the_relay_core_allows` and `a_relay_behind_a_listed_identity_source_folds_to_a_fixed_point`, `ockham/src/run.rs` the tagged identity-chain tests, `ockham/examples/exact_cleanup_bench.rs`) and the README's benchmark paragraph now state the ±1 / ±0 exception.

## Evidence

Backend and library only; no UI is affected.

```mermaid
flowchart LR
    A[incumbent] --> B[canonicalise: core compact_creature]
    B --> C[decide_corpus_ifs: stream the corpus, prove IF condition signs, stop early once none can be decided]
    C --> D[flatten_corpus_decided: core flatten_corpus_decided_ifs]
    D --> E{full score not lower?}
    E -- yes --> F[adopted incumbent → prune search]
    E -- no --> G[original kept, reason in exact-cleanup.json]
```

- `ockham/src/run.rs::the_exact_pre_pass_drops_the_branch_the_corpus_proves_untaken`: a corpus whose `input-0` is always positive. After the pre-pass, the incumbent in `best.json` has lost `h_neg`, and no `condition` or `negative` edge into the `IF` remains. With `exact_cleanup: false`, the `h_neg → m` edge is still there (positive control).
- Issue numbers cited: #302 "Drop corpus-constant IF branches before the prune search"; NEAT-AI-core#898 "Flatten an IF whose condition never changes sign on the corpus".

## Test Plan

- Red first: before the implementation, the new tests failed to compile (`E0425: cannot find type StaticIfRewrite` in `corpus_if`, and `CORPUS_IF_RULE` not found in `canonical`).
- Red first: with the `f32` underflow / overflow guards in `record_branch` disabled, the three new `corpus_if` tests failed (3 failed, 7 passed). `one_source_feeding_both_arms_reports_the_dropped_edge_not_the_surviving_one` failed against the previous role-clearing diff (`dropped untyped edge missing: [("input-0", "m", 1.0)]`) and passes on core's removed-edge record.
- Added in `ockham/src/corpus_if.rs`:
  - `a_condition_that_is_always_positive_decides_the_positive_branch`
  - `a_condition_that_is_always_negative_decides_the_negative_branch`
  - `a_condition_that_changes_sign_decides_nothing`
  - `an_exactly_zero_condition_takes_the_negative_arm`
  - `a_sum_too_close_to_zero_to_prove_is_left_undecided`
  - `a_product_that_underflows_in_f32_is_left_undecided` (1e-23 × 1e-23 is 0 in `f32`, so the forward pass takes the negative arm; includes a control with a normal product that is decided)
  - `a_product_that_overflows_in_f32_is_left_undecided` (1e30 × 1e30 is infinite in `f32`)
  - `a_sum_that_overflows_in_f32_is_left_undecided` (finite products whose `f32` partial sum overflows; the f64 sum is negative)
  - `a_condition_read_from_a_later_neuron_is_never_decided`, which includes a control: the same source placed earlier is decided
  - `an_empty_corpus_proves_nothing`
- Added in `ockham/src/canonical.rs`:
  - `flattening_a_corpus_decided_if_drops_the_untaken_branch_and_reports_it`, which checks output parity, the `corpusDecidedIf` tally, the removed neuron and synapse attribution, that the surviving `h_pos → m` edge is not listed as removed, and that the number of `corpusDecidedIf` entries in `removed_synapses` equals the tally's `synapses_removed`
  - `one_source_feeding_both_arms_reports_the_dropped_edge_not_the_surviving_one`: one neuron feeds an `IF` through an untyped (positive) edge of weight 2.0 and a `negative` edge of weight 3.0, with the negative branch decided; the dropped untyped edge is listed under `corpusDecidedIf` with its weight, the surviving edge is not, and the count equals the tally's `synapses_removed` (2)
  - `flattening_with_no_decided_if_returns_the_canonical_result_unchanged`
  - `a_claim_core_refuses_is_an_error_naming_the_neuron`
  - `an_edge_canonicalisation_removed_keeps_its_rule_when_the_flatten_removes_its_neuron`: a zero-weight `input-0 → h_neg` edge is removed by canonicalisation, then `h_neg` is removed by the flatten; the edge keeps its canonical rule and the `corpusDecidedIf` count equals the tally's `synapses_removed`
  - `an_edge_retyped_by_one_flatten_then_removed_with_its_neuron_is_still_reported`: two decided `IF`s (hidden `m` Negative, output `output-0` Positive). Core clears the surviving `input-1 → m` negative edge to the standard role, then removes `m` as dead once `output-0` stops reading it, recording the edge under a role the incumbent's edge never had. The original negative edge (weight 3.0) is listed under `corpusDecidedIf` with the other four removals, the surviving `input-1 → output-0` edge is not, and the five entries equal the tally's `synapses_removed` (5)
- Added in `ockham/src/run.rs`: `the_exact_pre_pass_drops_the_branch_the_corpus_proves_untaken`.
- No existing test assertion was edited or removed; only the comments and one assertion message about input-fed relays were reworded for core #864.
- `./quality.sh < /dev/null` passed with exit 0 ("All quality checks passed!"). Doc-comment and README wording edits came after that run. `cargo fmt --check` and `markdownlint-cli2 README.md` passed after them.
- Review fix (edge attribution): `canonical::flatten_corpus_decided` labels removed edges from core's `CleanupOutcome::removed_synapses`; the new `canonical` tests cover it. The multi-`IF` cascade fix was checked with `cargo test --lib canonical` (28 passed), `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `markdownlint-cli2`.
- Red first: `an_edge_retyped_by_one_flatten_then_removed_with_its_neuron_is_still_reported` failed with the endpoint check disabled (`("input-1", "m", 3.0) missing`) and passes with it.
- On the head after the review fix: `cargo test` in `ockham/` passed (lib: 794 passed, 0 failed; every other test binary passed), and `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` passed. `./quality.sh` and `markdownlint-cli2` were not re-run in this pass; the worker re-runs the quality gate.
- Not checked: a run against the production creature and its 2,309,422-record corpus. The proof is exact only for the forward pass Ockham runs (`compile_creature`). If the scorer's forward pass differs, for example on GPU, the score guard is the backstop.
