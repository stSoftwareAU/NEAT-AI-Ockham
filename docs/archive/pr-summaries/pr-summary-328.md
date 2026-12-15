# PR summary — Issue #328: leave frozen neurons and synapses in place

## Summary

NEAT-AI-core v0.43.0 is already pinned here. It round-trips `frozen` and
refuses every rewrite Ockham calls that would break a frozen mark. This PR makes
Ockham honour those marks itself:

- **Round trip.** `creatures_equivalent`, the check `validate_creature` runs on
  every load, candidate and adoption, now compares `frozen` on every neuron and
  synapse. A write that drops a mark is refused.
- **Acceptance gate.** The new `incumbent::guard_frozen(before, after)` calls
  core's `check_frozen_topology`. It also enforces Ockham's own no-refit rule:
  a frozen neuron's bias must be bit-identical. `apply_local_win` runs the gate
  before anything is journalled or published to `best.json`, and a breach there
  fails the run loudly. `exact_cleanup_pre_pass` runs it before the compacted
  creature is scored for adoption. A breach there discards the compacted
  creature: the original is kept, the breach is named in `exact-cleanup.json`'s
  `rejected` list, and the run carries on to the sweep. Real core does produce
  such a breach: `simplifyLargeWeights` rescales a frozen ABSOLUTE neuron's
  bias, and core's `check_frozen_topology` does not compare biases.
- **Corpus-decided IFs.** Core refuses a whole `flatten_corpus_decided_ifs`
  batch if any one IF in it would break frozen topology. Before this change,
  that error aborted the whole run. Now each refused IF is left in place and
  named in `exact-cleanup.json`'s `rejected` list, and the other decided IFs are
  still flattened.
- **Blocked code.** Core's frozen refusals were filed as `other` or
  `validation-failed`. They now go under a new `frozen` code. This covers prune
  (`PruneError::Frozen`, `FrozenSynapse`, `FrozenTopology`,
  `Cleanup(FrozenTopology)`), collapse, merge, substitution, and the
  `core_cleanup` adapter. `blockedByReason` gains a `frozen` key.

Closes #328.

## Spec

### Intent and Rationale

- Core's `check_frozen_topology` owns the frozen rule (NEAT-AI-core#964).
  Ockham calls it rather than restating it. Core already guards every rewrite
  entry point Ockham uses: the prune engine, `collapse_identity_target`,
  `merge_affine_target`, `substitute_constant_target`, `cleanup_creature_with`,
  `flatten_corpus_decided_ifs`, `prune_zero_weight_synapses` and
  `compact_creature`. So Ockham's remaining job was to keep the marks on write,
  add its own last gate, and treat a frozen refusal as "leave in place".
- A frozen IF used to abort the whole run, which was the one place Ockham could
  not carry on around frozen structure. Retrying per IF means "a rejection of
  one must not drop another".

### Essential Design Decisions

- **No refit lever.** The issue allows a frozen weight or bias to change only
  through an explicit refit. Ockham is a pruner and offers no refit, so it
  never changes a frozen weight or bias. `guard_frozen` enforces this for bias,
  because core's `check_frozen_topology` compares frozen synapse weights but not
  neuron biases. That bias check is Ockham's own rule, not a copy of core's.
- A frozen corpus-IF refusal costs at most n+2 core calls, and only on the
  frozen path. If the kept set is still refused as a whole, Ockham keeps the
  canonical result and records the refusal.
- `frozen` is a permanent blocked code, not a missing mechanism. The visit stays
  blocked for as long as the creature carries the mark. `blocked.rs` and
  `docs/blocked-reasons.md` name this as the one exception to "blocked never
  means not prunable forever".
- `PruneError` is not `#[non_exhaustive]`, so `reason_for` lost its catch-all.
  A new core variant now fails to compile until it is mapped.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@e539f1ee1c49 — since
  2026-12-12T23:22:33Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The earlier deferral named stSoftwareAU/NEAT-AI-core#964. It closed on
  2026-12-15, and its PR #966 is merged. Ockham's existing `neat-core` pin
  (`v0.43.0`) already carries `frozen`, `check_frozen_topology` and the typed
  frozen errors, so no dependency bump was needed.
- Core does not check a frozen neuron's bias. That gap belongs to
  NEAT-AI-core. Ockham's `guard_frozen` covers it for Ockham's own writes.
- Core's safe compaction rule `simplifyLargeWeights` rescales a hidden neuron's
  bias and incident weights without adding or removing a synapse, so core
  admits it on a frozen neuron whose synapses are not frozen. The exact-cleanup
  pre-pass therefore meets real breaches, and treats them like a compacted
  creature that scored below the original: it keeps the original.

## Evidence

Backend/CLI change, with no UI files.

```mermaid
flowchart LR
    V[sweep visit] --> C{core rewrite}
    C -- frozen refusal --> B[blocked: frozen, left in place]
    C -- ok --> S[screen / score]
    S --> G{guard_frozen vs parent}
    G -- breach on a local win --> F[run fails loudly]
    G -- ok --> P[best.json with frozen marks]
    X[exact-cleanup pre-pass] --> H{guard_frozen vs original}
    H -- breach --> K[keep original, record in exact-cleanup.json]
    H -- ok --> S
```

## Test Plan

All tests below are new. No existing test expectation was removed. The one
existing test whose access changed is
`ockham/src/ablation.rs::core_cleanup_fails_loud_on_a_creature_core_refuses`:
`core_cleanup` now returns a typed `CleanupRefusal`, so the test reads its text
through `.to_string()`. The test keeps the same assertions (it names `ghost`,
and the creature is unchanged).

- `ockham/src/incumbent.rs`:
  - `frozen_mark_on_a_neuron_is_compared` and
    `frozen_mark_on_a_synapse_is_compared` were observed failing on the
    unchanged code (`unwrap_err() on an Ok value`) and pass now.
  - `equal_frozen_marks_are_equivalent` and `frozen_marks_survive_load_and_write`
    passed before the change and pin the round trip.
  - Six `guard_frozen_*` tests cover the gate: unchanged creature passes;
    removing a plain neuron passes; removing a frozen neuron is refused; a moved
    frozen bias is refused, while the same move on a plain neuron passes; a
    moved frozen weight is refused. The passing cases assert the exact value
    `Ok(())`, and the refused cases assert the error text.
- `ockham/src/canonical.rs`:
  - `a_frozen_decided_if_is_left_in_place_and_the_other_is_still_flattened` and
    `a_lone_frozen_decided_if_keeps_the_canonical_result_and_records_it` were
    observed failing on the unchanged code (`CorpusIf("Flatten would break the
    frozen topology …")`) and pass now.
  - The existing error test, `a_claim_core_refuses_is_an_error_naming_the_neuron`,
    still passes unchanged.
- Blocked code: each test below sets up a frozen case, checks it is filed under
  `BlockedReason::Frozen`, and has an unfrozen control that succeeds. Before the
  fix they failed with `Other` or `ValidationFailed`.
  - `ockham/src/blocked.rs::the_frozen_code_is_listed_and_round_trips`
  - `ockham/src/prune.rs::a_frozen_neuron_is_left_in_place_and_filed_as_frozen`
  - `ockham/src/prune.rs::a_frozen_synapse_is_left_in_place_and_filed_as_frozen`
  - `ockham/src/collapse.rs::a_frozen_identity_neuron_is_left_in_place_and_filed_as_frozen`
  - `ockham/src/merge.rs::a_frozen_neuron_is_not_merged_away_and_is_filed_as_frozen`
  - `ockham/src/substitute.rs::a_frozen_neuron_is_not_substituted_and_is_filed_as_frozen`
  - `ockham/src/sweep.rs::a_frozen_hidden_neuron_is_blocked_as_frozen_not_as_a_validation_failure`
- `ockham/src/run.rs::frozen_hidden_neuron_survives_an_accepting_run`: an
  end-to-end run with a scorer that accepts everything. Frozen `h_a` keeps its
  mark, type, squash, bias and synapses in `best.json`, and unfrozen `h_b` is
  pruned. It also passed on the base, because core already refuses the cut, so
  it is a regression guard, not a red test.
- `ockham/src/run.rs::a_compaction_that_moves_a_frozen_bias_keeps_the_original_and_the_run_goes_on`:
  an end-to-end run with exact cleanup on, over a frozen ABSOLUTE neuron `h`
  (bias 1e6, inbound weight 1e6, outbound 1e-6) that core's
  `simplifyLargeWeights` rescales. It asserts the run succeeds, the report is
  unchanged with one rejected note naming `h`'s moved bias, `exact-cleanup.json`
  matches the report, and `best.json` keeps `h` frozen with bias 1e6 and both
  weights as they were. With the pre-pass breach made fatal again, it fails
  with ``refusing exact cleanup: frozen neuron `h` bias moved from 1000000 to 1``.
- `./quality.sh < /dev/null` on the final code head passed (rc 0). The lib suite
  reported `958 passed; 0 failed`, and clippy, fmt, docs, codespell and
  markdownlint were clean.

**Not covered:**

- No test turns red without the `apply_local_win` call site to `guard_frozen`.
  The sweep's rewrites all go through core entry points that already refuse a
  frozen breach, so that breach cannot be staged through the production path.
  The gate logic is covered directly by the `guard_frozen_*` tests.
- I did not dispatch the Spec and Standards reviewers, because the issue has no
  acceptance-criteria heading.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
