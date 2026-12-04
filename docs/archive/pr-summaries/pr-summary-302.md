## Summary

Before the prune search, Ockham now finds every `IF` whose condition sum keeps one sign on the whole training corpus, and drops the untaken branch through NEAT-AI-core's sweep `flatten_corpus_decided_ifs`. The sweep shipped in core v0.30.1 (NEAT-AI-core#898), and the neat-core pin moves from `v0.28.0` to `v0.30.1`. The step runs inside the exact-cleanup pre-pass, so the sweep never screens or scores a synapse that the forward pass cannot read on this corpus. Closes #302.

## Spec

### Intent and Rationale

- Core's cleanup treats an observation as varying, so it kept the dead branch of an `IF` whose condition reads an input that keeps one sign on the corpus. Only Ockham holds the corpus, so Ockham supplies the proof and core does the flatten. Ockham reimplements none of it, and `fixed_activation` is unchanged.
- The step sits in the existing exact-cleanup pre-pass (`run.rs::exact_cleanup_pre_pass`). That way the result goes through the pre-pass's existing checks: validation, the growth guard, and adoption only when the full score is not lower. It is also reported in `exact-cleanup.json` and the journal like any other rule, under `corpusDecidedIf`.

### Essential Design Decisions

- **The proof covers every record.** `corpus_if::decide_corpus_ifs` streams every record through `compile_creature`. A branch is decided only when every record agrees and the scan streamed exactly `corpus.record_count` records; a different count is an error. An empty corpus proves nothing.
- **Rounding margin.** Each record's sum is computed in f64. A sign counts only when `|sum| > (n + 2) · f32::EPSILON · Σ|term|`, which bounds the f32 rounding error of the forward pass's sum, in any summation order. A sum that is exactly zero, with every term zero, takes the negative arm, as the forward pass does. A sum inside the margin, or any term that is not finite, leaves that `IF` undecided.
- **Fail closed on back edges.** An `IF` is decided only when every `condition` source is an input or a neuron placed earlier in the creature, so it is read on the current tick.
- **A refused proof fails the run.** If core refuses the proof (`CorpusIfError`), the run fails with `CleanupError::CorpusIf`, because a refused proof is an Ockham bug and must not be skipped silently. If the flatten would grow the structure, the canonical result is kept and the reason goes into `rejected`. `splice_identity` is `false`, so a flattened `IF` stays as the `IDENTITY` sum of its live branch.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5ca239b48020 — since 2026-12-04T00:22:17Z (issue opened) — 0 overlapping, 0 cited by an owner, 0 delivered by this issue. Classification: **actionable**.
- An earlier run deferred this issue on NEAT-AI-core#898. That issue closed at 2026-12-04T21:18Z through NEAT-AI-core PR #907 (merge `d5f2394`), which was released as v0.30.1.
- The pin bump from v0.28.0 to v0.30.1 needed no Ockham API changes.

## Evidence

Backend and library only; no UI is affected.

```mermaid
flowchart LR
    A[incumbent] --> B[canonicalise: core compact_creature]
    B --> C[decide_corpus_ifs: stream every record, prove IF condition signs]
    C --> D[flatten_corpus_decided: core flatten_corpus_decided_ifs]
    D --> E{full score not lower?}
    E -- yes --> F[adopted incumbent → prune search]
    E -- no --> G[original kept, reason in exact-cleanup.json]
```

- `ockham/src/run.rs::the_exact_pre_pass_drops_the_branch_the_corpus_proves_untaken`: a corpus whose `input-0` is always positive. After the pre-pass, the incumbent in `best.json` has lost `h_neg`, and no `condition` or `negative` edge into the `IF` remains. With `exact_cleanup: false`, the `h_neg → m` edge is still there (positive control).
- Issue numbers cited: #302 "Drop corpus-constant IF branches before the prune search"; NEAT-AI-core#898 "Flatten an IF whose condition never changes sign on the corpus".

## Test Plan

- Red first: before the implementation, the new tests failed to compile (`E0425: cannot find type StaticIfRewrite` in `corpus_if`, and `CORPUS_IF_RULE` not found in `canonical`).
- Added in `ockham/src/corpus_if.rs`:
  - `a_condition_that_is_always_positive_decides_the_positive_branch`
  - `a_condition_that_is_always_negative_decides_the_negative_branch`
  - `a_condition_that_changes_sign_decides_nothing`
  - `an_exactly_zero_condition_takes_the_negative_arm`
  - `a_sum_too_close_to_zero_to_prove_is_left_undecided`
  - `a_condition_read_from_a_later_neuron_is_never_decided`, which includes a control: the same source placed earlier is decided
  - `an_empty_corpus_proves_nothing`
- Added in `ockham/src/canonical.rs`:
  - `flattening_a_corpus_decided_if_drops_the_untaken_branch_and_reports_it`, which checks output parity, the `corpusDecidedIf` tally, and the removed neuron and synapse attribution
  - `flattening_with_no_decided_if_returns_the_canonical_result_unchanged`
  - `a_claim_core_refuses_is_an_error_naming_the_neuron`
- Added in `ockham/src/run.rs`: `the_exact_pre_pass_drops_the_branch_the_corpus_proves_untaken`.
- No existing test was edited or removed.
- `./quality.sh < /dev/null` passed with exit 0 ("All quality checks passed!"). Doc-comment and README wording edits came after that run. `cargo fmt --check` and `markdownlint-cli2 README.md` passed after them.
- Not checked: a run against the production creature and its 2,309,422-record corpus. The proof is exact only for the forward pass Ockham runs (`compile_creature`). If the scorer's forward pass differs, for example on GPU, the score guard is the backstop.
