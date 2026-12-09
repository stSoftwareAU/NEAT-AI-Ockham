# Report cross-epoch lifetime coverage, staleness and visit origins

## Summary

This PR extends the existing coverage report, the one GRQ pastes verbatim as the commit description, so an operator can see starvation and repeated work:

- `coverage.txt` gains `origin:`, `ordering:`, `lifetime:`, `never:` and `staleness:` lines. `coverage.json` gains matching additive `lifetime`, `ordering` and `passes.origins` fields.
- Every figure comes from the same `ScreenHistory` / `ScreenProgress` that already produce the `history:`, `passes:` and `visits:` lines. There is no separate scan.
- The change is reporting only. The sweep order is unchanged, so this does not duplicate #316.

Closes #317.

## Spec

### Intent and Rationale

- The GRQ commit showed `70796/73834 ever checked` but not how stale the surviving candidates were or how much work went over ground already covered. These lines answer both from data the store already holds.
- The report extends `CoverageReport` because `coverage.txt` is relayed verbatim. The new lines therefore reach the GRQ commit description without any GRQ change.

### Essential Design Decisions

- **Chronology:** named corpus epochs are ordered by the earliest record filed under each, across the whole store.
  - The corpus in hand is placed last when the store holds none of its records.
  - A visit is counted as `unknown` rather than given an age when either holds:
    - it has a record under an unnamed epoch (`corpus_identity: None`);
    - its newest epoch is placed after the current one, for example when a host returns to an older corpus.
  - Never-checked visits, which include new topology, are counted only under `never:` and never as stale.
- **Unavailable history:** an unreadable screen log produces `lifetime:  unavailable (screen records unreadable: <cause>) — …` and no `origin:` line. Pruning and publication continue as before.
  - `ScreenHistory::default()` now means "not loaded". It reaches the report only through the error path, because the report is written only when a store exists.
- **Visit origins count attempts, classified by store state when the run opened:**
  - The first attempt on a key is `first-ever` when the key had no record in any epoch, or `prior-epoch revisits` when it had records only in other epochs.
  - Every other attempt is a `current-epoch revisit`, including repeats within this run.
  - The three always sum to the run's visit attempts. The existing `revisitAttemptsRun` and strict pass counters are unchanged.
- **Ordering:** `ordering:` names the strategy, seed and unchecked-first flag the run actually used. It claims no corpus-seeded policy, because #316 is still open and not merged. The journal `Event::Coverage.passes` is now boxed (`large_enum_variant`), which leaves the serialised journal unchanged.

### Undiscoverable Facts

- Intent revalidation (worker record, first line): `Intent revalidation: unverified — reviewed Develop@8e2381710204 — since 2026-12-09T11:05:22Z (issue opened) — NOT verified: coverage.json … coverage.txt … not checked`.
  - Classification: **actionable**. The worker's check was unverified, so I ran `gh api "repos/stSoftwareAU/NEAT-AI-Ockham/commits?sha=Develop&since=2026-12-09T11:05:22Z&path=…"` for `ockham/src/coverage.rs`, `ockham/src/run.rs` and `INTENT.md`. Each returned no commits.
- #316 (corpus-SHA ordering) was OPEN when this ran (`gh issue view 316`).
- I read GRQ's verbatim relay of `coverage.txt` from this repo's `docs/grq-integration.md` (`grq_ockham_read_coverage`). The GRQ repository was not exercised.

## Evidence

This is a backend/CLI change with no UI files. The example block below has fleet-scale figures, matching the README sample shape:

```text
rescan:    0.02 creature-equivalent this run · 120 visit attempts
visits:    neurons 120 (118 revisits)
origin:    first-ever 2 · prior-epoch revisits 0 · current-epoch revisits 118
ordering:  composite · seed 42 · unchecked-first on
history:   4802 of 5013 ever checked across 3 corpus epochs
lifetime:  95.8% ever checked (all epochs, not a current-corpus score) · neurons 2890 of 3013 · synapses 1912 of 2000
never:     211 never checked · neurons 123 · synapses 88
staleness: epochs since last visit · 0: 3100 · 1: 1200 · 2-4: 402 · 5+: 0 · unknown: 100 · oldest 2
```

```mermaid
flowchart LR
  L[load_screens] -->|Ok| H[ScreenHistory::new]
  L -->|Err| U[ScreenHistory::unavailable]
  H --> P[ScreenProgress::with_history<br/>origins per attempt]
  U --> P
  H --> M[merge this run's records]
  M --> LT[ScreenHistory::lifetime<br/>chronology + staleness]
  P --> R[CoverageReport]
  LT --> R
  R --> T[coverage.txt → GRQ description]
  R --> J[coverage.json]
```

- `./quality.sh < /dev/null` ran on the final code commit `f15320e` and exited 0 with "All quality checks passed!". The library suite reported `838 passed; 0 failed`.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Lifetime distinct coverage (% and counts) and never-checked count for currently present visit identities, with neuron/synapse breakdown — evidence: `ockham/src/coverage.rs::a_visit_is_bucketed_by_the_last_epoch_it_was_checked_in`, `ockham/src/coverage.rs::departed_records_count_for_nothing_and_a_new_neuron_is_never_stale` — reviewer: met
- **met** — Staleness distribution in corpus epochs since last recorded visit, including never checked separately; use available chronological history and explicitly report unknown/unavailable if the cache does not establish age. Do not invent chronology or treat new topology as proof of starvation — evidence: `ockham/src/coverage.rs::a_visit_last_checked_five_or_more_epochs_ago_is_five_plus`, `ockham/src/coverage.rs::a_visit_whose_age_cannot_be_placed_is_unknown_not_stale`, `ockham/src/coverage.rs::an_epoch_with_no_records_yet_is_appended_as_the_newest`, `ockham/src/coverage.rs::an_unloaded_store_is_unavailable_and_an_empty_one_is_not` — reviewer: partial — reason: the reviewer questioned ordering by each epoch's earliest record when several corpora are live at once. That ordering is the only chronology the store records. A visit whose newest epoch is placed after the corpus in hand, which covers a host returning to an older corpus, is reported `unknown`, not given an age. An empty current epoch is placed last because the store holds no record of it. Both rules are tested.
- **met** — Per-run first-ever visits versus revisits from prior epochs, separately from current-epoch revisits. Include the actual ordering policy / corpus-seeded exploration identity used once #316 lands; do not claim a policy is active before it is — evidence: `ockham/src/coverage.rs::each_attempt_is_first_ever_or_a_prior_epoch_revisit`, `ockham/src/run.rs::a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage` — reviewer: partial — reason: the reviewer found that same-run repeats were counted as first-ever. This is fixed in `f15320e`: repeats are now current-epoch revisits, and the test asserts each origin and their sum with literal figures. The reviewer rated the ordering part met. #316 is open, so the report names only the strategy actually used.
- **met** — Preserve existing current-epoch counts, strict pass semantics, and distinction between screened/blocked/fully scored visits. Historical coverage is not a current-corpus score — evidence: existing coverage and run tests pass unchanged in `./quality.sh`. The `lifetime:` line reads `not a current-corpus score` — reviewer: met
- **met** — Keep the description concise and human-readable; extend existing structured reporting from the same source of truth, not a separate scan or dashboard. Missing historical data must not interrupt pruning or publication — evidence: `ockham/src/coverage.rs::the_unavailable_lifetime_renders_one_line_and_serialises_its_status`. `ockham/src/run.rs` keeps the `load_screens` error branch non-fatal — reviewer: met
- **met** — Small deterministic fixtures covering multiple corpus epochs, same-epoch revisits, newly added/removed candidate identities, neurons and synapses, and unavailable history — evidence: the tests above, plus `ockham/src/coverage.rs::a_visit_checked_only_in_the_current_epoch_is_dated_at_zero` and `ockham/src/coverage.rs::origins_are_absent_without_a_store` — reviewer: partial — reason: the reviewer flagged the same-run repeat classification, which is fixed in `f15320e` and covered by `each_attempt_is_first_ever_or_a_prior_epoch_revisit`.
- **met** — Verify text and JSON agree and the existing GRQ commit-description passthrough carries the new fields without requiring a duplicate GRQ implementation — evidence: `ockham/src/coverage.rs::the_text_and_the_json_carry_the_same_lifetime_origin_and_ordering_figures`, `ockham/src/coverage.rs::a_pre_317_coverage_json_reads_without_the_new_fields`, and `ockham/src/run.rs::a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage`, which reads the real `coverage.txt` GRQ relays — reviewer: partial — reason: the reviewer's only reservation was that no test runs GRQ's own reader. GRQ relays `coverage.txt` verbatim (`docs/grq-integration.md`), so a test on the written file covers what this repository owns.
- **met** — No production access or expensive live benchmark needed. Coordinate with #316 only where the ordering report depends on it — evidence: unit fixtures only. The scheduler is untouched — reviewer: met
- **unrequested** — `ScreenHistory::default()` now means "not loaded" — reviewer: unrequested — reason: this is how an unreadable store reports `unavailable` rather than zero history. The reviewer said storeless runs would now print it, but the report is only written when a store exists (`if store.is_some()` in `ockham/src/run.rs`).
- **unrequested** — Journal `Event::Coverage.passes` is boxed — reviewer: unrequested — reason: needed to keep `cargo clippy -D warnings` (`large_enum_variant`) green after `Passes` grew. The serialised journal shape is unchanged.

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — Docs said the unavailable line and absent fields happen only without a store / when unreadable, but `ScreenHistory::default()` is now unavailable — evidence: `ockham/src/run.rs:960` — reason: fixed in this diff. The report is built only inside `if store.is_some()`, and a store with an unreadable screen log sets `ScreenHistory::unavailable("screen records unreadable: …")` in the `load_screens` error branch. The default value therefore never reaches the written files, and the docs describe the only reachable path.
- **violation** — Origin wiring (`with_history`, `passes.origins`) had no test through the production run path — evidence: `ockham/src/run.rs:1126` — reason: fixed in this diff. `a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage` now asserts the first run's `origin:    first-ever 4 · …` line and the second run's `passes.origins`, and it fails when `.with_history(&screen_history)` is removed.
- **violation** — The `ScreenHistory::default()` contract change and the new unreadable-screens branch had no test through their callers — evidence: `ockham/src/coverage.rs:903` — reason: fixed in this diff. `an_unloaded_store_is_unavailable_and_an_empty_one_is_not` covers the default, an empty loaded store and the explicit reason. The existing `ScreenHistory::default().over(..)` test still holds.
- **clean** — Check where you insert; no dummy or "how" tests; no over-engineering; persisted `coverage.json` shape is additive with `#[serde(default)]` and an old-shape test; nothing is test-only; one owner, `ScreenHistory::lifetime`; #316 is described as open; Australian English; fail-loud degradation; tests use `tempfile::tempdir()`.

## Test Plan

- New tests in `ockham/src/coverage.rs`:
  - `a_visit_is_bucketed_by_the_last_epoch_it_was_checked_in`
  - `a_visit_last_checked_five_or_more_epochs_ago_is_five_plus`
  - `departed_records_count_for_nothing_and_a_new_neuron_is_never_stale`
  - `an_epoch_with_no_records_yet_is_appended_as_the_newest`
  - `a_visit_whose_age_cannot_be_placed_is_unknown_not_stale`
  - `a_visit_checked_only_in_the_current_epoch_is_dated_at_zero`
  - `an_unloaded_store_is_unavailable_and_an_empty_one_is_not`
  - `the_unavailable_lifetime_renders_one_line_and_serialises_its_status`
  - `each_attempt_is_first_ever_or_a_prior_epoch_revisit`
  - `origins_are_absent_without_a_store`
  - `the_text_and_the_json_carry_the_same_lifetime_origin_and_ordering_figures`
  - `a_pre_317_coverage_json_reads_without_the_new_fields`
- Edited existing test `ockham/src/run.rs::a_finished_sweep_then_a_corpus_change_publishes_fresh_epoch_coverage`: assertions were only added (`origin:` for both runs, `lifetime:`, `never:`, `staleness:`, `ordering:`, and `lifetime` / `passes.origins` in JSON). No existing assertion changed.
- Existing `CoverageReport` struct literals in `ockham/src/coverage.rs` tests, and the `Event::Coverage` constructions in `ockham/src/report.rs` tests, gained only `lifetime: None, ordering: None` or `Box::new` wrapping so they compile. No expected value changed.
- Removing `.with_history(&screen_history)` made the run test fail at its first `origin:` assertion. The executor checked this and restored the file.
- `./quality.sh < /dev/null`: passed on `f15320e` (exit 0, `838 passed; 0 failed` in the library suite, and clippy, fmt, markdownlint and codespell clean).

Not done or not checked:

- No test runs GRQ-sampler's own `grq_ockham_read_coverage`.
- The run-level test does not exercise a same-run repeat. The unit test covers it.
- The corpus-seeded exploration identity is not reported, because #316 has not landed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
